#!/usr/bin/env python3
"""Checkpoint interpolation and alpha sweep (base vs instruct task vector).

    from model_merge import interpolate, alpha_sweep
    rec = alpha_sweep(base_work, instruct_work, out_work,
                      [0, 0.25, 0.5, 0.75, 1], snapshot)

For two work dirs with the same geometry, write

    θ(α) = (1-α)·θ_a + α·θ_b

into out_work (decode_io f16/f32 weights plus embed_f32.npy), build the Jotnar
artifacts once, and measure the next-token distribution at each α against both
parents. Shapes never change, so the graph hash is identical by construction.

This is the simplest task vector: with a = base and b = instruct, α=0 is the
base, α=1 the instruct, and the path between them is the tuning direction.

CLI:

    python llm/tools/model_merge.py --a WORK --b WORK --out WORK --snap SNAP
        [--alpha 0.5] [--sweep 0,0.25,0.5,0.75,1] [--prompts FILE]
        [--topk 5] [--force] [--json]
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import setup_model as sm
from model_build import build as build_work
from model_graph import load_graph
from model_logits import LogitsProbe, _encode, ensure_artifact

DEFAULT_PROMPTS = [
    "The capital of France is",
    "The quick brown fox jumps over",
    "1, 2, 3, 4, 5,",
    "def fibonacci(n):",
    "The chemical symbol for water is",
    "In 1492, Columbus sailed",
    "The opposite of hot is",
    "Once upon a time",
]


def _load_prompts(path):
    if not path:
        return DEFAULT_PROMPTS
    d = json.loads(Path(path).read_text())
    if isinstance(d, dict):
        d = d.get("prompts") or []
    return [(x["prompt"] if isinstance(x, dict) else str(x)) for x in d] \
        or DEFAULT_PROMPTS


def weight_files(work):
    dec = Path(work) / "decode_io"
    out = []
    for p in sorted(dec.glob("*.f16")):
        if not p.name.endswith(("_KC.f16", "_VC.f16")):
            out.append(p)
    for p in sorted(dec.glob("*.f32")):
        if p.name != "X.f32":
            out.append(p)
    return out


def _same_geometry(a, b):
    ga, gb = load_graph(a), load_graph(b)
    if ga["graph_hash"] != gb["graph_hash"]:
        raise SystemExit("graphs differ; interpolation needs identical shapes:\n"
                         f"  {ga['signature']} [{ga['graph_hash']}]\n"
                         f"  {gb['signature']} [{gb['graph_hash']}]")
    return ga


def prepare_out(a_work, out_work, force=False):
    a = Path(a_work)
    out = Path(out_work)
    if out.exists() and any(out.iterdir()):
        if not force:
            raise SystemExit(f"{out} exists; use --force to rebuild it")
        shutil.rmtree(out)
    out.mkdir(parents=True)
    shutil.copy2(a / "manifest.json", out / "manifest.json")
    shutil.copy2(a / "embed_f32.npy", out / "embed_f32.npy")
    shutil.copytree(a / "decode_io", out / "decode_io")
    return out


def interpolate(a_work, b_work, out_work, alpha):
    """Write the weighted streams into out_work. No build, no probe."""
    a, b, out = Path(a_work), Path(b_work), Path(out_work)
    for pa in weight_files(a):
        rel = pa.relative_to(a)
        pb = b / rel
        po = out / rel
        if not pb.exists():
            raise SystemExit(f"missing {pb}")
        da = np.fromfile(pa, dtype=np.float16 if pa.suffix == ".f16"
                         else np.float32)
        db = np.fromfile(pb, dtype=np.float16 if pb.suffix == ".f16"
                         else np.float32)
        if da.shape != db.shape:
            raise SystemExit(f"shape mismatch {rel}: {da.shape} vs {db.shape}")
        v = (1.0 - alpha) * da.astype(np.float32) + alpha * db.astype(
            np.float32)
        v.astype(np.float16 if pa.suffix == ".f16"
                 else np.float32).tofile(po)
    ea = np.load(a / "embed_f32.npy", mmap_mode="r")
    eb = np.load(b / "embed_f32.npy", mmap_mode="r")
    if ea.shape != eb.shape:
        raise SystemExit(f"embed shape mismatch {ea.shape} vs {eb.shape}")
    dst = np.lib.format.open_memmap(out / "embed_f32.npy", mode="w+",
                                    dtype=np.float32, shape=ea.shape)
    step = 8192
    for i in range(0, ea.shape[0], step):
        dst[i:i + step] = (1.0 - alpha) * np.asarray(
            ea[i:i + step], np.float32) + alpha * np.asarray(
            eb[i:i + step], np.float32)
    dst.flush()
    del dst
    man = json.load(open(out / "manifest.json"))
    man["merge"] = {"a": str(a), "b": str(b), "alpha": alpha}
    (out / "manifest.json").write_text(json.dumps(man, indent=1) + "\n")


def _softmax(x):
    z = np.asarray(x, dtype=np.float64)
    z -= z.max()
    e = np.exp(z)
    return e / e.sum()


def _compare(parent, merged, tok, topk):
    p = np.asarray(parent, dtype=np.float64)
    m = np.asarray(merged, dtype=np.float64)
    kp = np.argsort(p)[-topk:][::-1]
    km = np.argsort(m)[-topk:][::-1]
    pp, pm = _softmax(p), _softmax(m)
    return {
        "top1_match": bool(kp[0] == km[0]),
        "top1_parent": tok.decode([int(kp[0])]),
        "top1_merged": tok.decode([int(km[0])]),
        "topk_overlap": len(set(map(int, kp)) & set(map(int, km))) / topk,
        "max_abs": float(np.abs(p - m).max()),
        "mean_abs": float(np.abs(p - m).mean()),
        "kl_parent_merged": float(np.sum(pp * np.log((pp + 1e-12)
                                                     / (pm + 1e-12)))),
    }


def _measure(work, ids, env, S=1024):
    ensure_artifact(work, S=S)
    probe = LogitsProbe(work, env, S=S)
    try:
        return [probe.logits(i) for i in ids]
    finally:
        probe.close()


def alpha_sweep(a_work, b_work, out_work, alphas, snapshot, prompts=None,
                topk=5, force=False, S=1024):
    a, b, out = Path(a_work), Path(b_work), Path(out_work)
    g = _same_geometry(a, b)
    prepare_out(a, out, force=force)
    man = json.load(open(out / "manifest.json"))
    tmax = int(man.get("tmax", 4096))
    ok = build_work(out, snapshot, target="hip", tmax=tmax, verify=False)
    if not ok.get("ok"):
        raise SystemExit(f"build failed: {ok.get('reason')}")
    env = sm.base_env(tmax, "hip", out, snapshot, False)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(snapshot), local_files_only=True)
    ids = [_encode(tok, p) for p in (prompts or DEFAULT_PROMPTS)]

    base = _measure(a, ids, env, S=S)
    instr = _measure(b, ids, env, S=S)
    rows = []
    for alpha in alphas:
        interpolate(a, b, out, alpha)
        merged = _measure(out, ids, env, S=S)
        cb = [_compare(p, m, tok, topk) for p, m in zip(base, merged)]
        ci = [_compare(p, m, tok, topk) for p, m in zip(instr, merged)]
        rows.append({
            "alpha": alpha,
            "kl_base": sum(r["kl_parent_merged"] for r in cb) / len(cb),
            "kl_instr": sum(r["kl_parent_merged"] for r in ci) / len(ci),
            "top1_base": sum(1 for r in cb if r["top1_match"]) / len(cb),
            "top1_instr": sum(1 for r in ci if r["top1_match"]) / len(ci),
            "top5_base": sum(r["topk_overlap"] for r in cb) / len(cb),
            "top5_instr": sum(r["topk_overlap"] for r in ci) / len(ci),
            "mean_abs_base": sum(r["mean_abs"] for r in cb) / len(cb),
            "mean_abs_instr": sum(r["mean_abs"] for r in ci) / len(ci),
        })
    out_g = load_graph(out)
    return {
        "a": str(a), "b": str(b), "out": str(out),
        "signature": g["signature"], "graph_hash": g["graph_hash"],
        "same_graph": out_g["graph_hash"] == g["graph_hash"],
        "prompts": len(ids),
        "params": int(sum(p.stat().st_size
                          // (2 if p.suffix == ".f16" else 4)
                          for p in weight_files(a))),
        "table": rows, "ok": True,
    }


def _summary(rec):
    print(f"a {rec['a']}")
    print(f"b {rec['b']}")
    print(f"out {rec['out']}  graph {rec['graph_hash']}  "
          f"same={rec['same_graph']}")
    print(f"{'alpha':>6} {'KL(base)':>10} {'KL(instr)':>10} "
          f"{'top1_b':>7} {'top1_i':>7} {'top5_b':>7} {'top5_i':>7}")
    for r in rec["table"]:
        print(f"{r['alpha']:6.2f} {r['kl_base']:10.3e} {r['kl_instr']:10.3e} "
              f"{r['top1_base']:7.2f} {r['top1_instr']:7.2f} "
              f"{r['top5_base']:7.2f} {r['top5_instr']:7.2f}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--snap", required=True)
    ap.add_argument("--alpha", type=float, default=None)
    ap.add_argument("--sweep", default="")
    ap.add_argument("--prompts", default="")
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--json", action="store_true")
    x = ap.parse_args(argv)
    prompts = _load_prompts(x.prompts)
    if x.sweep:
        alphas = [float(v) for v in x.sweep.split(",") if v.strip()]
        rec = alpha_sweep(x.a, x.b, x.out, alphas, x.snap,
                          prompts=prompts, topk=x.topk, force=x.force)
    elif x.alpha is not None:
        _same_geometry(x.a, x.b)
        prepare_out(x.a, x.out, force=x.force)
        interpolate(x.a, x.b, x.out, x.alpha)
        rec = {"a": x.a, "b": x.b, "out": x.out, "alpha": x.alpha, "ok": True}
    else:
        ap.error("--alpha or --sweep is required")
    print(json.dumps(rec, indent=1) if x.json else "", end="")
    if not x.json:
        if "table" in rec:
            _summary(rec)
        else:
            print(f"wrote {rec['out']} at alpha={rec['alpha']}")
    return 0 if rec.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
