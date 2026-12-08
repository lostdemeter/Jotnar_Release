#!/usr/bin/env python3
"""Weight sensitivity sweep: how much does a perturbation change the model?

    from model_sensitivity import sweep
    rec = sweep("/work/dir", "/snapshot", scope="head",
                eps_list=[0.001, 0.003, 0.01, 0.03, 0.1])

For each eps, additive Gaussian noise with std = eps * RMS(stream) is applied
to the chosen scope in place, the logits probe is restarted, and the next-token
distribution is compared with the unperturbed model: top-1, top-k overlap,
max/mean absolute difference, and KL(base || perturbed).

Architecture is untouched: every stream keeps its shape, so the graph hash is
unchanged. The only variable is weight magnitude.

Safety: the pristine files are copied to <work>/.sensitivity_backup with
sha256 checksums, restored in a finally block, and verified. If a run is
interrupted, `--restore` puts the work dir back.

CLI:

    python llm/tools/model_sensitivity.py WORK --snap SNAPSHOT
        [--scope head|layer:14|attn:14|mlp:14|all]
        [--eps 0.001,0.003,0.01,0.03,0.1] [--prompts FILE]
        [--seed 0] [--topk 5] [--restore] [--json]
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import setup_model as sm
from model_logits import LogitsProbe, _encode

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

BACKUP = ".sensitivity_backup"


def _load_prompts(path):
    if not path:
        return DEFAULT_PROMPTS
    d = json.loads(Path(path).read_text())
    if isinstance(d, dict):
        d = d.get("prompts") or []
    return [(x["prompt"] if isinstance(x, dict) else str(x)) for x in d] \
        or DEFAULT_PROMPTS


def scope_files(work, scope):
    dec = Path(work) / "decode_io"

    def layer(i):
        return [dec / f"L{i}_{n}.f16" for n in
                ("WQKV", "WGU", "WDOWN", "WO")]

    if scope == "head":
        return [dec / "HEAD.f16"]
    if scope.startswith("layer:"):
        return layer(int(scope.split(":")[1]))
    if scope.startswith("attn:"):
        i = int(scope.split(":")[1])
        return [dec / f"L{i}_WQKV.f16", dec / f"L{i}_WO.f16"]
    if scope.startswith("mlp:"):
        i = int(scope.split(":")[1])
        return [dec / f"L{i}_WGU.f16", dec / f"L{i}_WDOWN.f16"]
    if scope == "all":
        return [p for p in sorted(dec.glob("*.f16"))
                if not p.name.endswith(("_KC.f16", "_VC.f16"))]
    raise SystemExit(f"unknown scope '{scope}'")


def _sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _has_backup(work):
    return (Path(work) / BACKUP / "manifest.json").exists()


def backup(work, files):
    work = Path(work)
    bdir = work / BACKUP
    if bdir.exists():
        raise SystemExit(f"leftover {bdir}; run --restore first")
    bdir.mkdir(parents=True)
    rows = []
    for p in files:
        rel = str(Path(p).relative_to(work))
        dst = bdir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dst)
        rows.append({"rel": rel, "sha256": _sha(dst),
                     "size": dst.stat().st_size})
    (bdir / "manifest.json").write_text(json.dumps(rows, indent=1))


def restore(work):
    work = Path(work)
    bdir = work / BACKUP
    man = json.loads((bdir / "manifest.json").read_text())
    for row in man:
        src = bdir / row["rel"]
        dst = work / row["rel"]
        shutil.copy2(src, dst)
        if _sha(dst) != row["sha256"]:
            raise SystemExit(f"restore hash mismatch: {row['rel']}")
    shutil.rmtree(bdir)
    return [row["rel"] for row in man]


def _apply(caps, eps, seed):
    rng = np.random.default_rng(seed)
    for p, a in caps.items():
        x = a.astype(np.float32)
        rms = float(np.sqrt(np.mean(x * x)))
        if rms > 0 and eps > 0:
            x = x + rng.normal(0.0, eps * rms, size=x.shape).astype(
                np.float32)
            np.clip(x, -65504.0, 65504.0, out=x)
        x.astype(np.float16).tofile(p)


def _softmax(x):
    z = np.asarray(x, dtype=np.float64)
    z -= z.max()
    e = np.exp(z)
    return e / e.sum()


def _dist(base, pert, tok, topk):
    b = np.asarray(base, dtype=np.float64)
    q = np.asarray(pert, dtype=np.float64)
    kb = np.argsort(b)[-topk:][::-1]
    kq = np.argsort(q)[-topk:][::-1]
    pb, pq = _softmax(b), _softmax(q)
    return {
        "top1_match": bool(kb[0] == kq[0]),
        "top1_base": tok.decode([int(kb[0])]),
        "top1_pert": tok.decode([int(kq[0])]),
        "topk_overlap": len(set(map(int, kb)) & set(map(int, kq))) / topk,
        "max_abs": float(np.abs(b - q).max()),
        "mean_abs": float(np.abs(b - q).mean()),
        "kl_base_pert": float(np.sum(pb * np.log((pb + 1e-12)
                                                 / (pq + 1e-12)))),
    }


def _measure(work, ids, env, S=1024):
    probe = LogitsProbe(work, env, S=S)
    try:
        return [probe.logits(i) for i in ids]
    finally:
        probe.close()


def sweep(work, snapshot, scope="head", eps_list=None, prompts=None,
          seed=0, topk=5, restore_only=False, S=1024):
    work = Path(work)
    snapshot = Path(snapshot)
    if restore_only:
        rel = restore(work)
        return {"work": str(work), "restored": rel, "ok": True}
    if _has_backup(work):
        raise SystemExit(f"leftover {work / BACKUP}; run --restore first")
    files = scope_files(work, scope)
    missing = [str(p) for p in files if not p.exists()]
    if missing:
        raise SystemExit(f"missing streams: {missing[:3]}")
    total = sum(p.stat().st_size for p in files)
    if total > 5_000_000_000:
        raise SystemExit(f"scope is {total/1e9:.1f} GB; too large to back up "
                         "safely (use a smaller scope)")
    eps_list = eps_list or [0.001, 0.003, 0.01, 0.03, 0.1]
    specs = list(prompts or DEFAULT_PROMPTS)
    man = json.load(open(work / "manifest.json"))
    tmax = int(man.get("tmax", 4096))
    env = sm.base_env(tmax, "hip", work, snapshot, False)

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(snapshot), local_files_only=True)
    ids = [_encode(tok, p) for p in specs]

    backup(work, files)
    caps = {p: np.fromfile(p, dtype=np.float16) for p in files}
    params = int(sum(a.size for a in caps.values()))
    try:
        base = _measure(work, ids, env, S=S)
        rows = []
        for eps in eps_list:
            _apply(caps, eps, seed)
            pert = _measure(work, ids, env, S=S)
            per = [_dist(b, q, tok, topk) for b, q in zip(base, pert)]
            rows.append({
                "eps": eps,
                "top1_agreement": sum(1 for r in per if r["top1_match"])
                / len(per),
                "mean_topk_overlap": sum(r["topk_overlap"] for r in per)
                / len(per),
                "worst_max_abs": max(r["max_abs"] for r in per),
                "mean_abs": sum(r["mean_abs"] for r in per) / len(per),
                "mean_kl": sum(r["kl_base_pert"] for r in per) / len(per),
                "rows": per,
            })
    finally:
        restore(work)
    return {
        "work": str(work), "scope": scope,
        "streams": [p.name for p in files],
        "params": params, "seed": seed, "prompts": len(specs),
        "eps": [r["eps"] for r in rows], "table": rows, "ok": True,
    }


def _summary(rec):
    if rec.get("restored"):
        print(f"restored {len(rec['restored'])} file(s) in {rec['work']}")
        return
    print(f"work   {rec['work']}")
    print(f"scope  {rec['scope']}  streams={len(rec['streams'])}  "
          f"params={rec['params']:,}  prompts={rec['prompts']}")
    print(f"{'eps':>8} {'top1':>6} {'top5':>6} {'max_abs':>10} "
          f"{'mean_abs':>10} {'KL':>10}")
    for r in rec["table"]:
        print(f"{r['eps']:8.4g} {r['top1_agreement']:6.2f} "
              f"{r['mean_topk_overlap']:6.2f} {r['worst_max_abs']:10.3e} "
              f"{r['mean_abs']:10.3e} {r['mean_kl']:10.3e}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("work")
    ap.add_argument("--snap", required=True)
    ap.add_argument("--scope", default="head")
    ap.add_argument("--eps", default="0.001,0.003,0.01,0.03,0.1")
    ap.add_argument("--prompts", default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--restore", action="store_true")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    eps = [float(x) for x in a.eps.split(",") if x.strip()]
    rec = sweep(a.work, a.snap, scope=a.scope, eps_list=eps,
                prompts=_load_prompts(a.prompts), seed=a.seed,
                topk=a.topk, restore_only=a.restore)
    print(json.dumps(rec, indent=1) if a.json else "", end="")
    if not a.json:
        _summary(rec)
    return 0 if rec.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
