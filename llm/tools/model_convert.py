#!/usr/bin/env python3
"""Convert a model to the Jotnar LLM stream layout, driven by a probe plan.

    from model_convert import convert
    rec = convert("model.gguf", "/work/dir", config="config.json")

This is the mutating half of model_probe. It:

  1. probes the model and builds the plan (read-only);
  2. refuses before writing anything if the plan is blocked;
  3. writes <out>/manifest.plan.json (the plan's geometry);
  4. runs llm/tools/convert_model.py with the plan's explicit --qk-permute
     and --manifest, so the layout decision lives only in model_probe;
  5. checks that every expected stream exists, has the right size, and is
     finite at the start.

The Jotnar guarantee is still the MCP's: this tool produces streams and a
listing, it does not certify them.

CLI:

    python llm/tools/model_convert.py MODEL --out DIR [--config FILE]
        [--tmax N] [--target hip|cuda] [--layers all|0|0,1] [--force]
        [--no-head] [--no-merge] [--no-per-layer] [--dry-run] [--json]

Exit 2 when the plan is blocked, 1 when conversion or checks fail, 0 on ok.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model_probe import plan, probe

HERE = Path(__file__).resolve().parent
CONVERT_MODEL = HERE / "convert_model.py"


# ---------------------------------------------------------------------------
# Expected streams
# ---------------------------------------------------------------------------

def expected_files(man, layers, tmax, no_head, no_merge, no_per_layer):
    """Map relative path -> (shape, numpy dtype) for what convert must write."""
    H = int(man["hidden"])
    nh = int(man["n_head"])
    nkv = int(man["n_kv"])
    hd = int(man["head_dim"])
    I = int(man["intermediate"])
    V = int(man["vocab"])
    kv = nkv * hd
    w = (nh + 2 * nkv) * hd
    exp = {}

    if not no_merge:
        d = "decode_io/"
        for i in layers:
            exp[f"{d}L{i}_WQKV.f16"] = ((H, w), np.float16)
            exp[f"{d}L{i}_WGU.f16"] = ((H, 2 * I), np.float16)
            exp[f"{d}L{i}_BQKV.f32"] = ((1, w), np.float32)
            exp[f"{d}L{i}_KC.f16"] = ((tmax, kv), np.float16)
            exp[f"{d}L{i}_VC.f16"] = ((tmax, kv), np.float16)
            exp[f"{d}L{i}_WO.f16"] = ((H, H), np.float16)
            exp[f"{d}L{i}_WDOWN.f16"] = ((I, H), np.float16)
            exp[f"{d}L{i}_LN1.f32"] = ((H,), np.float32)
            exp[f"{d}L{i}_LN2.f32"] = ((H,), np.float32)
        exp[f"{d}X.f32"] = ((H,), np.float32)
        exp[f"{d}POS.i64"] = ((1,), np.int64)
        exp[f"{d}LEN.i64"] = ((1,), np.int64)
        if not no_head:
            exp[f"{d}R.f32"] = ((H,), np.float32)
            exp[f"{d}HEAD.f16"] = ((H, V), np.float16)

    if not no_per_layer:
        d = "model_f16_io/"
        for i in layers:
            exp[f"{d}L{i}_WQ.f16"] = ((H, H), np.float16)
            exp[f"{d}L{i}_WK.f16"] = ((H, kv), np.float16)
            exp[f"{d}L{i}_WV.f16"] = ((H, kv), np.float16)
            exp[f"{d}L{i}_WO.f16"] = ((H, H), np.float16)
            exp[f"{d}L{i}_WUP.f16"] = ((H, I), np.float16)
            exp[f"{d}L{i}_WGATE.f16"] = ((H, I), np.float16)
            exp[f"{d}L{i}_WDOWN.f16"] = ((I, H), np.float16)
            exp[f"{d}L{i}_LN1.f32"] = ((H,), np.float32)
            exp[f"{d}L{i}_LN2.f32"] = ((H,), np.float32)
            exp[f"{d}L{i}_BQ.f32"] = ((5, H), np.float32)
            exp[f"{d}L{i}_BK.f32"] = ((5, kv), np.float32)
            exp[f"{d}L{i}_BV.f32"] = ((5, kv), np.float32)
        if not no_head:
            exp[f"{d}R.f32"] = ((H,), np.float32)
            exp[f"{d}HEAD.f16"] = ((H, V), np.float16)

    if not no_head:
        exp["embed_f32.npy"] = ((V, H), np.float32)
    return exp


def check_streams(out, exp):
    missing, bad_size, nonfinite = [], [], []
    for rel, (shape, dt) in exp.items():
        p = out / rel
        if not p.exists():
            missing.append(rel)
            continue
        want = int(np.prod(shape)) * np.dtype(dt).itemsize
        got = p.stat().st_size
        # .npy carries a header on top of the payload.
        if rel.endswith(".npy"):
            try:
                arr = np.load(p, mmap_mode="r")
                if tuple(arr.shape) != tuple(shape):
                    bad_size.append(f"{rel}: shape {arr.shape} != {shape}")
                elif not np.isfinite(np.asarray(arr[:min(8, shape[0])])).all():
                    nonfinite.append(rel)
            except Exception as e:
                bad_size.append(f"{rel}: unreadable ({e})")
            continue
        if got != want:
            bad_size.append(f"{rel}: {got} bytes != {want} "
                            f"({shape[0]}x{shape[1] if len(shape) > 1 else 1}"
                            f" {np.dtype(dt).name})")
            continue
        if rel.endswith((".f16", ".f32")):
            n = int(np.prod(shape))
            arr = np.fromfile(p, dtype=dt, count=min(n, 4096))
            if not np.isfinite(arr).all():
                nonfinite.append(rel)
    return {"ok": not (missing or bad_size or nonfinite),
            "expected": len(exp), "missing": missing[:10],
            "bad_size": bad_size[:10], "nonfinite": nonfinite[:10],
            "missing_count": len(missing), "bad_size_count": len(bad_size),
            "nonfinite_count": len(nonfinite)}


# ---------------------------------------------------------------------------
# convert
# ---------------------------------------------------------------------------

def convert(model, out, config=None, tmax=4096, target="hip",
            layers="all", no_head=False, no_merge=False,
            no_per_layer=True, force=False, dry_run=False):
    p = probe(model, config=config or None, tmax=tmax)
    q = plan(p, target=target)
    out = Path(out)
    man = q.get("manifest") or {}
    man = dict(man)
    man["arch"] = p.get("arch") or ""
    man["source"] = p.get("source") or ""
    man["qk_permute"] = q["layout"]["qk_permute"]
    man["geometry_sig"] = q.get("signature") or ""

    layer_list = (list(range(int(man.get("layers", 0))))
                  if layers == "all"
                  else [int(x) for x in str(layers).split(",") if x.strip()])
    exp = expected_files(man, layer_list, int(man.get("tmax", tmax)),
                         no_head, no_merge, no_per_layer)

    plan_path = out / "manifest.plan.json"
    argv = [sys.executable, str(CONVERT_MODEL),
            "--model", str(model), "--out", str(out),
            "--tmax", str(int(man.get("tmax", tmax))),
            "--qk-permute", "yes" if q["layout"]["qk_permute"] else "no",
            "--manifest", str(plan_path)]
    if q.get("signature"):
        argv += ["--geometry-sig", q["signature"]]
    if layers != "all":
        argv += ["--layers", str(layers)]
    for flag, on in (("--no-head", no_head), ("--no-merge", no_merge),
                     ("--no-per-layer", no_per_layer)):
        if on:
            argv.append(flag)

    rec = {"model": str(model), "out": str(out), "probe": p, "plan": q,
           "command": argv, "ok": False, "refused": bool(q["blocked"]),
           "dry_run": dry_run}

    if q["blocked"]:
        # Nothing is written: a blocked plan is a result.
        rec["reason"] = "plan blocked"
        return rec
    if dry_run:
        rec["ok"] = True
        return rec
    if (out / "manifest.json").exists() and not force:
        rec["reason"] = (f"{out}/manifest.json exists; use --force to "
                         "reconvert")
        return rec

    out.mkdir(parents=True, exist_ok=True)
    plan_path.write_text(json.dumps(man, indent=1) + "\n")
    (out / "plan.json").write_text(
        json.dumps({"probe": p, "plan": q}, indent=1) + "\n")
    t0 = time.time()
    proc = subprocess.run(argv, text=True, capture_output=True)
    rec["elapsed_s"] = round(time.time() - t0, 1)
    rec["rc"] = proc.returncode
    rec["log_tail"] = (proc.stdout or "")[-4000:]
    rec["stderr_tail"] = (proc.stderr or "")[-2000:]
    if proc.returncode != 0:
        rec["reason"] = f"convert_model.py exited {proc.returncode}"
        return rec

    rec["checks"] = check_streams(out, exp)
    rec["ok"] = bool(rec["checks"]["ok"])
    if not rec["ok"]:
        rec["reason"] = "stream checks failed"
    return rec


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _summary(rec):
    p, q = rec["probe"], rec["plan"]
    print(f"model   {rec['model']}")
    print(f"out     {rec['out']}")
    print(f"source  {p['source']}  arch {p['arch']}  "
          f"qk_permute={q['layout']['qk_permute']}")
    print("command " + " ".join(rec["command"]))
    if rec["refused"]:
        for r in q["refusals"]:
            print(f"REFUSED {r['code']}: {r['why']} -> {r['remedy']}")
        print("blocked: nothing written")
        return
    if rec.get("dry_run"):
        print("dry run: nothing written")
        return
    c = rec.get("checks") or {}
    if c:
        print(f"checks  {c['expected']} files  missing={c['missing_count']} "
              f"bad_size={c['bad_size_count']} "
              f"nonfinite={c['nonfinite_count']}  ok={c['ok']}")
        for row in (c["missing"] + c["bad_size"] + c["nonfinite"])[:8]:
            print("  " + str(row))
    print(f"result  {'ok' if rec['ok'] else rec.get('reason', 'failed')}"
          f"  ({rec.get('elapsed_s', 0)}s)")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("model", help=".gguf, snapshot dir, or .safetensors")
    ap.add_argument("--out", required=True, help="work directory")
    ap.add_argument("--config", default="")
    ap.add_argument("--tmax", type=int, default=4096)
    ap.add_argument("--target", choices=("hip", "cuda"), default="hip")
    ap.add_argument("--layers", default="all")
    ap.add_argument("--no-head", action="store_true")
    ap.add_argument("--no-merge", action="store_true")
    ap.add_argument("--no-per-layer", action="store_true",
                    help="kept for compatibility; lean is the default")
    ap.add_argument("--per-layer", action="store_true",
                    help="also write model_f16_io (legacy cache; unused by "
                         "the decode/prefill lane)")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)

    rec = convert(a.model, a.out, config=a.config or None, tmax=a.tmax,
                  target=a.target, layers=a.layers, no_head=a.no_head,
                  no_merge=a.no_merge,
                  no_per_layer=not a.per_layer,
                  force=a.force, dry_run=a.dry_run)
    if a.json:
        print(json.dumps(rec, indent=1))
    else:
        _summary(rec)
    if rec["refused"]:
        return 2
    return 0 if rec["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
