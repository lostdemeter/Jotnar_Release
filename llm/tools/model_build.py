#!/usr/bin/env python3
"""Generate listings and build the Jotnar artifacts for a converted work dir.

    from model_build import build
    rec = build("/work/dir", "/tokenizer/snapshot", target="hip")

This is the third stage of the plan pipeline (probe -> convert -> build). It
takes a work dir that model_convert filled, regenerates the decode/prefill
listings from its manifest, and runs `jotnar build --shape-only` for each.
It also runs a local `jotnar verify` on the listings as a preflight; the MCP
`check`/`verify` remains the gate.

CLI:

    python llm/tools/model_build.py WORK --snap SNAP [--target hip|cuda]
        [--tmax N] [--fused-layer] [--no-verify] [--json]
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import setup_model as sm

JOBS = (
    ("decode", "TOK", "agent-jotnar"),
    ("prefill1024", "P_TOK", "agent-prefill-1024"),
    ("prefill2048", "P_TOK", "agent-prefill"),
)


def jotnar_bin():
    return Path(os.environ.get("JOTNAR_BIN",
                               str(REPO / "target" / "release" / "jotnar")))


def verify_listing(jotnar, asm):
    """Local preflight; the MCP is still the authority."""
    r = subprocess.run([str(jotnar), "verify", str(asm)],
                       capture_output=True, text=True)
    txt = ((r.stdout or "") + (r.stderr or "")).strip()
    return {"ok": r.returncode == 0 and "0 error(s)" in txt,
            "rc": r.returncode, "tail": txt.splitlines()[-2:]}


def build(work, snapshot, target="hip", tmax=4096, fused=False, verify=True):
    work = Path(work)
    snapshot = Path(snapshot)
    rec = {"work": str(work), "target": target, "ok": False,
           "listings": [], "artifacts": []}

    if not (work / "manifest.json").exists():
        rec["reason"] = ("no manifest.json; run model_convert without "
                         "--no-merge first")
        return rec
    jotnar = jotnar_bin()
    if not jotnar.exists():
        rec["reason"] = f"{jotnar} missing; build the core first"
        return rec

    env = sm.base_env(tmax, target, work, snapshot, fused)
    t0 = time.time()

    try:
        sm.generate(work, env)
        sm.build(None, work, target, env)
    except SystemExit as e:
        rec["reason"] = str(e)
        rec["elapsed_s"] = round(time.time() - t0, 1)
        return rec

    ok = True
    for name, outs, dirname in JOBS:
        asm = work / "listings" / f"{name}.asm"
        wd = work / "runs" / dirname
        artifact = wd / "model"
        row = {"name": name, "listing": str(asm),
               "lines": (sum(1 for _ in open(asm))
                         if asm.exists() else 0),
               "artifact": str(artifact), "built": artifact.exists()}
        ok = ok and row["built"]
        if verify and asm.exists():
            row["verify"] = verify_listing(jotnar, asm)
            ok = ok and row["verify"]["ok"]
        rec["listings"].append(row)
        rec["artifacts"].append(str(artifact))

    rec["ok"] = bool(ok)
    rec["elapsed_s"] = round(time.time() - t0, 1)
    if not ok:
        rec["reason"] = "build or listing verification failed"
    return rec


def _summary(rec):
    print(f"work    {rec['work']}  target={rec['target']}")
    if rec.get("reason"):
        print(f"result  {rec['reason']}")
        return
    for row in rec["listings"]:
        v = row.get("verify") or {}
        print(f"  {row['name']:<12} {row['lines']:>4} lines  "
              f"artifact={row['built']}  verify={v.get('ok')}")
        for line in v.get("tail") or []:
            print("    " + line)
    print(f"result  {'ok' if rec['ok'] else 'FAILED'}  "
          f"({rec.get('elapsed_s', 0)}s)")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("work")
    ap.add_argument("--snap", required=True,
                    help="tokenizer snapshot (GGUF) or model snapshot")
    ap.add_argument("--target", choices=("hip", "cuda"), default="hip")
    ap.add_argument("--tmax", type=int, default=4096)
    ap.add_argument("--fused-layer", action="store_true",
                    help="opt into QWEN_LAYER fused decode (Qwen2-7B only)")
    ap.add_argument("--no-verify", action="store_true")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)

    rec = build(a.work, a.snap, target=a.target, tmax=a.tmax,
                fused=a.fused_layer, verify=not a.no_verify)
    if a.json:
        print(json.dumps(rec, indent=1))
    else:
        _summary(rec)
    return 0 if rec["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
