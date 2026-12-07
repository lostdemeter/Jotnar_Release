#!/usr/bin/env python3
"""Run one Qwen2-7B layer binary once and report the output plane hash.

Used as a regression gate for cache/loader changes: the hash must be identical
for the raw cache, the packed cache, and the previous binary.
"""
import argparse
import hashlib
import json
import os
import subprocess
import time

WEIGHTS = {"WQ", "BQ", "WK", "BK", "WV", "BV", "WO", "WGATE", "WUP", "WDOWN",
           "LN1", "LN2"}
STATIC = {"MASK", "POS"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", default="/tmp/opencode/build_qwen_l0/qwen_l0_t2")
    ap.add_argument("--cache", default="/tmp/opencode/qwen_cache/layer0")
    ap.add_argument("--static", default="/tmp/opencode/qwen_cache/static")
    ap.add_argument("--planes", default="/tmp/opencode/build_qwen_l0/planes")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    man = json.load(open(os.path.join(os.path.dirname(a.exe), "qwen_l0_t2.manifest.json")))
    out_dir = a.out or a.planes
    argv = [a.exe]
    for name in man["inputs"]:
        if name == "POS":
            argv.append(os.path.join(a.static, "POS.bin"))
        else:
            d = a.cache if name in WEIGHTS else (a.static if name in STATIC else a.planes)
            for p in ("s", "e", "m", "z"):
                argv.append(os.path.join(d, f"{name}.{p}.bin"))
    for p in ("s", "e", "m", "z"):
        argv.append(os.path.join(out_dir, f"out_OUT.{p}.bin"))
    t0 = time.time()
    r = subprocess.run(argv, capture_output=True)
    dt = time.time() - t0
    if r.returncode != 0:
        raise SystemExit(f"rc={r.returncode}: {r.stderr.decode('utf-8', 'replace')[:400]}")
    h = hashlib.sha256()
    sizes = []
    for p in ("s", "e", "m", "z"):
        fp = os.path.join(out_dir, f"out_OUT.{p}.bin")
        sizes.append(os.path.getsize(fp))
        with open(fp, "rb") as f:
            h.update(f.read())
    print(f"exe={a.exe}")
    print(f"cache={a.cache}")
    print(f"sha256={h.hexdigest()}")
    print(f"elapsed_s={dt:.3f} plane_bytes={sizes}")


if __name__ == "__main__":
    main()
