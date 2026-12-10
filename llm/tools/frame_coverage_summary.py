#!/usr/bin/env python3
"""Summarize coverage runs: mean/range across seeds, per-family, and family retention.

Reads target/coverage/coverage_*.json (seeded runs carry `seed` and `per_family`).
A held-out family counts as retained at accuracy >= 0.5.

    python llm/tools/frame_coverage_summary.py --dir target/coverage
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", default="target/coverage")
    a = ap.parse_args()
    files = sorted(Path(a.dir).glob("coverage_*.json"))
    if not files:
        raise SystemExit(f"no coverage_*.json under {a.dir}")

    base = None
    runs = defaultdict(list)
    for f in files:
        d = json.loads(f.read_text())
        if d.get("eval_only"):
            base = d
            continue
        if "families" not in d:
            continue
        runs[d["families"]].append(d)

    fams = list((runs[min(runs)][0].get("per_family") or {}).keys()) if runs else []

    if base:
        pf = base.get("per_family") or {}
        print(f"base: held-out {base['held_out_families']:.2f} | seen {base['seen_families']:.2f} "
              f"| battery {base['battery']:.2f} | retained "
              f"{sum(v >= 0.5 for v in pf.values())}/{len(pf)}")
        print("      " + "  ".join(f"{k.replace('f_','')}:{v:.2f}" for k, v in pf.items()))

    print(f"\n{'families':>8} {'seeds':>5} {'held-out (mean[range])':>24} {'seen':>6} "
          f"{'battery':>8} {'retained':>9}")
    for n in sorted(runs):
        ds = runs[n]
        h = np.array([d["held_out_families"] for d in ds])
        s = np.array([d["seen_families"] for d in ds])
        b = np.array([d["battery"] for d in ds])
        ret = [sum(v >= 0.5 for v in (d.get("per_family") or {}).values()) for d in ds]
        print(f"{n:>8} {len(ds):>5} {h.mean():>10.2f} [{h.min():.2f},{h.max():.2f}]"
              f"{'':>6} {s.mean():>6.2f} {b.mean():>8.2f} "
              f"{np.mean(ret):>6.1f}/{len(fams)}")

    print("\nper held-out family (mean across seeds):")
    if fams:
        print(f"{'families':>8} " + " ".join(f"{k.replace('f_',''):>9}" for k in fams))
        for n in sorted(runs):
            row = []
            for k in fams:
                vals = [d["per_family"][k] for d in runs[n] if d.get("per_family")]
                row.append(f"{np.mean(vals):>9.2f}")
            print(f"{n:>8} " + " ".join(row))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
