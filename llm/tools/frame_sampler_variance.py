#!/usr/bin/env python3
"""Sampler variance: the real error bar for a coverage effect.

One deterministic training run per data draw. The CUDA seed is fixed, dropout is 0 and LoRA B
starts at 0, so repeating a run is redundant; resampling the *data* is the variance source.

Reads target/prospective/prospective_<shape>_{A,B}[_t<seed>].json and reports per-draw
target/control accuracies and the A-B gap, with mean and range. If a seed is missing on one arm
the pair is skipped rather than guessed.

    python llm/tools/frame_sampler_variance.py --shape tri_area
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


def _seed_of(path: Path, arm: str, shape: str) -> int:
    m = re.fullmatch(rf"prospective_{re.escape(shape)}_{arm}(?:_t(\d+))?\.json", path.name)
    if not m:
        raise ValueError(path.name)
    return int(m.group(1)) if m.group(1) else 11


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--shape", default="tri_area")
    ap.add_argument("--dir", default=str(REPO / "target" / "prospective"))
    a = ap.parse_args()
    d = Path(a.dir)

    A = {_seed_of(p, "A", a.shape): json.loads(p.read_text()) for p in d.glob(f"prospective_{a.shape}_A*.json")}
    B = {_seed_of(p, "B", a.shape): json.loads(p.read_text()) for p in d.glob(f"prospective_{a.shape}_B*.json")}
    seeds = sorted(set(A) & set(B))
    if not seeds:
        print("no paired draws; nothing to report")
        return 2

    print(f"shape {a.shape} | sampler draws {seeds} (seed 11 is the registered run)")
    print(f"{'draw':>5}{'A_target':>10}{'B_target':>10}{'gap':>7}{'A_ctrl':>8}{'B_ctrl':>8}")
    gs, as_, bs = [], [], []
    for s in seeds:
        x, y = A[s]["target"], B[s]["target"]
        g = x - y
        gs.append(g); as_.append(x); bs.append(y)
        print(f"{s:>5}{x:>10.2f}{y:>10.2f}{g:>7.2f}"
              f"{A[s]['control']:>8.2f}{B[s]['control']:>8.2f}")
    print(f"\nA target  mean {sum(as_)/len(as_):.3f}  range [{min(as_):.2f}, {max(as_):.2f}]")
    print(f"B target  mean {sum(bs)/len(bs):.3f}  range [{min(bs):.2f}, {max(bs):.2f}]")
    print(f"gap       mean {sum(gs)/len(gs):.3f}  range [{min(gs):.2f}, {max(gs):.2f}]  "
          f"sign consistent: {all(g > 0 for g in gs)}")
    return 0 if all(g > 0 for g in gs) else 1


if __name__ == "__main__":
    raise SystemExit(main())
