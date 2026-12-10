#!/usr/bin/env python3
"""Apply the pre-registered battery conditions mechanically. A gate that can say no.

Reads target/battery/battery_{base,A,B}.json (same --shapes) and a prediction file
(target/battery/prediction.json) that was committed BEFORE the A/B runs:

    {"targets": ["hours_min", ...],
     "per_target": {"hours_min": {"base_min": 0.80}, ...},
     "A_min_frac": 0.90, "B_max_frac": 0.30, "gap_min": 0.50}

For each target:
    SKIPPED      base < base_min              (no headroom -> preservation not testable)
    PASS         A >= A_min_frac*base and B <= B_max_frac*base and A-B >= gap_min
    FAIL         otherwise

Exit code is 0 only if every non-skipped target passes and at least one target is testable.

    python llm/tools/frame_battery_summary.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DEFAULT = REPO / "target" / "battery"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", default=str(DEFAULT))
    a = ap.parse_args()
    d = Path(a.dir)
    pred = json.loads((d / "prediction.json").read_text())
    base = json.loads((d / "battery_base.json").read_text())
    A = json.loads((d / "battery_A.json").read_text())
    B = json.loads((d / "battery_B.json").read_text())

    amin = pred["A_min_frac"]
    bmax = pred["B_max_frac"]
    gap_min = pred["gap_min"]

    testable = 0
    failed = 0
    rows = []
    for t in pred["targets"]:
        b = base["target"][t]
        x = A["target"][t]
        y = B["target"][t]
        need_base = pred["per_target"][t]["base_min"]
        if b < need_base:
            rows.append((t, b, x, y, "SKIPPED", f"base {b:.2f} < {need_base:.2f}"))
            continue
        testable += 1
        ok = (x >= amin * b - 1e-9) and (y <= bmax * b + 1e-9) and (x - y >= gap_min - 1e-9)
        if not ok:
            failed += 1
        reasons = []
        if x < amin * b - 1e-9:
            reasons.append(f"A {x:.2f} < {amin*b:.2f}")
        if y > bmax * b + 1e-9:
            reasons.append(f"B {y:.2f} > {bmax*b:.2f}")
        if x - y < gap_min - 1e-9:
            reasons.append(f"gap {x-y:.2f} < {gap_min:.2f}")
        rows.append((t, b, x, y, "PASS" if ok else "FAIL", "; ".join(reasons)))

    print(f"{'target':<14}{'base':>6}{'A':>6}{'B':>6}  verdict")
    for t, b, x, y, v, why in rows:
        print(f"{t:<14}{b:>6.2f}{x:>6.2f}{y:>6.2f}  {v}" + (f"  ({why})" if why else ""))
    print(f"\ntestable {testable} | passed {testable-failed} | failed {failed} | "
          f"skipped {len(rows)-testable}")
    if testable == 0:
        print("INCONCLUSIVE: no target had headroom")
        return 2
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
