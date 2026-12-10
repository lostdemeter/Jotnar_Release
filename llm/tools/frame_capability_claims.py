#!/usr/bin/env python3
"""Does the model's CLAIMED program output match what the interpreter actually returns?

The `code` realization separates two abilities that are easy to conflate:
  - writing the expression          (structural -- easy)
  - knowing what the expression is   (arithmetic -- the actual bottleneck)

When a model writes `print(76 * 54)` and then appends `Output: 4150.4`, the program is right and
the claim is wrong. This reads the stored `out` text of code rows, re-executes the emitted code
with the same safe evaluator the battery used, and compares:

    exec_value   the interpreter's result for the emitted code
    claim        the number the model says the code outputs
    answer       the true answer

Only meaningful for runs whose `code` realization does NOT forbid prose (the model must state an
output for there to be a claim). Prints a table and writes claims_<model>.json.

    python llm/tools/frame_capability_claims.py --dir demos/geometric-downcast/content/capability-realization/diagnostic-run1
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import frame_capability_realization as fc  # noqa: E402

CLAIM_RE = re.compile(r"(?:Output|output|Result|result)\s*:?\s*[`\s]*\n?\s*(-?\d[\d,]*(?:\.\d+)?)")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", required=True)
    a = ap.parse_args()
    files = sorted(Path(a.dir).glob("capreal_*.json"))
    if not files:
        raise SystemExit(f"no capreal_*.json under {a.dir}")

    print(f"{'model':<26} {'claimed':>8} {'claim=exec':>10} {'expr right':>10} {'claim right':>11}")
    for f in files:
        d = json.loads(f.read_text())
        rows = d["realizations"]["code"]["rows"]
        have = agree = expr_ok = claim_ok = 0
        detail = []
        for r in rows:
            m = CLAIM_RE.findall(r["out"])
            if not m:
                continue
            try:
                cv = float(m[-1].replace(",", ""))
            except ValueError:
                continue
            ev, how = fc.extract(r["out"], "code")
            have += 1
            agree += int(ev is not None and abs(cv - ev) < 0.5)
            expr_ok += int(ev == r["ans"])
            claim_ok += int(abs(cv - r["ans"]) < 0.5)
            if ev is not None and abs(cv - ev) >= 0.5:
                detail.append({"q": r["q"], "exec": ev, "claim": cv, "ans": r["ans"]})
        n = max(1, have)
        print(f"{d['model'].split('/')[-1]:<26} {have:>8} {agree / n:>10.2f}"
              f" {expr_ok / n:>10.2f} {claim_ok / n:>11.2f}")
        for x in detail[:2]:
            print(f"    e.g. exec {x['exec']} vs claim {x['claim']} (true {x['ans']})")
        (Path(a.dir) / f"claims_{f.stem.replace('capreal_', '')}.json").write_text(
            json.dumps({"model": d["model"], "rows_with_claim": have,
                        "claim_matches_exec": agree / n,
                        "expression_right": expr_ok / n,
                        "claim_right": claim_ok / n,
                        "disagreements": detail}, indent=2))
    print("\nclaim=exec : the model can read its own program's result.")
    print("expr right : the emitted program computes the true answer.")
    print("claim right: the model's stated result is the true answer.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
