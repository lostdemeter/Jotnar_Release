#!/usr/bin/env python3
"""Summarize capability-vs-realization runs into a cross-model table.

Reads target/capability-realization/capreal_*.json and prints, per model:
  - accuracy per realization with the truncation rate (a truncated generation is not a wrong answer)
  - accuracy split by item kind (easy / hard / word)
  - the three gains (format-only, compute, tool) and the two interface taxes
  - item-level agreement with `direct`
  - the paired gates and the direction lever result

    python llm/tools/frame_capability_summary.py --dir target/capability-realization
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

REAL = ["direct", "cot", "json", "latex", "code"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", default="target/capability-realization")
    a = ap.parse_args()
    files = sorted(Path(a.dir).glob("capreal_*.json"))
    if not files:
        raise SystemExit(f"no capreal_*.json under {a.dir}")
    data = [json.loads(p.read_text()) for p in files]
    models = [d["model"].split("/")[-1] for d in data]
    w = max(len(m) for m in models + ["model"])

    print(f"{'model':<{w}} " + " ".join(f"{r:>7}" for r in REAL)
          + "   fmt  comp   tool  tax*  tax+")
    for m, d in zip(models, data):
        acc = {k: d["realizations"][k]["acc"] for k in REAL}
        dec = d["decomposition"]
        print(f"{m:<{w}} " + " ".join(f"{acc[r]:>7.2f}" for r in REAL)
              + f"  {dec['format_only_gain']:+.2f} {dec['compute_gain']:+.2f}"
              + f"  {dec['tool_gain']:+.2f}  {dec['interface_tax_model_only']:.2f}"
              + f"  {dec['interface_tax_with_tool']:.2f}")

    print("\ntruncation / ambiguity per realization (both must be <= 0.10 to gate):")
    for m, d in zip(models, data):
        print(f"  {m}: " + " ".join(
            f"{r} {d['realizations'][r]['truncation']:.2f}/{d['realizations'][r].get('ambiguous', 0):.2f}"
            for r in REAL))

    print("\nper-kind accuracy (easy / hard / word):")
    for m, d in zip(models, data):
        print(f"  {m}")
        for r in REAL:
            k = d["decomposition"]["kind_acc"][r]
            print(f"    {r:>6}: {k['easy']:.2f} / {k['hard']:.2f} / {k['word']:.2f}")

    print("\nitem-level agreement vs direct (both right / only direct / only real / both wrong):")
    for m, d in zip(models, data):
        base = [x["ok"] for x in d["realizations"]["direct"]["rows"]]
        out = []
        for r in REAL[1:]:
            cur = [x["ok"] for x in d["realizations"][r]["rows"]]
            out.append(f"{r} {sum(1 for x, y in zip(base, cur) if x and y)}"
                       f"/{sum(1 for x, y in zip(base, cur) if x and not y)}"
                       f"/{sum(1 for x, y in zip(base, cur) if not x and y)}"
                       f"/{sum(1 for x, y in zip(base, cur) if not x and not y)}")
        print(f"  {m}: " + " | ".join(out))

    print("\npaired gates vs direct (improved/worsened, p, comparable, effect):")
    for m, d in zip(models, data):
        bits = []
        for r in REAL[1:]:
            c = d["comparisons"][r]
            bits.append(f"{r} +{c['improved']}/-{c['worsened']} p={c['p']:.3f}"
                        f" {'cmp' if c['comparable'] else 'NOCMP'}"
                        f" {'YES' if c['realization_effect'] else 'no'}")
        print(f"  {m}: " + " | ".join(bits))

    print("\ndirection gate (alpha: +v / -v / null, delta vs direct):")
    for m, d in zip(models, data):
        for al, row in d["steer"].items():
            print(f"  {m} a={al}: {row['plus']:.2f} / {row['minus']:.2f} / {row['null']:.2f}"
                  f"  d+ {row['delta_plus']:+.2f}  dnull {row['delta_null']:+.2f}"
                  f"  -> {'LEVER' if row['capability_lever'] else 'no lever'}")
    print("\n(* tax* = model-only ceiling: direct/cot/json/latex; tax+ = includes the code tool)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
