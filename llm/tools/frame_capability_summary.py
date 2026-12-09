#!/usr/bin/env python3
"""Summarize capability-vs-realization runs into a cross-model table.

Reads target/capability-realization/capreal_*.json and prints, per model:
  - accuracy per realization, split by item kind (easy / hard / word)
  - the three gains (format-only, compute, tool)
  - item-level agreement between realizations (does the model get the SAME items right?)
  - the direction lever result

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
    print(f"{'model':<{w}} " + " ".join(f"{r:>7}" for r in REAL) + "   fmt  comp   tool  tax")
    for m, d in zip(models, data):
        acc = {k: d["realizations"][k]["acc"] for k in REAL}
        dec = d["decomposition"]
        print(f"{m:<{w}} " + " ".join(f"{acc[r]:>7.2f}" for r in REAL)
              + f"  {dec['format_only_gain']:+.2f} {dec['compute_gain']:+.2f}"
              + f"  {dec['tool_gain']:+.2f}  {dec['interface_tax']:.2f}")

    print("\nper-kind accuracy (easy / hard / word):")
    for m, d in zip(models, data):
        print(f"  {m}")
        for r in REAL:
            rows = d["realizations"][r]["rows"]
            parts = []
            for kind in ("easy", "hard", "word"):
                sub = [x["ok"] for x in rows if x["kind"] == kind]
                parts.append(f"{np.mean(sub):.2f}" if sub else " -  ")
            fails = d["realizations"][r]["extract_fail"]
            print(f"    {r:>6}: " + " / ".join(parts) + f"   extract-fail {fails:.2f}")

    print("\nitem-level agreement vs direct (both right / only direct / only real / both wrong):")
    for m, d in zip(models, data):
        base = [x["ok"] for x in d["realizations"]["direct"]["rows"]]
        out = []
        for r in REAL[1:]:
            cur = [x["ok"] for x in d["realizations"][r]["rows"]]
            br = sum(1 for x, y in zip(base, cur) if x and y)
            od = sum(1 for x, y in zip(base, cur) if x and not y)
            orr = sum(1 for x, y in zip(base, cur) if not x and y)
            bw = sum(1 for x, y in zip(base, cur) if not x and not y)
            out.append(f"{r} {br}/{od}/{orr}/{bw}")
        print(f"  {m}: " + " | ".join(out))

    print("\ndirection gate (alpha: +v / -v / null, delta vs direct):")
    for m, d in zip(models, data):
        for al, row in d["steer"].items():
            print(f"  {m} a={al}: {row['plus']:.2f} / {row['minus']:.2f} / {row['null']:.2f}"
                  f"  d+ {row['delta_plus']:+.2f}  dnull {row['delta_null']:+.2f}"
                  f"  -> {'LEVER' if row['capability_lever'] else 'no lever'}")

    print("\npaired gates vs direct (improved/worsened, p, realization-effect):")
    for m, d in zip(models, data):
        bits = []
        for r in REAL[1:]:
            c = d["comparisons"][r]
            bits.append(f"{r} +{c['improved']}/-{c['worsened']} p={c['p']:.3f}"
                        f" {'YES' if c['realization_effect'] else 'no'}")
        print(f"  {m}: " + " | ".join(bits))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
