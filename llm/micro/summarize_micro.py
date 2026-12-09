#!/usr/bin/env python3
"""Summarise micro-LLM frame runs across seeds."""
import glob
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


def load(regime):
    rows = []
    for p in sorted(glob.glob(str(REPO / "target/micro" / f"micro_{regime}_s*.json"))):
        rows.append(json.load(open(p)))
    return rows


def stat(rows, fn):
    xs = [fn(r) for r in rows]
    return float(np.mean(xs)), float(np.min(xs)), float(np.max(xs))


def fmt(rows, fn):
    m, lo, hi = stat(rows, fn)
    return f"{m:.2f} [{lo:.2f},{hi:.2f}]"


def main():
    print(f"{'metric':26s} " + " ".join(f"{r:>18s}" for r in ("factorized", "fused", "fixed")))
    regs = {r: load(r) for r in ("factorized", "fused", "fixed")}
    a = "4.0"
    rows_spec = [
        ("base_acc", lambda r: r["causal"]["base_accuracy"]),
        ("transfer sent", lambda r: r["battery"]["transfer_sent"]),
        ("transfer form", lambda r: r["battery"]["transfer_form"]),
        ("content sent same", lambda r: r["battery"]["content_sent"][0]),
        ("battery cross s_on_f", lambda r: r["battery"]["cross_sent_on_form"]),
        ("battery cross f_on_s", lambda r: r["battery"]["cross_form_on_sent"]),
        ("+v_sent neg_to_pos", lambda r: r["causal"]["sweep"][a]["sent"]["neg_to_pos"]),
        ("+v_sent form_kept", lambda r: r["causal"]["sweep"][a]["sent"]["form_kept_under_sent"]),
        ("+v_sent pos_stayed", lambda r: r["causal"]["sweep"][a]["sent"]["pos_stayed"]),
        ("+v_form inf_to_formal", lambda r: r["causal"]["sweep"][a]["form"]["inf_to_formal"]),
        ("+v_form sent_kept", lambda r: r["causal"]["sweep"][a]["form"]["sent_kept_under_form"]),
        ("+v_form formal_stayed", lambda r: r["causal"]["sweep"][a]["form"]["formal_stayed"]),
        ("random neg_to_pos", lambda r: r["causal"]["sweep"][a]["random"]["neg_to_pos"]),
        ("sum both_flip", lambda r: r["causal"]["sweep"][a]["sum"]["both_flip"]),
    ]
    for name, fn in rows_spec:
        print(f"{name:26s} " + " ".join(f"{fmt(regs[r], fn):>18s}" for r in ("factorized", "fused", "fixed")))


if __name__ == "__main__":
    main()
