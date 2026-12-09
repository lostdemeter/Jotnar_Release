#!/usr/bin/env python3
"""Summarise unsupervised micro-LLM runs across seeds and regimes."""
import glob
import json
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[2]
A = "4.0"


def load(obj, regime):
    return [json.load(open(p)) for p in
            sorted(glob.glob(str(REPO / "target/micro-unsup" / f"unsup_{obj}_{regime}_s*.json")))]


def fmt(rows, fn):
    xs = [fn(r) for r in rows]
    return f"{np.mean(xs):.2f} [{np.min(xs):.2f},{np.max(xs):.2f}]"


ROWS = [
    ("transfer sent", lambda r: r["battery"]["transfer_sent"]),
    ("transfer form", lambda r: r["battery"]["transfer_form"]),
    ("battery cross s_on_f", lambda r: r["battery"]["cross_sent_on_form"]),
    ("+v_sent neg->pos", lambda r: r["causal"]["sweep"][A]["sent"]["neg_to_pos"]),
    ("+v_sent form_kept", lambda r: r["causal"]["sweep"][A]["sent"]["form_kept"]),
    ("+v_form inf->formal", lambda r: r["causal"]["sweep"][A]["form"]["inf_to_formal"]),
    ("+v_form sent_kept", lambda r: r["causal"]["sweep"][A]["form"]["sent_kept"]),
    ("random neg->pos", lambda r: r["causal"]["sweep"][A]["random"]["neg_to_pos"]),
]


def main():
    print("predictive (unsupervised), by marker regime")
    cols = [("factorized", load("predictive", "factorized")),
            ("fused", load("predictive", "fused")),
            ("fixed", load("predictive", "fixed"))]
    print(f"{'metric':24s} " + " ".join(f"{n:>18s}" for n, _ in cols))
    for name, fn in ROWS:
        print(f"{name:24s} " + " ".join(f"{fmt(rows, fn):>18s}" for _, rows in cols))
    print("\nnull (unsupervised, factor has no predictive role)")
    nulls = load("null", "factorized")
    for name, fn in ROWS:
        print(f"{name:24s} {fmt(nulls, fn):>18s}")


if __name__ == "__main__":
    main()
