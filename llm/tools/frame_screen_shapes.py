#!/usr/bin/env python3
"""Screen candidate shapes for the prospective test: which ones does the base model already do?

The prospective test requires headroom (base >= 0.80) to test *preservation*. This measures base
accuracy on a set of shapes that appear in no previous experiment, so a valid target can be chosen
before the test is pre-registered.

    python llm/tools/frame_screen_shapes.py
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import frame_steer_discover as fsd  # noqa: E402
import frame_capability_realization as fcr  # noqa: E402
import frame_shape_mixture as sm  # noqa: E402

REPO = HERE.parents[1]


def _tri_area(r):
    a, b = r.randint(4, 40), r.randint(4, 40)
    if a * b % 2:
        return _tri_area(r)
    return (f"A triangle has base {a} and height {b}. What is its area?",
            f"{a}*{b}/2")


def _avg3(r):
    xs = [r.randrange(2, 60, 2) for _ in range(3)]
    if sum(xs) % 3:
        return _avg3(r)
    return (f"What is the average of {xs[0]}, {xs[1]} and {xs[2]}?",
            f"({xs[0]}+{xs[1]}+{xs[2]})/3")


def _pct_of_pct(r):
    n, p, q = r.choice([1000, 2000, 4000, 10000]), r.choice([10, 20, 25, 50]), r.choice([10, 20, 50])
    if n * p * q % 10000:
        return _pct_of_pct(r)
    return (f"What is {q}% of {p}% of {n}?", f"{n}*{p}/100*{q}/100")


def _disc_fee(r):
    n, p = r.choice([100, 200, 300, 400]), r.choice([10, 20, 25])
    fee = r.choice([5, 10, 15])
    if n * (100 - p) % 100:
        return _disc_fee(r)
    return (f"A {n} dollar item is {p}% off and has a {fee} dollar delivery fee. "
            f"What is the total in dollars?", f"{n}*({100-p})/100+{fee}")


def _unit_cmp(r):
    p1, q1 = r.randint(2, 15), r.randint(2, 9)
    p2, q2 = r.randint(2, 15), r.randint(2, 9)
    if p1 * q1 <= p2 * q2:
        return _unit_cmp(r)
    return (f"Bundle A is {q1} items at {p1} dollars each; bundle B is {q2} items at {p2} dollars "
            f"each. How much more does A cost, in dollars?", f"{p1}*{q1}-{p2}*{q2}")


def _hours_min(r):
    h, m = r.randint(1, 9), r.choice([0, 15, 30, 45])
    return (f"A film runs {h} hours and {m} minutes. How many minutes is that?", f"{h}*60+{m}")


CAND = {"tri_area": _tri_area, "avg3": _avg3, "pct_of_pct": _pct_of_pct,
        "disc_fee": _disc_fee, "unit_cmp": _unit_cmp, "hours_min": _hours_min}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="qwen25-1.5b-instruct")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    name = fsd.REGISTRY.get(a.model, a.model)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).to(a.device).eval()

    def predict(q):
        ids = tok(sm.make_prompt(q), return_tensors="pt").input_ids.to(a.device)
        with torch.no_grad():
            o = model.generate(ids, max_new_tokens=32, do_sample=False, pad_token_id=tok.eos_token_id)
        try:
            return int(round(float(fcr.safe_eval(fcr.parse_expr(
                tok.decode(o[0, ids.shape[1]:], skip_special_tokens=True))))))
        except Exception:
            return None

    rng = random.Random(21)
    print("base accuracy on candidate shapes (need >= 0.80 for a preservation test):")
    rows = {}
    for name_, fn in CAND.items():
        ok = 0
        for _ in range(a.n):
            q, e = fn(rng)
            v = fcr.safe_eval(e)
            ok += int(predict(q) == int(v))
        rows[name_] = ok / a.n
        print(f"   {name_:<12} {rows[name_]:.2f}")
    best = max(rows, key=rows.get)
    print(f"\nbest candidate: {best} at {rows[best]:.2f}"
          + ("  -> usable" if rows[best] >= 0.80 else "  -> none usable; need other shapes"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
