#!/usr/bin/env python3
"""The exact half: a carry-scan kernel, and a test of whether the model's errors are dropped carries.

Two things, both cheap and exact:

1. REFERENCE KERNEL. a*b in base 10 is a bilinear form over the digits (a rank-1 matmul,
   D[i,j] = a_i * b_j) followed by anti-diagonal sums and a carry prefix-scan. This implements it
   and verifies it exactly on random operands up to 6 digits. This is the module the error data
   says is missing from the network; it is exact by construction.

2. DROPPED-CARRY TEST. Take the model's wrong answers from frame_arith_error and ask: is the
   prediction reproduced by running the SAME algorithm with exactly one carry forced to zero?
   If most wrong answers are one dropped carry, the mechanism is not 'approximate arithmetic' --
   it is a single lost carry in the scan.

    python llm/tools/frame_carry_scan.py --arith target/arith/arith_qwen25-7b-instruct.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def positional_sums(a: int, b: int):
    ad = [int(c) for c in str(a)][::-1]
    bd = [int(c) for c in str(b)][::-1]
    D = np.outer(ad, bd)                      # the bilinear form (rank-1 matmul)
    K = len(ad) + len(bd)
    S = np.zeros(K, dtype=int)
    for i in range(len(ad)):
        for j in range(len(bd)):
            S[i + j] += int(D[i, j])
    return S


def scan(S, drop=None):
    """Carry scan. If drop=k, the carry out of position k is forced to zero."""
    digits, c = [], 0
    for k in range(len(S)):
        t = int(S[k]) + c
        digits.append(t % 10)
        c = t // 10
        if drop is not None and k == drop:
            c = 0
    while c:
        digits.append(c % 10)
        c //= 10
    return sum(d * 10 ** i for i, d in enumerate(digits))


def kernel(a: int, b: int) -> int:
    return scan(positional_sums(a, b))


def selftest() -> int:
    rng = np.random.default_rng(0)
    bad = 0
    for _ in range(20000):
        da, db = rng.integers(1, 7), rng.integers(1, 7)
        a = int(rng.integers(10 ** (da - 1), 10 ** da))
        b = int(rng.integers(10 ** (db - 1), 10 ** db))
        if kernel(a, b) != a * b:
            bad += 1
    print(f"kernel selftest: {20000 - bad}/20000 exact up to 6x6 digits")
    return bad


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arith", default="target/arith/arith_qwen25-7b-instruct.json")
    a = ap.parse_args()

    bad = selftest()
    p = Path(a.arith)
    if not p.exists():
        print(f"(no arith artifact at {p}; kernel verified, dropped-carry test skipped)")
        return 0 if bad == 0 else 1

    d = json.loads(p.read_text())
    wrong = [r for r in d["rows"] if not r["ok"] and r["pred"] is not None]
    explained = 0
    distances = []
    examples = []
    for r in wrong:
        S = positional_sums(r["a"], r["b"])
        hits = [k for k in range(len(S)) if scan(S, drop=k) == r["pred"]]
        if hits:
            explained += 1
            if len(examples) < 4:
                examples.append((r["a"], r["b"], r["true"], r["pred"], hits))
        # how many single-digit changes separate them
        s, t = str(r["pred"]).zfill(len(str(r["true"]))), str(r["true"])
        distances.append(sum(1 for x, y in zip(s, t) if x != y))

    n = max(1, len(wrong))
    print(f"== dropped-carry test :: {d['model'].split('/')[-1]} ==")
    print(f"   wrong answers: {len(wrong)}")
    print(f"   explained by exactly one dropped carry: {explained}/{len(wrong)} = {explained / n:.2f}")
    if examples:
        for x, y, t, pr, hits in examples:
            print(f"     {x}*{y}={t} -> {pr}  (drop carry at positions {hits})")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
