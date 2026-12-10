#!/usr/bin/env python3
"""Certify the arithmetic kernel: differential, algebraic, length, and depth properties.

The kernel is the exact half of the pipeline, so it gets the treatment a reference implementation
should get — not "it looked right on a few examples":

  1. differential   vs Python's arbitrary-precision int on 200k random cases (1..8 digits,
                    including zeros inside operands)
  2. algebraic      commutativity, distributivity, multiply-by-power-of-ten shift
  3. length         exact on 1..10 digits (sampled), so it is not tuned to a width
  4. edge cases     0, 1, 9, 10^k, operands containing zeros
  5. depth          a PARALLEL prefix-scan form of the carry (function composition over the
                    bounded carry domain, Hillis-Steele) reproduces the sequential scan exactly,
                    which is what licenses the claim "carry = scan of depth O(log d)"

Writes a certificate JSON with counts, the seed, and a corpus hash. This is a measurement
infrastructure artifact, not a Jotnar certificate: it proves statements about *this* Python kernel.

    python llm/tools/frame_kernel_certify.py --n 200000
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def positional_sums(a: int, b: int):
    ad = [int(c) for c in str(a)][::-1]
    bd = [int(c) for c in str(b)][::-1]
    S = [0] * (len(ad) + len(bd))
    for i, x in enumerate(ad):
        for j, y in enumerate(bd):
            S[i + j] += x * y
    return S


def scan(S, drop=None):
    digits, c = [], 0
    for k, s in enumerate(S):
        t = s + c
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


# ---- parallel prefix carry: functions over a bounded carry domain ---------------------------
def _seg_fn(s: int, nv: int):
    """f(c) = (carry_out, digit) for a single positional sum."""
    return ([min(nv - 1, (s + c) // 10) for c in range(nv)],
            [(s + c) % 10 for c in range(nv)])


def _compose(f, g):
    """(g o f)(c) = g(f(c))."""
    fn, fd = f
    gn, gd = g
    return ([gn[fn[c]] for c in range(len(fn))], [gd[fn[c]] for c in range(len(fn))])


def kernel_parallel(a: int, b: int) -> int:
    S = positional_sums(a, b)
    nv = 1
    while nv <= sum(S) // 10 + 1:
        nv *= 2
    fns = [_seg_fn(s, nv) for s in S]
    # Hillis-Steele inclusive prefix scan over function composition
    step = 1
    while step < len(fns):
        new = list(fns)
        for i in range(len(fns) - 1, step - 1, -1):
            new[i] = _compose(fns[i - step], fns[i])
        fns = new
        step *= 2
    # fns[k] is the composition of segments 0..k, so it must be applied to the INITIAL carry (0).
    # Applying it to the running carry double-counts the prefix -- the property test caught this.
    digits = [fns[k][1][0] for k in range(len(S))]
    c = fns[-1][0][0]
    while c:
        digits.append(c % 10)
        c //= 10
    return sum(d * 10 ** i for i, d in enumerate(digits))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=200000)
    ap.add_argument("--seed", type=int, default=20261210)
    ap.add_argument("--max-digits", type=int, default=8)
    ap.add_argument("--out", default="target/kernel")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    res = {"seed": a.seed, "n": a.n, "max_digits": a.max_digits}

    # 1. differential
    bad = []
    for _ in range(a.n):
        da, db = int(rng.integers(1, a.max_digits + 1)), int(rng.integers(1, a.max_digits + 1))
        x = int(rng.integers(0, 10 ** da))
        y = int(rng.integers(0, 10 ** db))
        if kernel(x, y) != x * y:
            bad.append((x, y))
    res["differential"] = {"n": a.n, "failures": len(bad), "examples": bad[:5]}

    # 2. algebraic
    com_bad = dis_bad = shift_bad = 0
    for _ in range(20000):
        x = int(rng.integers(1, 10 ** 4)); y = int(rng.integers(1, 10 ** 4))
        z = int(rng.integers(1, 10 ** 3))
        com_bad += kernel(x, y) != kernel(y, x)
        dis_bad += kernel(x, y + z) != kernel(x, y) + kernel(x, z)
        shift_bad += kernel(x * 10, y) != kernel(x, y) * 10
    res["algebraic"] = {"commutativity_failures": com_bad, "distributivity_failures": dis_bad,
                        "shift_failures": shift_bad}

    # 3. length
    length = {}
    for d in range(1, 11):
        ok = 0
        for _ in range(2000):
            x = int(rng.integers(10 ** (d - 1), 10 ** d))
            y = int(rng.integers(10 ** (d - 1), 10 ** d))
            ok += kernel(x, y) == x * y
        length[d] = ok / 2000
    res["length_exact_rate"] = length

    # 4. edge cases
    edge = {}
    for x, y in [(0, 0), (0, 7), (1, 1), (9, 9), (10, 10), (100, 100), (101, 101),
                 (1000, 1000), (123456, 789012), (999999, 999999), (10 ** 9, 10 ** 9),
                 (10203, 40506), (0, 10 ** 9)]:
        edge[f"{x}*{y}"] = kernel(x, y) == x * y
    res["edge"] = edge

    # 5. parallel depth form vs sequential
    par_bad = 0
    par_n = 5000
    for _ in range(par_n):
        da, db = int(rng.integers(1, 6)), int(rng.integers(1, 6))
        x = int(rng.integers(0, 10 ** da)); y = int(rng.integers(0, 10 ** db))
        par_bad += kernel_parallel(x, y) != kernel(x, y)
    res["parallel_scan"] = {"n": par_n, "failures": par_bad,
                            "depth": "ceil(log2(d)) compositions over the carry domain"}

    corpus = f"{a.seed}:{a.n}:{a.max_digits}".encode()
    res["corpus_sha256"] = hashlib.sha256(corpus).hexdigest()
    res["ok"] = (res["differential"]["failures"] == 0 and com_bad == 0 and dis_bad == 0
                 and shift_bad == 0 and all(v == 1.0 for v in length.values())
                 and all(edge.values()) and par_bad == 0)

    print(f"== kernel certification ==")
    print(f"   differential  {a.n - len(bad)}/{a.n} exact ({a.max_digits} digits max)")
    print(f"   algebraic     comm {com_bad}  distrib {dis_bad}  shift {shift_bad} (of 20000 each)")
    print("   length        " + " ".join(f"{d}d:{v:.0%}" for d, v in length.items()))
    print(f"   edge cases    {sum(edge.values())}/{len(edge)}")
    print(f"   parallel scan {par_n - par_bad}/{par_n} match; depth O(log d)")
    print(f"   corpus sha256 {res['corpus_sha256'][:16]}…")
    print(f"   RESULT: {'PASS' if res['ok'] else 'FAIL'}")
    (out / "kernel_certificate.json").write_text(json.dumps(res, indent=2))
    print("wrote", out / "kernel_certificate.json")
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
