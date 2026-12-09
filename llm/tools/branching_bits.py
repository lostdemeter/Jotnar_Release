#!/usr/bin/env python3
"""Branching bits: a recursive horn tree as an exact encoder/decoder.

The image is a stem that bifurcates into nested horns, each terminal horn an
output, with a rotation at every branch. Model it as a two-map IFS:

    f_b(x) = c * R(s_b * theta) x + t_b ,   b in {0,1}

The attractor K = f_0(K) U f_1(K) is a Cantor-like set of curves (the horn tree).

  - a point has an ITINERARY (bits) = which branch it falls into at each level;
  - the ENCODER is the itinerary map (point -> bits);
  - the DECODER is a SECTION: pick one point per cylinder (a choice of x0);
  - the fiber of a bit string is the cylinder (a continuum), so decode(encode(x))
    is a different point in the same fiber, and encode(decode(bits)) = bits.

This is exact; run it to see the leaf count, the round trip, and the section.

    python llm/tools/branching_bits.py
"""
from __future__ import annotations

import json

import numpy as np

THETA = np.pi / 3.0
C = 0.45
T = {0: np.array([-0.55, 0.0]), 1: np.array([0.55, 0.0])}
SIGN = {0: +1.0, 1: -1.0}


def R(a):
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


def f(b, x):
    return C * (R(SIGN[b] * THETA) @ x) + T[b]


def finv(b, x):
    return R(-SIGN[b] * THETA) @ ((x - T[b]) / C)


def decode(bits, x0):
    """A SECTION: apply the branch maps to a fixed representative x0."""
    x = np.array(x0, dtype=float)
    for b in bits:
        x = f(b, x)
    return x


def encode(x, n):
    """Recover the itinerary by nearest image center (images are disjoint)."""
    bits = []
    y = np.array(x, dtype=float)
    for _ in range(n):
        b = 0 if np.linalg.norm(y - T[0]) < np.linalg.norm(y - T[1]) else 1
        bits.append(b)
        y = finv(b, y)
    return bits


def bits_of(i, n):
    return [int(b) for b in format(i, f"0{n}b")]


def main() -> int:
    gap = float(np.linalg.norm(T[0] - T[1]) - 2 * C)
    depth = 6
    rng = np.random.default_rng(0)

    # exact IFS codebook: 2^depth leaves, each a codeword
    codebook = [(bits_of(i, depth), decode(bits_of(i, depth), [0.0, 0.0]))
                for i in range(2 ** depth)]

    def encode_cb(x, cb):
        return min(cb, key=lambda bc: np.linalg.norm(np.array(x) - bc[1]))[0]

    # round trip within the section
    ok = 0
    trials = 20
    for _ in range(trials):
        bits = [int(b) for b in rng.integers(0, 2, size=depth)]
        x = decode(bits, [0.0, 0.0])
        ok += int(encode_cb(x, codebook) == bits)

    # fiber: different sections, same bits, different points
    bits = [1, 0, 1, 1, 0, 1]
    sections = [[0.0, 0.0], [0.2, -0.1], [-0.3, 0.15]]
    pts = [decode(bits, s) for s in sections]
    re = [encode_cb(p, codebook) == bits for p in pts]

    out = {
        "ifs": {"theta_deg": 60.0, "contraction": C, "translations": {str(k): v.tolist() for k, v in T.items()}},
        "image_disjoint_gap": gap,
        "leaves": {"depth": depth, "n_leaves": 2 ** depth},
        "round_trip_decode_encode": f"{ok}/{trials}",
        "section_demo": {"bits": bits,
                         "section_points": [p.tolist() for p in pts],
                         "reencoded": re},
        "note": "encode is many-to-one; decode is a section. encode(decode(bits))=bits; decode(encode(x)) need not equal x.",
    }
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
