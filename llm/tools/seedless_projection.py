#!/usr/bin/env python3
"""Deterministic, seedless Rademacher JL/feature projection from Riemann-zero phases.

    phase_n(K) = gamma_n * K  (mod 2*pi)
    digit_n(K) = floor(B * phase/2pi);  B=2 -> one bit, mapped to +-1
    R[n, j]    = +1/sqrt(r) if (gamma_n * j mod 2*pi) < pi else -1/sqrt(r)

No RNG, no seed, no state. The Montgomery-Odlyzko spacing makes the entries
behave like a random sign matrix. `--measure` reproduces the distance-distortion
table in docs/GEOMETRIC_DOWNCAST.md (d=1536 -> r=64 over 200 vectors).

See docs/GEOMETRIC_DOWNCAST.md and llm/docs/QWEN_PROTOCOL.md.
"""
from __future__ import annotations

import argparse
import json

import numpy as np

try:
    from mpmath import zetazero
except ImportError:  # pragma: no cover
    zetazero = None


def gammas(r: int) -> np.ndarray:
    if zetazero is None:
        raise SystemExit("mpmath is required to compute the zeros: pip install mpmath")
    return np.array([float(zetazero(n).imag) for n in range(1, r + 1)])


def projection(d: int, r: int) -> np.ndarray:
    """r x d seedless Rademacher projection from the digit primitive.

    phase_n(j) = gamma_n * j mod 2*pi; with B=2 the digit is one bit, mapped to
    +-1/sqrt(r).
    """
    g = gammas(r)
    j = np.arange(1, d + 1)
    phase = np.mod(np.outer(g, j) / (2.0 * np.pi), 1.0)
    return np.where(phase < 0.5, 1.0, -1.0) / np.sqrt(r)


def measure(d: int, r: int, n: int) -> dict:
    """Pairwise squared-distance distortion: seedless vs Gaussian vs Rademacher.

    The RNG sequence matches the experiment that produced the table in
    docs/GEOMETRIC_DOWNCAST.md.
    """
    g = gammas(r)
    j = np.arange(1, d + 1)
    Rg = np.where(np.mod(np.outer(g, j) / (2.0 * np.pi), 1.0) < 0.5, 1.0, -1.0) / np.sqrt(r)
    rng = np.random.default_rng(0)
    Rga = rng.standard_normal((r, d)) / np.sqrt(r)
    Rra = np.where(rng.random((r, d)) < 0.5, 1.0, -1.0) / np.sqrt(r)
    X = rng.standard_normal((n, d))
    ia = np.array([i for i in range(n) for jj in range(i + 1, n)])
    ib = np.array([jj for i in range(n) for jj in range(i + 1, n)])
    D0 = np.sum((X[ia] - X[ib]) ** 2, axis=1)
    rows = {}
    for name, R in (("gamma", Rg), ("gaussian", Rga), ("rademacher", Rra)):
        P = X @ R.T
        ratio = np.sum((P[ia] - P[ib]) ** 2, axis=1) / D0
        rows[name] = {
            "mean": float(ratio.mean()),
            "std": float(ratio.std()),
            "p99_abs_dev": float(np.percentile(np.abs(ratio - 1), 99)),
        }
    return {"d": d, "r": r, "vectors": n, "pairs": int(len(ia)), "rows": rows}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--d", type=int, default=1536)
    ap.add_argument("--r", type=int, default=64)
    ap.add_argument("--out", default=None, help="write the matrix as .npy")
    ap.add_argument("--measure", action="store_true", help="print the distance-distortion table row")
    ap.add_argument("--vectors", type=int, default=200, help="vectors for --measure")
    a = ap.parse_args()
    if a.measure:
        print(json.dumps(measure(a.d, a.r, a.vectors)))
        return 0
    R = projection(a.d, a.r)
    if a.out:
        np.save(a.out, R)
        print(f"wrote {a.out} {R.shape}")
    else:
        print(json.dumps({"d": a.d, "r": a.r, "first_row": R[0, :8].tolist()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
