#!/usr/bin/env python3
"""Deterministic, seedless Rademacher JL/feature projection from Riemann-zero phases.

    phase_n(K) = gamma_n * K  (mod 2*pi)
    R[n, j]    = sign(cos(gamma_n * (j+1))) / sqrt(r)

No RNG, no seed, no state. The Montgomery-Odlyzko spacing makes the entries
behave like a random sign matrix; on d=1536 -> r=64 the pairwise-distance
distortion matches random Gaussian/Rademacher (std 0.177 vs 0.183/0.184).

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
    """r x d seedless Rademacher projection."""
    g = gammas(r)
    j = np.arange(1, d + 1)
    return np.where(np.cos(np.outer(g, j)) >= 0.0, 1.0, -1.0) / np.sqrt(r)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--d", type=int, default=1536)
    ap.add_argument("--r", type=int, default=64)
    ap.add_argument("--out", default=None, help="write the matrix as .npy")
    a = ap.parse_args()
    R = projection(a.d, a.r)
    if a.out:
        np.save(a.out, R)
        print(f"wrote {a.out} {R.shape}")
    else:
        print(json.dumps({"d": a.d, "r": a.r, "first_row": R[0, :8].tolist()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
