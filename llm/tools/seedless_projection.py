#!/usr/bin/env python3
"""Deterministic, seedless JL/feature projections from Riemann-zero phases.

Sign basis (default):

    phase_n(K) = gamma_n * K  (mod 2*pi)
    digit_n(K) = floor(B * phase/2pi);  B=2 -> one bit, mapped to +-1
    R[n, j]    = +1/sqrt(r) if (gamma_n * j mod 2*pi) < pi else -1/sqrt(r)

Orthogonal basis (`--basis hadamard`):

    D_j    = +-1 from one gamma_1 phase (a deterministic sign diagonal)
    H      = normalized Hadamard of the next power of two >= d
    R      = sqrt(n2/r) * (H D)[:r, :d]

H D has orthonormal rows, so at r = n2 the map is an exact isometry and the
1/sqrt(d) distortion floor of the sign basis disappears; a subsampled block is a
Parseval frame (a standard seeded-free subsampled randomized Hadamard transform).
d is zero-padded to n2; exactness needs r = n2, not r = d.

No RNG, no seed, no state. `--measure` reproduces the distance-distortion table
in docs/GEOMETRIC_DOWNCAST.md (d=1536 -> r=64 over 200 vectors) for the chosen
basis.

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


def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p *= 2
    return p


def _hadamard(n: int) -> np.ndarray:
    h = np.array([[1.0]])
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    assert h.shape[0] == n
    return h / np.sqrt(n)


def projection(d: int, r: int, basis: str = "sign") -> np.ndarray:
    """r x d seedless projection: the sign primitive or an orthogonal Hadamard."""
    if basis == "sign":
        g = gammas(r)
        j = np.arange(1, d + 1)
        phase = np.mod(np.outer(g, j) / (2.0 * np.pi), 1.0)
        return np.where(phase < 0.5, 1.0, -1.0) / np.sqrt(r)
    if basis == "hadamard":
        n2 = _next_pow2(d)
        if r > n2:
            raise ValueError(f"hadamard rank {r} exceeds the padded dimension {n2}")
        if zetazero is None:
            raise ValueError("mpmath is required for the hadamard basis (gamma_1 diagonal)")
        g = float(zetazero(1).imag)
        # Same 1-based phase index as the sign basis.
        j = np.arange(1, n2 + 1)
        diag = np.where(np.mod(g * j / (2.0 * np.pi), 1.0) < 0.5, 1.0, -1.0)
        h = _hadamard(n2) * diag
        # Columns past d are the zero-padded inputs; truncating is exact.
        return h[:r, :d] * np.sqrt(n2 / r)
    raise ValueError(f"unknown basis {basis!r} (use sign|hadamard)")


def measure(d: int, r: int, n: int, basis: str = "sign") -> dict:
    """Pairwise squared-distance distortion: basis vs Gaussian vs Rademacher.

    The RNG sequence matches the experiment that produced the table in
    docs/GEOMETRIC_DOWNCAST.md.
    """
    Rg = projection(d, r, basis)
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
    return {"d": d, "r": r, "basis": basis, "vectors": n, "pairs": int(len(ia)), "rows": rows}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--d", type=int, default=1536)
    ap.add_argument("--r", type=int, default=64)
    ap.add_argument("--basis", choices=["sign", "hadamard"], default="sign")
    ap.add_argument("--out", default=None, help="write the matrix as .npy")
    ap.add_argument("--measure", action="store_true", help="print the distance-distortion table row")
    ap.add_argument("--vectors", type=int, default=200, help="vectors for --measure")
    a = ap.parse_args()
    try:
        if a.measure:
            print(json.dumps(measure(a.d, a.r, a.vectors, a.basis)))
            return 0
        R = projection(a.d, a.r, a.basis)
    except ValueError as e:
        raise SystemExit(f"seedless_projection: {e}")
    if a.out:
        np.save(a.out, R)
        print(f"wrote {a.out} {R.shape}")
    else:
        print(json.dumps({"d": a.d, "r": a.r, "basis": a.basis, "first_row": R[0, :8].tolist()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
