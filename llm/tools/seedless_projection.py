#!/usr/bin/env python3
"""Deterministic, seedless JL/feature projections from Riemann-zero phases.

Sign basis (default):

    phase_n(K) = gamma_n * key(K)  (mod 2*pi)
    digit_n(K) = floor(B * phase/2pi);  B=2 -> one bit, mapped to +-1
    R[n, j]    = +1/sqrt(r) if phase < pi else -1/sqrt(r)

The zeros' randomness lives in the zero index (Montgomery-Odlyzko spacing), not
in the key direction. A *consecutive* key (j = 1..d) makes some zero rows
near-constant (a zero with gamma/(2pi) near an integer) and can duplicate rows;
the default `--key mix64` hashes the key first, which removes that resonance.

Orthogonal basis (`--basis hadamard`):

    D_j    = +-1 from the chosen gamma phase (a deterministic sign diagonal)
    H      = normalized Hadamard of the next power of two >= d
    R      = sqrt(n2/r) * (H D)[:r, :d]

H D has orthonormal rows, so at r = n2 the map is an exact isometry and there is
no 1/sqrt(d) floor; a subsampled block is a Parseval frame. d is zero-padded to
n2; exactness needs r = n2, not r = d.

`--zeros` selects which zeros are used, e.g. `first` (legacy), `stride:2`, or a
comma list of 1-based indices selected by `zero_select.py`. `--check` reports
degenerate rows (constant/duplicate/rank) and exits non-zero if the basis is
defective.

No RNG, no seed, no state. See docs/GEOMETRIC_DOWNCAST.md and
demos/geometric-downcast/qwen/.
"""
from __future__ import annotations

import argparse
import json

import numpy as np

try:
    from mpmath import zetazero
except ImportError:  # pragma: no cover
    zetazero = None

MASK64 = (1 << 64) - 1
PHI = (1 + 5 ** 0.5) / 2


def gammas(r: int) -> np.ndarray:
    if zetazero is None:
        raise SystemExit("mpmath is required to compute the zeros: pip install mpmath")
    return np.array([float(zetazero(n).imag) for n in range(1, r + 1)])


def mix64(x: int) -> int:
    """SplitMix64: a deterministic, seedless key scramble."""
    x = (x + 0x9E3779B97F4A7C15) & MASK64
    z = x
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
    return z ^ (z >> 31)


def key_grid(n: int, key: str) -> np.ndarray:
    j = np.arange(1, n + 1, dtype=np.uint64)
    if key == "linear":
        return j.astype(np.float64)
    if key == "mix64":
        # Keep the phase argument in a range where f64 mod 2*pi is exact enough.
        return np.array([mix64(int(v)) % (1 << 31) for v in j], dtype=np.float64)
    if key == "golden":
        # GOLDEN_STEP (Echion P1): phi^-2 is Hurwitz-optimal, so the key grid has
        # the lowest finite-N discrepancy (chi^2 8.5 vs 12.5 linear on d=256).
        jj = np.arange(1, n + 1, dtype=np.float64)
        return np.round((1 << 20) * np.mod(jj / PHI, 1.0))
    raise ValueError(f"unknown key {key!r} (use linear|mix64|golden)")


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


def parse_zeros(spec, r: int):
    """`None`/`first` -> first r; `stride:K`; or a comma list of 1-based indices."""
    if spec is None or spec == "first":
        return None
    if isinstance(spec, (list, tuple)):
        z = [int(v) for v in spec]
    elif spec.startswith("stride:"):
        k = int(spec.split(":", 1)[1])
        z = list(range(1, r * k + 1, k))[:r]
    else:
        z = [int(v) for v in spec.split(",") if v.strip()]
    if len(z) != r:
        raise ValueError(f"zeros: expected {r} indices, got {len(z)}")
    if len(set(z)) != len(z) or min(z) < 1:
        raise ValueError("zeros: indices must be distinct and >= 1")
    return z


def projection(d: int, r: int, basis: str = "sign", key: str = "auto", zeros=None) -> np.ndarray:
    """r x d seedless projection (sign or orthogonal Hadamard)."""
    if key == "auto":
        # The golden step is Hurwitz-optimal: it has the lowest finite-N
        # discrepancy, so it breaks the integer-grid resonance without a hash.
        key = "golden"
    z = parse_zeros(zeros, r)
    if basis == "sign":
        g = gammas(max(z) if z else r)
        if z:
            g = g[np.array(z) - 1]
        j = key_grid(d, key)
        phase = np.mod(np.outer(g, j) / (2.0 * np.pi), 1.0)
        return np.where(phase < 0.5, 1.0, -1.0) / np.sqrt(r)
    if basis == "hadamard":
        n2 = _next_pow2(d)
        if r > n2:
            raise ValueError(f"hadamard rank {r} exceeds the padded dimension {n2}")
        zero = z[0] if z else 1
        g = float(gammas(zero)[zero - 1])
        j = key_grid(n2, key)
        diag = np.where(np.mod(g * j / (2.0 * np.pi), 1.0) < 0.5, 1.0, -1.0)
        h = _hadamard(n2) * diag
        # Columns past d are the zero-padded inputs; truncating is exact.
        return h[:r, :d] * np.sqrt(n2 / r)
    raise ValueError(f"unknown basis {basis!r} (use sign|hadamard)")


def basis_report(R: np.ndarray) -> dict:
    """Structural quality: constant rows, duplicates, numerical rank, correlation."""
    rows = int(R.shape[0])
    constant = int(sum(1 for i in range(rows) if np.ptp(R[i]) == 0.0))
    distinct = len({R[i].tobytes() for i in range(rows)})
    rank = int(np.linalg.matrix_rank(R))
    good = [R[i] for i in range(rows) if np.ptp(R[i]) > 0.0]
    max_corr = 0.0
    if len(good) > 1:
        C = np.corrcoef(np.array(good))
        off = C[np.triu_indices(len(good), 1)]
        off = off[np.isfinite(off)]
        if off.size:
            max_corr = float(np.max(np.abs(off)))
    return {
        "rows": rows,
        "distinct_rows": distinct,
        "constant_rows": constant,
        "rank": rank,
        "max_abs_row_corr": max_corr,
        # A constant row of an orthogonal basis is a legitimate direction (but a
        # resonance warning); duplicate rows or rank loss is a real defect.
        "defective": bool(distinct < rows or rank < rows),
        "warning": "constant row (zero/key resonance)" if constant else None,
    }


def measure(d: int, r: int, n: int, basis: str = "sign", key: str = "auto", zeros=None) -> dict:
    """Pairwise squared-distance distortion: basis vs Gaussian vs Rademacher."""
    Rg = projection(d, r, basis, key, zeros)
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
    return {
        "d": d,
        "r": r,
        "basis": basis,
        "key": key,
        "zeros": "first" if zeros is None or zeros == "first" else str(zeros),
        "vectors": n,
        "pairs": int(len(ia)),
        "rows": rows,
        "basis_check": basis_report(Rg),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--d", type=int, default=1536)
    ap.add_argument("--r", type=int, default=64)
    ap.add_argument("--basis", choices=["sign", "hadamard"], default="sign")
    ap.add_argument("--key", choices=["auto", "linear", "mix64", "golden"], default="auto")
    ap.add_argument("--zeros", default=None, help="first | stride:K | comma list (1-based)")
    ap.add_argument("--out", default=None, help="write the matrix as .npy")
    ap.add_argument("--measure", action="store_true", help="print the distance-distortion table")
    ap.add_argument("--vectors", type=int, default=200, help="vectors for --measure")
    ap.add_argument("--check", action="store_true", help="fail if the basis is defective")
    a = ap.parse_args()
    try:
        if a.measure:
            print(json.dumps(measure(a.d, a.r, a.vectors, a.basis, a.key, a.zeros)))
            return 0
        R = projection(a.d, a.r, a.basis, a.key, a.zeros)
    except ValueError as e:
        raise SystemExit(f"seedless_projection: {e}")
    report = basis_report(R)
    if a.check:
        print(json.dumps(report))
        if report["defective"]:
            raise SystemExit("seedless_projection: defective basis (duplicate rows or rank loss)")
    if a.out:
        np.save(a.out, R)
        print(f"wrote {a.out} {R.shape}")
    else:
        print(json.dumps({"d": a.d, "r": a.r, "basis": a.basis, "key": a.key,
                          "first_row": R[0, :8].tolist(), "check": report}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
