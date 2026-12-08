#!/usr/bin/env python3
"""Compare a fixed projection readout with a fitted one (the frame step).

    python llm/tools/readout_fit.py --x acts.npy --w weight.npy --r 176 \
        --basis hadamard --folds 4

Given activations X (n x d), a weight W (d x p) and a projection R (d x r):

  fixed   W_fixed = R^T W          (the heuristic readout)
  fitted  W_fit   = argmin ||X R W - X W||   (ridge least squares)

The fitted readout is the declared frame: it is trained on a split and evaluated
on held-out activations. JL preserves distances, not an arbitrary fixed map, so
the generic readout is expected to be much worse; the fit shows how much of the
residual is frame choice rather than rank.

Output is a JSON row: fixed error, k-fold fitted error, leave-one-out test on
the first vector, and the distance metrics of the basis.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import seedless_projection as sp


def fit(P, Y, ridge):
    A = P.T @ P
    lam = ridge * max(float(np.trace(A)) / A.shape[0], 1e-12)
    return np.linalg.solve(A + lam * np.eye(A.shape[0]), P.T @ Y)


def rel_err(P, Wr, Y, idx):
    y = P[idx] @ Wr
    return float(np.linalg.norm(y - Y[idx]) / max(np.linalg.norm(Y[idx]), 1e-30))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--x", required=True)
    ap.add_argument("--w", required=True)
    ap.add_argument("--r", type=int, required=True)
    ap.add_argument("--basis", choices=["sign", "hadamard"], default="hadamard")
    ap.add_argument("--key", choices=["auto", "linear", "mix64", "golden"], default="auto")
    ap.add_argument("--zeros", default=None)
    ap.add_argument("--zeros-file", default=None, help="zero_select.py JSON")
    ap.add_argument("--ridge", type=float, default=1e-3)
    ap.add_argument("--folds", type=int, default=4)
    a = ap.parse_args()

    if a.zeros_file:
        a.zeros = ",".join(str(int(v)) for v in json.load(open(a.zeros_file))["zeros"])
    X = np.load(a.x).astype(np.float64)
    W = np.load(a.w).astype(np.float64)
    R = sp.projection(X.shape[1], a.r, a.basis, a.key, a.zeros).T  # d x r
    P = X @ R
    Y = X @ W

    fixed = relative = float(
        np.linalg.norm(P @ (R.T @ W) - Y) / max(np.linalg.norm(Y), 1e-30)
    )
    loo = rel_err(P, fit(P[1:], Y[1:], a.ridge), Y, np.array([0]))
    folds = []
    for k in range(a.folds):
        test = np.arange(k, len(X), a.folds)
        train = np.setdiff1d(np.arange(len(X)), test)
        folds.append(rel_err(P, fit(P[train], Y[train], a.ridge), Y, test))

    # distance metrics of the basis on X
    D0 = np.sum((X[:, None, :] - X[None, :, :]) ** 2, axis=-1)
    D1 = np.sum((P[:, None, :] - P[None, :, :]) ** 2, axis=-1)
    iu = np.triu_indices(len(X), 1)
    dev = np.abs(D1[iu] / D0[iu] - 1.0)
    np.fill_diagonal(D0, np.inf)
    np.fill_diagonal(D1, np.inf)
    nn = float(np.mean(np.argmin(D0, axis=1) == np.argmin(D1, axis=1)))

    print(json.dumps({
        "r": a.r,
        "basis": a.basis,
        "key": a.key,
        "fixed_rel": fixed,
        "fit_loo_rel": loo,
        "fit_cv_rel": float(np.mean(folds)),
        "fit_cv_folds": folds,
        "mean_distortion": float(dev.mean()),
        "p99_distortion": float(np.percentile(dev, 99)),
        "nn_preserved": nn,
        "basis_check": sp.basis_report(R.T),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
