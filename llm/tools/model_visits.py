#!/usr/bin/env python3
"""Visited-subspace factor of a task vector: C = U_out^T dW U_in.

    from model_visits import factor
    rec = factor(BASE, INST, "L14_WGU.f16", acts,
                 "L14_N2", "L14_GU", ks=[8, 16, 32, 64], train_frac=0.7)

The object is the base->instruct task vector at one stream,

    dW = W_instruct - W_base            shape (d_in, d_out)

with the row convention the model uses, y = x W (x has d_in entries). The
hypothesis (from the prior SHAPE_UNTANGLE study) is that dW is better factored
on the *visited* subspaces than by a global SVD of the same rank:

    U_in  = top-r directions of the input activations   (in R^d_in)
    U_out = top-r directions of the output activations  (in R^d_out)
    C     = U_in^T dW U_out                             (r_in x r_out)
    dW_vis = U_in C U_out^T

(This is the transpose of the usual `U_out^T W U_in` column form; same object.)

Caveat for a task vector: the faithful `U_out` spans the *induced output change*
`ΔY = X dW`, not the base outputs `Y = X W_base`. Passing a base output stream
understates the visited block; the input-side energy (which is independent of
`U_out`) is the clean diagnostic. See llm/docs/VISITS.md.

The comparison is made on **held-out** input activations, so it measures
generalisation, not memorisation of the fitting prompts. For a matched rank r:

    dW_global = top-r singular triplets of dW
    out(x)    = x dW;  err = ||out - approx||_F / ||out||_F  over held-out x

Both approximations are rank <= r. We also report the fraction of dW's Frobenius
energy captured by the visited block, and the f16 gap of each reconstruction.

Activations are the format written by model_hidden.collect: an .npz with one
array per stream, shape (n_prompts, dim). The tool is read-only on the work
dirs; it needs `manifest.json` + `decode_io/` for the weight streams.

CLI:

    python llm/tools/model_visits.py --acts acts.npz --a BASE --b INST \
        --weight L14_WGU.f16 --in L14_N2 --out L14_GU \
        [--ks 8,16,32,64] [--train-frac 0.7] [--json]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
from model_threads import _load, _shape  # noqa: E402


def _dW(base_work, inst_work, name):
    shape = _shape(base_work, name)
    A = _load(base_work, name, shape).astype(np.float64)
    B = _load(inst_work, name, shape).astype(np.float64)
    return A.astype(np.float16), B.astype(np.float16), B.astype(np.float64) - A.astype(np.float64)


def _top_basis(X, r):
    """Orthonormal basis of the row space of X (n, d), top-r by singular value."""
    X = np.asarray(X, dtype=np.float64)
    r = int(min(r, X.shape[0], X.shape[1]))
    if r <= 0:
        return np.zeros((X.shape[1], 0), dtype=np.float64)
    _, _, Vt = np.linalg.svd(X, full_matrices=False)
    return Vt[:r].T  # (d, r)


def _err(T, That):
    den = np.linalg.norm(T)
    return 0.0 if den == 0 else float(np.linalg.norm(T - That) / den)


def _f16_rel(base_f16, inst_f16, dW_hat):
    """Relative f16 gap of base+dW_hat against the instruct bytes."""
    rec = (base_f16.astype(np.float64) + dW_hat).astype(np.float16)
    num = np.linalg.norm(rec.astype(np.float64) - inst_f16.astype(np.float64))
    den = np.linalg.norm(inst_f16.astype(np.float64) - base_f16.astype(np.float64))
    return 0.0 if den == 0 else float(num / den)


def factor(base_work, inst_work, weight, acts, in_stream, out_stream,
           ks=(8, 16, 32, 64), train_frac=0.7, seed=0):
    base_f16, inst_f16, D = _dW(base_work, inst_work, weight)
    d_in, d_out = D.shape

    Xr = np.asarray(acts[in_stream], dtype=np.float64)    # (M, d_in) or (P, N, d_in)
    Yr = np.asarray(acts[out_stream], dtype=np.float64)   # (M, d_out) or (P, N, d_out)
    if Xr.ndim == 3:
        if "lengths" not in acts:
            raise SystemExit("3D activations need a `lengths` array")
        Lp = np.asarray(acts["lengths"], dtype=np.int64)
        P = Xr.shape[0]
        pidx = np.random.default_rng(seed).permutation(P)
        n_tr_p = max(2, int(round(train_frac * P)))
        tr_p, te_p = pidx[:n_tr_p], pidx[n_tr_p:]

        def flat(A, ps):
            return np.concatenate([A[p, :max(1, Lp[p])] for p in ps], axis=0)

        Xtr, Ytr, Xte = flat(Xr, tr_p), flat(Yr, tr_p), flat(Xr, te_p)
        n_prompts, n_tr = P, len(tr_p)
        n_rows_tr, n_rows_te = Xtr.shape[0], Xte.shape[0]
    else:
        M = Xr.shape[0]
        idx = np.random.default_rng(seed).permutation(M)
        n_tr = max(2, int(round(train_frac * M)))
        tr, te = idx[:n_tr], idx[n_tr:]
        Xtr, Ytr, Xte = Xr[tr], Yr[tr], Xr[te]
        n_prompts, n_rows_tr, n_rows_te = M, len(tr), len(te)

    if Xr.shape[-1] != d_in:
        raise SystemExit(f"{in_stream} dim {Xr.shape[-1]} != d_in {d_in}")
    if Yr.shape[-1] != d_out:
        raise SystemExit(f"{out_stream} dim {Yr.shape[-1]} != d_out {d_out}")
    if Xr.shape[0] != Yr.shape[0]:
        raise SystemExit(f"prompt count mismatch {Xr.shape[0]} vs {Yr.shape[0]}")

    # Reference action of dW on held-out inputs (row convention: out = x @ dW).
    T = Xte @ D                                     # (M_te, d_out)
    den = np.linalg.norm(T)

    # Global SVD of dW (once).
    U, s, Vt = np.linalg.svd(D, full_matrices=False)
    energy_tot = float(np.sum(s * s))
    cum = np.cumsum(s * s) / energy_tot if energy_tot else np.zeros_like(s)

    # Visited bases, computed once at the largest requested rank; the columns
    # are already ordered by activation singular value, so a smaller r is a
    # slice. This avoids re-SVDing the activations for every k.
    r_max = int(min(max(ks), n_rows_tr, d_in, d_out))
    Uin_full = _top_basis(Xtr, r_max)   # (d_in, r_max)
    Uout_full = _top_basis(Ytr, r_max)  # (d_out, r_max)

    rows = []
    for k in ks:
        r = int(min(k, n_rows_tr, d_in, d_out))
        if r <= 0:
            continue
        # Global rank-r.
        Dg = (U[:, :r] * s[:r]) @ Vt[:r, :]
        Eg = _err(T, Xte @ Dg)
        # Visited factor.
        Uin, Uout = Uin_full[:, :r], Uout_full[:, :r]
        C = Uin.T @ D @ Uout          # (r, r)  -- C = U_in^T dW U_out
        Dv = Uin @ C @ Uout.T
        Ev = _err(T, Xte @ Dv)
        # In-sample (fitting rows). The visited factor is near-exact here by
        # construction; global SVD is not. Reporting both makes the tradeoff
        # explicit: visited buys in-sample exactness, not held-out accuracy.
        Ttr = Xtr @ D
        Eg_tr = _err(Ttr, Xtr @ Dg)
        Ev_tr = _err(Ttr, Xtr @ Dv)
        # Energy of dW inside the visited block.
        vis_energy = float(np.linalg.norm(C) ** 2 / energy_tot) if energy_tot else 0.0
        rows.append({
            "r": r,
            "global_test_err": Eg,
            "visited_test_err": Ev,
            "global_train_err": Eg_tr,
            "visited_train_err": Ev_tr,
            "visited_over_global": (Ev / Eg) if Eg else None,
            "global_energy": float(cum[r - 1]) if r - 1 < len(cum) else 1.0,
            "visited_energy_block": vis_energy,
            "global_f16_rel": _f16_rel(base_f16, inst_f16, Dg),
            "visited_f16_rel": _f16_rel(base_f16, inst_f16, Dv),
        })

    return {
        "weight": weight, "in": in_stream, "out": out_stream,
        "shape": [d_in, d_out], "prompts": n_prompts,
        "train_prompts": int(n_tr), "train_rows": int(n_rows_tr),
        "test_rows": int(n_rows_te),
        "delta_fro": float(np.linalg.norm(D)),
        "rank": int(len(s)),
        "sigma_max": float(s[0]) if len(s) else 0.0,
        "sigma_min": float(s[-1]) if len(s) else 0.0,
        "table": rows,
    }


def _summary(rec):
    print(f"{rec['weight']}  dW shape={rec['shape']}  "
          f"prompts={rec['prompts']} (train {rec['train_prompts']}, "
          f"rows {rec['train_rows']}/{rec['test_rows']})")
    print(f"  |dW|_F={rec['delta_fro']:.4g}  rank={rec['rank']}  "
          f"sigma {rec['sigma_max']:.3g}..{rec['sigma_min']:.3g}")
    print(f"  {'r':>4} {'g_test':>8} {'v_test':>8} {'v/g':>5} "
          f"{'g_train':>8} {'v_train':>8} {'glob_E':>7} {'vis_blk':>8} "
          f"{'g_f16':>7} {'v_f16':>7}")
    for x in rec["table"]:
        print(f"  {x['r']:4d} {x['global_test_err']:8.4f} "
              f"{x['visited_test_err']:8.4f} "
              f"{x['visited_over_global']:5.2f} "
              f"{x['global_train_err']:8.4f} {x['visited_train_err']:8.4f} "
              f"{x['global_energy']:7.3f} {x['visited_energy_block']:8.3f} "
              f"{x['global_f16_rel']:7.4f} {x['visited_f16_rel']:7.4f}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--acts", required=True, help="npz of stream activations")
    ap.add_argument("--a", required=True, help="base work dir")
    ap.add_argument("--b", required=True, help="instruct work dir")
    ap.add_argument("--weight", required=True, help="e.g. L14_WGU.f16")
    ap.add_argument("--in", dest="inp", required=True, help="input stream")
    ap.add_argument("--out", dest="outp", required=True, help="output stream")
    ap.add_argument("--ks", default="8,16,32,64")
    ap.add_argument("--train-frac", type=float, default=0.7)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    acts = np.load(a.acts)
    ks = [int(x) for x in a.ks.split(",") if x.strip()]
    rec = factor(a.a, a.b, a.weight, acts, a.inp, a.outp,
                 ks=ks, train_frac=a.train_frac, seed=a.seed)
    if a.json:
        print(json.dumps(rec, indent=1))
    else:
        _summary(rec)
    return 0


if __name__ == "__main__":
    sys.exit(main())
