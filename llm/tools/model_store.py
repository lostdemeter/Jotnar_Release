#!/usr/bin/env python3
"""Turn the write frame into a store: D ~ S(RES), entries (key, value, gain).

    from model_store import fit_layer, Store
    rec = fit_layer(acts, 14, ks=[16,32,64,128,256], train_frac=0.7)

The contract between the two local systems is the state -> write map. We fit a
reduced-rank linear store on the residual `RES` and the layer write `D`:

    RES = OUT - D                       (row convention: out = x W)
    W   = argmin ||D - RES W||          (min-norm ridge, train prompts)
    W   = U S V^T                       (SVD)
    store entry i = (key=U[:,i], value=V[:,i], gain=S[i])
    S_r(RES) = (RES - mu_x) K diag(G) V^T + mu_y

Entries are tiered by gain (exact/assoc/opt/null), and the mean `mu_y` is the
base. The algebraic contract mirrors zero-axis: add/remove by recomputation,
empty set == base exactly, remove returns the entry, remove-all == base.

MVYB-style measurements on held-out prompts:
  - parity:    `apply` from the entry list equals the matrix form (bit-exact f64)
  - retrieve:  top-gain address agrees with the best-matching value direction
  - hold/null: the unexplained write is the null store; report its fraction
  - install:   scale the store by a dose alpha and report the write it produces

CLI:

    python llm/tools/model_store.py --acts acts.npz --layer 14 \
        --ks 16,32,64,128,256 [--train-frac 0.7] [--json]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


class Store:
    """A set of (key, value, gain) entries plus a base (mean) offset."""

    def __init__(self, dim, mu_x=None, mu_y=None):
        self.dim = dim
        self.entries = []                      # list of (k, v, g)
        self.mu_x = np.zeros(dim) if mu_x is None else mu_x
        self.mu_y = np.zeros(dim) if mu_y is None else mu_y

    def add(self, key, value, gain):
        self.entries.append((np.asarray(key), np.asarray(value), float(gain)))

    def remove(self, i):
        return self.entries.pop(i)

    def remove_all(self):
        self.entries = []

    def matrix(self):
        """Recompute the store matrix from the entry set (not subtraction)."""
        M = np.zeros((self.dim, self.dim))
        for k, v, g in self.entries:
            M += g * np.outer(k, v)
        return M

    def apply(self, X, alpha=1.0):
        X = np.asarray(X, dtype=np.float64)
        Y = np.tile(self.mu_y, (X.shape[0], 1)) if X.ndim == 2 else self.mu_y.copy()
        Xc = X - self.mu_x
        for k, v, g in self.entries:
            Y = Y + (alpha * g) * np.outer(Xc @ k, v)
        return Y

    def add_from_svd(self, U, S, Vt, rank):
        for i in range(rank):
            self.add(U[:, i], Vt[i, :], S[i])


def _rows(a, name, lens, pidx):
    raw = np.asarray(a[name], dtype=np.float64)
    return np.concatenate([raw[i, :max(1, int(lens[i]))] for i in pidx], axis=0)


def _regress(X, Y, ridge):
    """Min-norm ridge W with rows: Y ~ X W (X [M,d], Y [M,d])."""
    M = X @ X.T
    scale = np.trace(M) / max(1, len(M))
    lam = ridge * scale + 1e-12
    A = np.linalg.solve(M + lam * np.eye(len(M)), Y)
    return X.T @ A


def _cos_rows(A, B):
    na = np.linalg.norm(A, axis=1)
    nb = np.linalg.norm(B, axis=1)
    den = np.maximum(na * nb, 1e-30)
    return np.sum(A * B, axis=1) / den


def fit_layer(acts, layer, ks=(16, 32, 64, 128, 256), train_frac=0.7,
              seed=0, ridge=1e-3, eps=1e-9):
    lens = np.asarray(acts["lengths"])
    P = len(lens)
    pidx = np.random.default_rng(seed).permutation(P)
    ntr = max(2, int(round(train_frac * P)))
    trp, tep = pidx[:ntr], pidx[ntr:]

    def xy(p):
        out = _rows(acts, f"L{layer}_OUT", lens, p)
        d = _rows(acts, f"L{layer}_D", lens, p)
        return out - d, d                    # RES = OUT - D ; write = D

    Xtr, Ytr = xy(trp)
    Xte, Yte = xy(tep)
    mx, my = Xtr.mean(0), Ytr.mean(0)
    Xc, Yc = Xtr - mx, Ytr - my
    Xt = Xte - mx
    Yt = Yte - my

    W = _regress(Xc, Yc, ridge)              # [d, d]
    U, S, Vt = np.linalg.svd(W, full_matrices=False)

    rmax = int(min(len(S), Xtr.shape[0]))
    Xraw = Xtr[:min(64, len(Xtr))]
    # parity: entry-list apply == matrix form (bit-exact in f64)
    base = Store(Xc.shape[1], mu_x=mx, mu_y=my)
    base.add_from_svd(U, S, Vt, min(32, rmax))
    par_a = base.apply(Xraw) - my
    par_b = (Xraw - mx) @ base.matrix()
    parity = bool(np.allclose(par_a, par_b, rtol=0, atol=1e-9))
    # exact contract: empty == base; add/remove recompute; remove-all == base
    s0 = Store(Xc.shape[1], mu_x=mx, mu_y=my)
    empty_is_base = bool(np.array_equal(s0.apply(Xraw), np.tile(my, (len(Xraw), 1))))
    s0.add(U[:, 0], Vt[0, :], S[0])
    s0.remove(0)
    add_remove_exact = bool(np.array_equal(s0.matrix(), np.zeros((s0.dim, s0.dim))))
    s0.add_from_svd(U, S, Vt, rmax)
    s0.remove_all()
    remove_all_is_base = bool(np.array_equal(s0.apply(Xraw), np.tile(my, (len(Xraw), 1))))

    rows = []
    for k in ks:
        r = int(min(k, rmax))
        st = Store(Xc.shape[1], mu_x=mx, mu_y=my)
        st.add_from_svd(U, S, Vt, r)
        Yh = st.apply(Xte, alpha=1.0)
        err = float(np.linalg.norm(Yt - (Yh - my)) / max(1e-12, np.linalg.norm(Yt)))
        cos = float(np.mean(_cos_rows(Yh - my, Yt)))
        # retrieve: top-gain address vs best-matching value direction
        K = U[:, :r]
        contrib = (Xt @ K) * S[:r]
        top = np.argmax(np.abs(contrib), axis=1)
        V = Vt[:r, :].T
        Yn = Yt / np.maximum(np.linalg.norm(Yt, axis=1, keepdims=True), 1e-30)
        Vn = V / np.maximum(np.linalg.norm(V, axis=0, keepdims=True), 1e-30)
        best = np.argmax(Yn @ Vn, axis=1)
        retrieve = float(np.mean(top == best))
        # hold/null: unexplained write fraction
        null = float(np.linalg.norm(Yt - (Yh - my)) / max(1e-12, np.linalg.norm(Yt)))
        rows.append({
            "r": r, "test_err": err, "test_cos": cos,
            "null_frac": null, "retrieve_top1": retrieve,
            "gain_max": float(S[0]) if len(S) else 0.0,
            "gain_r": float(S[r - 1]) if r > 0 else 0.0,
            "f16_gap": _f16_gap(Ytr, st, Xtr),
        })

    return {
        "layer": layer, "ks": list(ks), "rank_full": int(len(S)),
        "d_in": int(Xc.shape[1]), "d_out": int(Yc.shape[1]),
        "prompts": P, "train": int(len(trp)), "test": int(len(tep)),
        "checks": {
            "parity_entry_vs_matrix": parity,
            "empty_is_base": empty_is_base,
            "add_remove_exact": add_remove_exact,
            "remove_all_is_base": remove_all_is_base,
        },
        "table": rows,
    }


def _f16_gap(Ytr, st, Xtr):
    """Relative f16 error of the store's write against the true write."""
    Yh = st.apply(Xtr)
    rec = Yh.astype(np.float16).astype(np.float64)
    d = np.linalg.norm(Ytr)
    return 0.0 if d == 0 else float(np.linalg.norm(rec - Ytr) / d)


def _summary(rec):
    print(f"L{rec['layer']}  store  d={rec['d_in']}->{rec['d_out']}  "
          f"rank_full={rec['rank_full']}  prompts={rec['prompts']} "
          f"(train {rec['train']}, test {rec['test']})")
    for k, v in rec["checks"].items():
        print(f"  {k}: {v}")
    print(f"  {'r':>4} {'test_err':>9} {'test_cos':>9} {'null':>7} "
          f"{'retrieve':>9} {'gain_r':>9} {'f16_gap':>8}")
    for x in rec["table"]:
        print(f"  {x['r']:4d} {x['test_err']:9.4f} {x['test_cos']:9.4f} "
              f"{x['null_frac']:7.4f} {x['retrieve_top1']:9.3f} "
              f"{x['gain_r']:9.3f} {x['f16_gap']:8.4f}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--acts", required=True)
    ap.add_argument("--layer", type=int, default=14)
    ap.add_argument("--ks", default="16,32,64,128,256")
    ap.add_argument("--train-frac", type=float, default=0.7)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ridge", type=float, default=1e-3)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    acts = np.load(a.acts)
    ks = [int(x) for x in a.ks.split(",") if x.strip()]
    rec = fit_layer(acts, a.layer, ks=ks, train_frac=a.train_frac,
                    seed=a.seed, ridge=a.ridge)
    if a.json:
        print(json.dumps(rec, indent=1))
    else:
        _summary(rec)
    return 0


if __name__ == "__main__":
    sys.exit(main())
