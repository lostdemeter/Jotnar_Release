#!/usr/bin/env python3
"""Evaluate pooled hidden-state heads on the hard suite."""
import json
import os
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import geo_gate_train as G  # noqa
from geo_gate_diag import select  # noqa

FIT = os.path.join(HERE, "..", "..", "target", "release", "jotnar-fit")
D = 64
LR, STEPS = 0.05, 200


def make_features(keys, tr, te, bank):
    parts_tr, parts_te = [], []
    for k in keys:
        X = bank[k]
        mu, comps, sd = G.pca_fit(X[tr], D)
        parts_tr.append(G.pca_apply(X[tr], mu, comps, sd))
        parts_te.append(G.pca_apply(X[te], mu, comps, sd))
    return np.concatenate(parts_tr, 1), np.concatenate(parts_te, 1)


def run(keys, tr, te, bank, y):
    Ftr, Fte = make_features(keys, tr, te, bank)
    with tempfile.TemporaryDirectory() as td:
        W, _ = G.fit_head(FIT, Ftr.shape[1], Ftr, y[tr], Ftr, y[tr],
                          STEPS, LR, td)
    return G.softmax(Fte @ W)[:, 0]


def main():
    z = np.load("/tmp/opencode/jobs/geo_gate/pool_feats.npz", allow_pickle=True)
    y = z["y"].astype(np.int64)
    tnames = z["tnames"]
    fams = z["fams"]
    bank = {k: z[k].astype(np.float32)
            for k in ("last", "tail_mean", "tail_max", "all_mean")}

    uniq = sorted(set(tnames.tolist()))
    fold_of = {t: i % 5 for i, t in enumerate(uniq)}
    sets = [("last",), ("tail_mean",), ("tail_max",), ("all_mean",),
            ("last", "tail_mean"), ("tail_mean", "tail_max"),
            ("last", "tail_mean", "tail_max", "all_mean")]

    print(f"{'features':40s} {'CV AUC':>7s} {'strict':>8s} {'rank':>6s} "
          f"{'LOFO':>6s} {'strict':>8s} {'rank':>6s}")
    out = {}
    for keys in sets:
        sc = np.zeros(len(y))
        for f in range(5):
            te = np.array([i for i, t in enumerate(tnames) if fold_of[t] == f])
            tr = np.array([i for i, t in enumerate(tnames) if fold_of[t] != f])
            sc[te] = run(keys, tr, te, bank, y)
        st, n, rk = select(sc, y, tnames)
        lofo = np.zeros(len(y))
        for f in sorted(set(fams.tolist())):
            te = np.array([i for i, x in enumerate(fams) if x == f])
            tr = np.array([i for i, x in enumerate(fams) if x != f])
            lofo[te] = run(keys, tr, te, bank, y)
        lst, _, lrk = select(lofo, y, tnames)
        label = "+".join(keys)
        print(f"{label:40s} {G.auc(sc, y):7.3f} {st:4d}/{n:<4d} {rk:6.3f} "
              f"{G.auc(lofo, y):6.3f} {lst:4d}/{n:<4d} {lrk:6.3f}")
        out[label] = dict(cv=G.auc(sc, y), cv_strict=st, cv_rank=rk,
                          lofo=G.auc(lofo, y), lofo_strict=lst, lofo_rank=lrk)
    json.dump(out, open("/tmp/opencode/jobs/geo_gate/pool_report.json", "w"),
              indent=1)


if __name__ == "__main__":
    main()
