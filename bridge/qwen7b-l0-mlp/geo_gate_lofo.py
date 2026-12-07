#!/usr/bin/env python3
"""Leave-one-family-out check for the geometric acceptance gate.

Trains on 7 of the 8 task families (seed 42) and scores the held-out family
(seed 99). This asks whether the gate transfers to an unseen task type, rather
than learning per-family difficulty.
"""
import os
import tempfile

import numpy as np

import geo_gate_train as G

HERE = os.path.dirname(os.path.abspath(__file__))
FIT = os.path.join(HERE, "..", "..", "target", "release", "jotnar-fit")
D, LR, STEPS = 64, 0.02, 100


def argmax_success(scores, labels, tasks):
    by = {}
    for s, y, t in zip(scores, labels, tasks):
        if y == 1:
            by.setdefault(t, True)
    picked = {}
    for s, y, t in zip(scores, labels, tasks):
        if t not in picked or s > picked[t][0]:
            picked[t] = (s, y)
    got = sum(1 for t in by if picked[t][1] == 1)
    return got, len(by)


def main():
    ztr, rtr = G.load("/tmp/opencode/jobs/geo_gate/train42.npz",
                      "/tmp/opencode/jobs/geo_gate/train42.json")
    zev, rev = G.load("/tmp/opencode/jobs/geo_gate/eval99.npz",
                      "/tmp/opencode/jobs/geo_gate/eval99.json")
    Xtr = ztr["feats"].astype(np.float32)
    ytr = ztr["task"].astype(np.int64)
    Xev = zev["feats"].astype(np.float32)
    yev = zev["task"].astype(np.int64)
    fam_tr = [r["family"] for r in rtr]
    fam_ev = [r["family"] for r in rev]

    print(f"{'held-out':12} {'n':>3} {'pos':>3} {'AUC':>6} {'pick':>7}")
    aucs = []
    for f in sorted(set(fam_tr)):
        tr = [i for i, x in enumerate(fam_tr) if x != f]
        te = [i for i, x in enumerate(fam_ev) if x == f]
        if not te:
            continue
        mu, comps, sd = G.pca_fit(Xtr[tr], D)
        Ftr = G.pca_apply(Xtr[tr], mu, comps, sd)
        Fte = G.pca_apply(Xev[te], mu, comps, sd)
        with tempfile.TemporaryDirectory() as td:
            W, _ = G.fit_head(FIT, D, Ftr, ytr[tr], Ftr, ytr[tr], STEPS, LR, td)
        sc = G.softmax(Fte @ W)[:, 0]
        y = yev[te]
        a = G.auc(sc, y) if len(set(y.tolist())) > 1 else float("nan")
        got, tot = argmax_success(sc, y, [rev[i]["task"] for i in te])
        if not np.isnan(a):
            aucs.append(a)
        print(f"{f:12} {len(te):3d} {int(y.sum()):3d} {a:6.3f} {got:3d}/{tot:<3d}")
    if aucs:
        print(f"\nmacro within-family AUC on unseen families: "
              f"{np.mean(aucs):.3f} over {len(aucs)} families")


if __name__ == "__main__":
    main()
