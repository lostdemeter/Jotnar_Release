#!/usr/bin/env python3
"""Train the geometric acceptance gate and score it on held-out tasks.

Input: the npz/json files from `geo_gate_data.py`.
Head: a Jotnar listing, `softmax(F @ W)` with MSE-to-onehot targets, trained by
`jotnar-fit` (interpreter VJP + host Adam). Features are the last-token hidden
state of `prompt + plan`, reduced by PCA fitted on training tasks only.

The gate predicts task success (the checker label). At inference it would accept
or resample a plan before running the checker.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
LISTING = """\
IN F AS F:HW
IN T AS F:HW
IN W AS F:HW
Z = MATMUL(F, W)
S = SOFTMAX(Z)
D = SUB(S, T)
L = MUL(D, D)
"""


def load(npz, js):
    z = np.load(npz)
    rows = json.load(open(js))
    return z, rows


def onehot(y):
    y = np.asarray(y, dtype=np.int64)
    return np.stack([y, 1 - y], axis=1).astype(np.float64)


def auc(scores, labels):
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    pos = labels == 1
    neg = ~pos
    npos, nneg = int(pos.sum()), int(neg.sum())
    if npos == 0 or nneg == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=np.float64)
    sorted_scores = scores[order]
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and sorted_scores[j] == sorted_scores[i]:
            j += 1
        ranks[order[i:j]] = (i + 1 + j) / 2.0
        i = j
    return float((ranks[pos].sum() - npos * (npos + 1) / 2.0) / (npos * nneg))


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def pca_fit(X, d):
    mu = X.mean(axis=0, keepdims=True)
    Xc = X - mu
    _, _, vt = np.linalg.svd(Xc, full_matrices=False)
    comps = vt[:d]
    Z = Xc @ comps.T
    sd = Z.std(axis=0, keepdims=True)
    sd[sd == 0] = 1.0
    return mu, comps, sd


def pca_apply(X, mu, comps, sd):
    return (X - mu) @ comps.T / sd


def write_payload(path, F, y, W):
    def arr(a):
        return a.reshape(-1).tolist()

    payload = {"streams": {
        "F": {"kind": "F64", "shape": list(F.shape), "data": arr(F)},
        "T": {"kind": "F64", "shape": list(y.shape), "data": arr(y)},
        "W": {"kind": "F64", "shape": list(W.shape), "data": arr(W)},
    }}
    json.dump(payload, open(path, "w"))


def fit_head(fit, d, Ftr, ytr, Fva, yva, steps, lr, outdir):
    os.makedirs(outdir, exist_ok=True)
    listing = os.path.join(outdir, "head.asm")
    open(listing, "w").write(LISTING)
    trp = os.path.join(outdir, "train.json")
    vap = os.path.join(outdir, "val.json")
    W0 = np.random.default_rng(0).normal(0, 0.01, (d, 2))
    write_payload(trp, Ftr, onehot(ytr), W0)
    write_payload(vap, Fva, onehot(yva), W0)
    r = subprocess.run(
        [fit, "--listing", listing, "--train", trp, "--val", vap,
         "--params", "W", "--steps", str(steps), "--lr", str(lr),
         "--out", outdir],
        capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(f"jotnar-fit failed:\n{r.stderr}\n{r.stdout}")
    val = float(r.stdout.strip().splitlines()[-2].split()[-1])
    W = np.fromfile(os.path.join(outdir, "W.f32"),
                    dtype=np.float32).reshape(d, 2).astype(np.float64)
    return W, val


def policy(rows, scores):
    """Per-task: first sample, gate argmax, oracle best, first-accept."""
    by_task = {}
    for r, s in zip(rows, scores):
        by_task.setdefault(r["task"], []).append((r["sample"], r["task_ok"], s))
    out = {"first": 0, "gate": 0, "oracle": 0, "n": len(by_task)}
    for t, items in by_task.items():
        items.sort()
        out["first"] += int(items[0][1])
        out["gate"] += int(max(items, key=lambda x: x[2])[1])
        out["oracle"] += int(any(x[1] for x in items))
    return out


def first_accept(rows, scores, thr):
    by_task = {}
    for r, s in zip(rows, scores):
        by_task.setdefault(r["task"], []).append((r["sample"], r["task_ok"], s))
    ok = 0
    for t, items in by_task.items():
        items.sort()
        pick = next((x for x in items if x[2] >= thr), None)
        if pick is None:
            pick = max(items, key=lambda x: x[2])
        ok += int(pick[1])
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="/tmp/opencode/jobs/geo_gate/train42.npz")
    ap.add_argument("--eval", default="/tmp/opencode/jobs/geo_gate/eval99.npz")
    ap.add_argument("--fit", default=os.path.join(
        HERE, "..", "..", "target", "release", "jotnar-fit"))
    ap.add_argument("--out", default="/tmp/opencode/jobs/geo_gate/report.json")
    a = ap.parse_args()

    ztr, rtr = load(a.train, a.train.replace(".npz", ".json"))
    zev, rev = load(a.eval, a.eval.replace(".npz", ".json"))
    Xtr = ztr["feats"].astype(np.float32)
    ytr = ztr["task"].astype(np.int64)
    Xev = zev["feats"].astype(np.float32)
    yev = zev["task"].astype(np.int64)

    tasks = sorted(set(r["task"] for r in rtr))
    val_tasks = set(tasks[::4])
    tr_idx = np.array([i for i, r in enumerate(rtr) if r["task"] not in val_tasks])
    va_idx = np.array([i for i, r in enumerate(rtr) if r["task"] in val_tasks])
    print(f"train {len(tr_idx)} plans / {len(tasks)-len(val_tasks)} tasks, "
          f"val {len(va_idx)} plans / {len(val_tasks)} tasks, "
          f"eval {len(yev)} plans / {len(set(r['task'] for r in rev))} tasks")

    # Hyperparameter selection on held-out *tasks* within the train seed.
    best = None
    for d in (16, 32, 64):
        mu, comps, sd = pca_fit(Xtr[tr_idx], d)
        Ftr = pca_apply(Xtr[tr_idx], mu, comps, sd)
        Fva = pca_apply(Xtr[va_idx], mu, comps, sd)
        for lr in (0.02, 0.05):
            for steps in (100, 200, 400):
                with tempfile.TemporaryDirectory() as td:
                    W, val = fit_head(a.fit, d, Ftr, ytr[tr_idx], Fva,
                                      ytr[va_idx], steps, lr, td)
                sc = softmax(Fva @ W)[:, 0]
                print(f"  d={d:2d} lr={lr:.2f} steps={steps:3d}  "
                      f"val_mse={val:.4f}  val_auc={auc(sc, ytr[va_idx]):.3f}")
                if best is None or val < best[0]:
                    best = (val, d, lr, steps, W)
    _, d, lr, steps, _ = best
    print(f"\nchosen: d={d} lr={lr} steps={steps}")

    # Refit on all train-seed plans, evaluate on the unseen seed.
    mu, comps, sd = pca_fit(Xtr, d)
    Ftr = pca_apply(Xtr, mu, comps, sd)
    Fev = pca_apply(Xev, mu, comps, sd)
    with tempfile.TemporaryDirectory() as td:
        W, val = fit_head(a.fit, d, Ftr, ytr, Ftr, ytr, steps, lr, td)
    sc = softmax(Fev @ W)[:, 0]
    conf = zev["mean_logprob"].astype(np.float64)

    print("\nheld-out seed 99")
    print(f"  task success rate: {yev.mean():.3f}")
    print(f"  gate AUC (task):   {auc(sc, yev):.3f}")
    print(f"  conf AUC (task):   {auc(conf, yev):.3f}   [mean logprob baseline]")
    print(f"  gate AUC (runs):   {auc(sc, zev['runs']):.3f}")
    print(f"  gate acc @0.5:     {((sc > 0.5) == yev).mean():.3f}")

    pol = policy(rev, sc)
    print("\npolicy (per task, 4 sampled plans)")
    print(f"  first sample: {pol['first']}/{pol['n']}")
    print(f"  gate argmax:  {pol['gate']}/{pol['n']}")
    print(f"  oracle best:  {pol['oracle']}/{pol['n']}")
    for thr in (0.2, 0.3, 0.4, 0.5):
        print(f"  first-accept>={thr:.2f}: {first_accept(rev, sc, thr)}/{pol['n']}")

    report = dict(chosen=dict(d=d, lr=lr, steps=steps),
                  auc_task=auc(sc, yev), auc_conf=auc(conf, yev),
                  auc_runs=auc(sc, zev["runs"]), policy=pol,
                  success_rate=float(yev.mean()),
                  scores=sc.tolist(),
                  tasks=[r["task"] for r in rev],
                  families=[r["family"] for r in rev],
                  labels=yev.tolist(),
                  runs=zev["runs"].astype(int).tolist())
    json.dump(report, open(a.out, "w"), indent=1)
    print("\nwrote", a.out)


if __name__ == "__main__":
    main()
