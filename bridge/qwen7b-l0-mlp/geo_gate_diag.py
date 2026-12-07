#!/usr/bin/env python3
"""Diagnose the OOD failure: probe capacity vs representation vs data.

Uses the saved hard-suite feature file (no Qwen re-run). Four heads, all Jotnar
listings trained by `jotnar-fit`:

  hidden-linear    PCA-64 last-token hidden state, one GEMM
  hidden-mlp       PCA-64 hidden state, MATMUL_BIAS -> SILU -> MATMUL_BIAS
  text-linear      hashed word/char n-grams of the plan code, one GEMM
  text-mlp         the same text features, two layers

If text-linear generalizes out-of-family and hidden-linear does not, the
representation/probe is the bottleneck. If nothing generalizes, the semantic
contrast is family-specific in this data.
"""
import json
import os
import re
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import geo_gate_train as G  # noqa
from freeform_hard import make_hard_tasks  # noqa

FIT = os.path.join(HERE, "..", "..", "target", "release", "jotnar-fit")
D = 64
H = 32
LR, STEPS = 0.02, 300
TDIM = 256

MLP = """\
IN F AS F:HW
IN T AS F:HW
IN W1 AS F:HW
IN B1 AS F:W
IN W2 AS F:HW
IN B2 AS F:W
Z = MATMUL_BIAS(F, W1, B1)
H = SILU(Z)
Y = MATMUL_BIAS(H, W2, B2)
S = SOFTMAX(Y)
D = SUB(S, T)
L = MUL(D, D)
"""


def _hash(s, dim):
    x = 2166136261
    for c in s.encode("utf-8", "replace"):
        x = ((x ^ c) * 16777619) & 0xFFFFFFFF
    return x % dim


def text_feats(code, dim=TDIM):
    words = re.findall(r"[A-Za-z_][A-Za-z0-9_]*|\d+|[^\sA-Za-z0-9_]", code)
    f = np.zeros(dim, np.float64)
    for w in words:
        f[_hash("w:" + w, dim)] += 1.0
    for a, b in zip(words, words[1:]):
        f[_hash("b:" + a + "\x00" + b, dim)] += 1.0
    for i in range(len(code) - 2):
        f[_hash("c:" + code[i:i + 3], dim)] += 1.0
    f = np.sqrt(f)
    n = np.linalg.norm(f)
    return f / n if n else f


def write_streams(path, arrays):
    payload = {"streams": {
        k: {"kind": "F64", "shape": list(v.shape),
            "data": v.reshape(-1).tolist()}
        for k, v in arrays.items()}}
    json.dump(payload, open(path, "w"))


def onehot(y):
    y = np.asarray(y, np.int64)
    return np.stack([y, 1 - y], axis=1).astype(np.float64)


def fit_linear(Ftr, ytr, Fte):
    with tempfile.TemporaryDirectory() as td:
        W, _ = G.fit_head(FIT, Ftr.shape[1], Ftr, ytr, Ftr, ytr,
                          STEPS, LR, td)
    return G.softmax(Fte @ W)[:, 0]


def fit_mlp(Ftr, ytr, Fte, hidden=H):
    d = Ftr.shape[1]
    rng = np.random.default_rng(0)
    W1 = rng.normal(0, 1.0 / np.sqrt(d), (d, hidden))
    B1 = np.zeros(hidden)
    W2 = rng.normal(0, 1.0 / np.sqrt(hidden), (hidden, 2))
    B2 = np.zeros(2)
    with tempfile.TemporaryDirectory() as td:
        listing = os.path.join(td, "mlp.asm")
        open(listing, "w").write(MLP)
        tr = os.path.join(td, "train.json")
        va = os.path.join(td, "val.json")
        write_streams(tr, {"F": Ftr, "T": onehot(ytr), "W1": W1, "B1": B1,
                           "W2": W2, "B2": B2})
        write_streams(va, {"F": Ftr, "T": onehot(ytr), "W1": W1, "B1": B1,
                           "W2": W2, "B2": B2})
        r = subprocess.run(
            [FIT, "--listing", listing, "--train", tr, "--val", va,
             "--params", "W1,B1,W2,B2", "--steps", str(STEPS),
             "--lr", str(LR), "--out", td], capture_output=True, text=True)
        if r.returncode != 0:
            raise SystemExit(r.stderr + r.stdout)
        W1 = np.fromfile(os.path.join(td, "W1.f32"), np.float32).reshape(d, hidden)
        B1 = np.fromfile(os.path.join(td, "B1.f32"), np.float32).reshape(hidden)
        W2 = np.fromfile(os.path.join(td, "W2.f32"), np.float32).reshape(hidden, 2)
        B2 = np.fromfile(os.path.join(td, "B2.f32"), np.float32).reshape(2)
    z = Fte.astype(np.float64) @ W1.astype(np.float64) + B1
    h = z * (0.5 * (1.0 + np.tanh(0.5 * z)))
    y = h @ W2.astype(np.float64) + B2
    return G.softmax(y)[:, 0]


def prepare(kind, tr, te, Xh, Xt):
    if kind.startswith("hidden"):
        mu, comps, sd = G.pca_fit(Xh[tr], D)
        return G.pca_apply(Xh[tr], mu, comps, sd), G.pca_apply(Xh[te], mu, comps, sd)
    mu = Xt[tr].mean(axis=0, keepdims=True)
    sd = Xt[tr].std(axis=0, keepdims=True)
    sd[sd == 0] = 1.0
    return (Xt[tr] - mu) / sd, (Xt[te] - mu) / sd


def run(kind, tr, te, Xh, Xt, y):
    Ftr, Fte = prepare(kind, tr, te, Xh, Xt)
    if kind.endswith("mlp"):
        return fit_mlp(Ftr, y[tr], Fte)
    return fit_linear(Ftr, y[tr], Fte)


def select(scores, labels, tasks):
    by = {}
    for s, l, t in zip(scores, labels, tasks):
        by.setdefault(t, []).append((float(s), int(l)))
    strict, ranks = 0, []
    for v in by.values():
        best = max(s for s, _ in v)
        top = [l for s, l in v if s == best]
        if len(top) == 1 and top[0] == 1:
            strict += 1
        ci = [i for i, (_, l) in enumerate(v) if l == 1][0]
        cs = v[ci][0]
        greater = sum(1 for s, _ in v if s > cs)
        ties = sum(1 for s, _ in v if s == cs) - 1
        ranks.append((1 + greater + 0.5 * ties) / len(v))
    return strict, len(by), float(np.mean(ranks))


def main():
    z = np.load("/tmp/opencode/jobs/geo_gate/hard_feats.npz", allow_pickle=True)
    Xh = z["feats"].astype(np.float32)
    y = z["y"].astype(np.int64)
    tnames = z["tnames"]
    fams = z["fams"]

    tasks = make_hard_tasks(seed=7, variants=8)
    codes = []
    for t in tasks:
        codes += [t["reference"]] + t["wrong"]
    assert len(codes) == len(y), (len(codes), len(y))
    Xt = np.stack([text_feats(c) for c in codes])

    uniq = sorted(set(tnames.tolist()))
    fold_of = {t: i % 5 for i, t in enumerate(uniq)}
    kinds = ["hidden-linear", "hidden-mlp", "text-linear", "text-mlp"]

    print(f"{'head':14s} {'CV AUC':>7s} {'strict':>8s} {'rank':>6s} "
          f"{'LOFO':>6s} {'strict':>8s} {'rank':>6s}")
    out = {}
    for kind in kinds:
        sc = np.zeros(len(y))
        for f in range(5):
            te = np.array([i for i, t in enumerate(tnames) if fold_of[t] == f])
            tr = np.array([i for i, t in enumerate(tnames) if fold_of[t] != f])
            sc[te] = run(kind, tr, te, Xh, Xt, y)
        st, n, rk = select(sc, y, tnames)
        lofo = np.zeros(len(y))
        for f in sorted(set(fams.tolist())):
            te = np.array([i for i, x in enumerate(fams) if x == f])
            tr = np.array([i for i, x in enumerate(fams) if x != f])
            lofo[te] = run(kind, tr, te, Xh, Xt, y)
        lst, _, lrk = select(lofo, y, tnames)
        print(f"{kind:14s} {G.auc(sc, y):7.3f} {st:4d}/{n:<4d} {rk:6.3f} "
              f"{G.auc(lofo, y):6.3f} {lst:4d}/{n:<4d} {lrk:6.3f}")
        per_fam = {}
        for f in sorted(set(fams.tolist())):
            m = np.array([i for i, x in enumerate(fams) if x == f])
            fs, fn, fr = select(lofo[m], y[m], tnames[m])
            per_fam[f] = dict(strict=fs, n=fn, rank=fr)
        out[kind] = dict(cv=G.auc(sc, y), cv_strict=st, cv_rank=rk,
                         lofo=G.auc(lofo, y), lofo_strict=lst,
                         lofo_rank=lrk, per_family=per_fam)
        np.savez(f"/tmp/opencode/jobs/geo_gate/diag_{kind}.npz",
                 cv=sc, lofo=lofo)
    json.dump(out, open("/tmp/opencode/jobs/geo_gate/diag.json", "w"), indent=1)


if __name__ == "__main__":
    main()
