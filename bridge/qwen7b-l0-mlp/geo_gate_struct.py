#!/usr/bin/env python3
"""Does a family-agnostic structural view help the gate generalize?

Compares three heads, all trained by `jotnar-fit`:

  hidden  PCA-64 of the last-token Qwen hidden state (the earlier gate)
  struct  12 execution-free plan features (parse, AST, stdlib imports, ...)
  both    concatenation

Metrics: in-distribution (seed 42 -> seed 99, seen families) and
leave-one-family-out (train on 7 families, score the 8th).
"""
import ast
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import geo_gate_train as G  # noqa

HERE = os.path.dirname(os.path.abspath(__file__))
FIT = os.path.join(HERE, "..", "..", "target", "release", "jotnar-fit")
D = 64
GRID = [(0.02, 100), (0.05, 200), (0.05, 400)]
STDLIB = set(sys.stdlib_module_names) | {"__future__"}

NAMES = ["parsed", "ast_ok", "stdlib_only", "nonstdlib", "n_imports",
         "n_lines", "n_control", "has_write", "has_fstring", "paren_imb",
         "code_len", "line_len"]


def flat_lines(row):
    return [str(x) for x in (row.get("lines") or [])]


def structural(row):
    parsed = 1.0 if row.get("parse_ok") else 0.0
    lines = flat_lines(row) if parsed else []
    code = "\n".join(lines)
    ast_ok = nonstdlib = n_imports = n_control = 0
    has_write = has_fstring = 0
    if code:
        try:
            tree = ast.parse(code)
            ast_ok = 1
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    mods = [a.name for a in node.names]
                elif isinstance(node, ast.ImportFrom):
                    mods = [node.module] if node.module and not node.level else []
                else:
                    mods = []
                for m in mods:
                    n_imports += 1
                    if m.split(".")[0] not in STDLIB:
                        nonstdlib += 1
                if isinstance(node, (ast.For, ast.If, ast.With, ast.Try,
                                     ast.While)):
                    n_control += 1
                if isinstance(node, ast.JoinedStr):
                    has_fstring = 1
            has_write = int(("'w'" in code or '"w"' in code)
                            or ".write(" in code or "to_csv" in code)
        except SyntaxError:
            ast_ok = 0
    stdlib_only = int(bool(parsed) and ast_ok and nonstdlib == 0)
    imb = (abs(code.count("(") - code.count(")"))
           + abs(code.count("[") - code.count("]"))
           + abs(code.count("{") - code.count("}")))
    n = max(len(lines), 1)
    return np.array([parsed, ast_ok, stdlib_only, nonstdlib, n_imports,
                     len(lines), n_control, has_write, has_fstring, imb,
                     len(code) / 1000.0, (len(code) / n) / 100.0])


def build(kind, tr, te, Xh, Xs):
    parts_tr, parts_te = [], []
    if kind in ("hidden", "both"):
        mu, comps, sd = G.pca_fit(Xh[tr], D)
        parts_tr.append(G.pca_apply(Xh[tr], mu, comps, sd))
        parts_te.append(G.pca_apply(Xh[te], mu, comps, sd))
    if kind in ("struct", "both"):
        smu = Xs[tr].mean(axis=0, keepdims=True)
        ssd = Xs[tr].std(axis=0, keepdims=True)
        ssd[ssd == 0] = 1.0
        parts_tr.append((Xs[tr] - smu) / ssd)
        parts_te.append((Xs[te] - smu) / ssd)
    return (np.concatenate(parts_tr, axis=1),
            np.concatenate(parts_te, axis=1))


def train(kind, tr, te, Xh, Xs, y, lr, steps):
    Ftr, Fte = build(kind, tr, te, Xh, Xs)
    with tempfile.TemporaryDirectory() as td:
        W, _ = G.fit_head(FIT, Ftr.shape[1], Ftr, y[tr], Ftr, y[tr],
                          steps, lr, td)
    return G.softmax(Fte @ W)[:, 0]


def within_auc(scores, labels, tasks):
    by = {}
    for s, l, t in zip(scores, labels, tasks):
        by.setdefault(t, []).append((s, l))
    vals = [G.auc(np.array([x[0] for x in v]), np.array([x[1] for x in v]))
            for v in by.values() if len(set(x[1] for x in v)) > 1]
    return float(np.mean(vals)) if vals else float("nan")


def main():
    ztr, rtr = G.load("/tmp/opencode/jobs/geo_gate/train42.npz",
                      "/tmp/opencode/jobs/geo_gate/train42.json")
    zev, rev = G.load("/tmp/opencode/jobs/geo_gate/eval99.npz",
                      "/tmp/opencode/jobs/geo_gate/eval99.json")
    Xh_tr = ztr["feats"].astype(np.float32)
    Xh_ev = zev["feats"].astype(np.float32)
    y_tr = ztr["task"].astype(np.int64)
    y_ev = zev["task"].astype(np.int64)
    Xs_tr = np.stack([structural(r) for r in rtr])
    Xs_ev = np.stack([structural(r) for r in rev])
    fam_tr = np.array([r["family"] for r in rtr])
    fam_ev = np.array([r["family"] for r in rev])
    Tsk_tr = [r["task"] for r in rtr]
    Tsk_ev = [r["task"] for r in rev]

    # hyperparameters on a task-level split of seed 42
    tasks = sorted(set(Tsk_tr))
    val_tasks = set(tasks[::4])
    tr = np.array([i for i, t in enumerate(Tsk_tr) if t not in val_tasks])
    va = np.array([i for i, t in enumerate(Tsk_tr) if t in val_tasks])

    chosen = {}
    for kind in ("hidden", "struct", "both"):
        best = None
        for lr, steps in GRID:
            sc = train(kind, tr, va, Xh_tr, Xs_tr, y_tr, lr, steps)
            a = G.auc(sc, y_tr[va])
            if best is None or a > best[0]:
                best = (a, lr, steps)
        chosen[kind] = (best[1], best[2])
        print(f"{kind:7s} chosen lr={best[1]} steps={best[2]} val_auc={best[0]:.3f}")

    print(f"\n{'head':7s} {'in_auc':>6s} {'within':>6s} {'argmax':>10s} "
          f"{'LOFO':>6s}")
    rows = []
    all_tr = np.arange(len(y_tr))
    all_ev = np.arange(len(y_ev))
    for kind in ("hidden", "struct", "both"):
        lr, steps = chosen[kind]
        sc = train(kind, all_tr, all_ev, Xh_tr, Xs_tr, y_tr, lr, steps)
        a = G.auc(sc, y_ev)
        wa = within_auc(sc, y_ev, Tsk_ev)
        pol = G.policy(rev, sc)
        # leave-one-family-out
        aucs = []
        for f in sorted(set(fam_tr)):
            ftr = np.array([i for i, x in enumerate(fam_tr) if x != f])
            fte = np.array([i for i, x in enumerate(fam_ev) if x == f])
            if len(fte) == 0:
                continue
            s = train(kind, ftr, fte, Xh_tr, Xs_tr, y_tr, lr, steps)
            if len(set(y_ev[fte].tolist())) > 1:
                aucs.append(G.auc(s, y_ev[fte]))
        lofo = float(np.mean(aucs)) if aucs else float("nan")
        print(f"{kind:7s} {a:6.3f} {wa:6.3f} {pol['gate']:4d}/{pol['n']:<5d} "
              f"{lofo:6.3f}")
        rows.append(dict(kind=kind, in_auc=a, within=wa, argmax=pol["gate"],
                         n=pol["n"], lofo=lofo, lr=lr, steps=steps))
    import json
    json.dump(rows, open("/tmp/opencode/jobs/geo_gate/struct_ablation.json", "w"),
              indent=1)


if __name__ == "__main__":
    main()
