#!/usr/bin/env python3
"""Geometric gate on the preflight-hard suite.

Every candidate passes the AST/stdlib preflight, so `preflight` features are
constant and a head fed only those is at chance. If the hidden-state head ranks
the correct candidate above its runnable-but-wrong siblings, that is semantic
signal beyond the preflight.

Heads (all Jotnar listings trained by `jotnar-fit`):
  preflight  parsed, ast_ok, stdlib_only, nonstdlib, n_imports
  struct     the same plus line/shape features
  hidden     PCA-64 of the last-token Qwen hidden state of prompt+plan
  both       hidden + struct
"""
import json
import os
import sys
import tempfile

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import geo_gate_train as G  # noqa
from freeform_hard import make_hard_tasks  # noqa
from precision_probe import SNAP, install, pos_ids, restore  # noqa

FIT = os.path.join(HERE, "..", "..", "target", "release", "jotnar-fit")
D = 64
LR, STEPS = 0.05, 200


def prompt_for(task):
    return (
        "You are the planner in a bounded agent loop.\n"
        f"GOAL: {task['prompt']}\n"
        f"INPUT FILES: {', '.join(task['files'])}\n"
        "Work in the current directory. Use only the Python standard library.\n\n"
        "Respond with EXACTLY ONE JSON object and nothing else:\n"
        '{"action":"tool","tool":{"name":"workspace_run",'
        '"arguments":{"code_lines":["line 1","line 2"]}}}\n'
        "One statement per line. No markdown fences, no explanation.\n")


def plan_text(task, code):
    obj = {"action": "tool", "tool": {
        "name": "workspace_run",
        "arguments": {"code_lines": code.splitlines()}}}
    return prompt_for(task) + json.dumps(obj)


@torch.inference_mode()
def hidden_of(model, tok, text):
    enc = tok(text, return_tensors="pt")
    ids = enc["input_ids"].cuda()
    mask = torch.ones_like(ids)
    out = model.model(ids, attention_mask=mask, position_ids=pos_ids(mask),
                      use_cache=False)
    return out.last_hidden_state[0, -1].float().cpu().numpy().astype(np.float16)


def structs(code):
    import ast
    stdlib = set(sys.stdlib_module_names) | {"__future__"}
    parsed = 1.0
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return np.array([1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], np.float64)
    non = imp = ctrl = write = fstr = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            mods = [node.module] if node.module and not node.level else []
        else:
            mods = []
        for m in mods:
            imp += 1
            if m.split(".")[0] not in stdlib:
                non += 1
        if isinstance(node, (ast.For, ast.If, ast.With, ast.Try, ast.While)):
            ctrl += 1
        if isinstance(node, ast.JoinedStr):
            fstr = 1
    write = int(("'w'" in code or '"w"' in code) or ".write(" in code
                or "to_csv" in code)
    pre = [parsed, 1.0, float(non == 0), non, imp]
    extra = [len(code.splitlines()), ctrl, write, fstr,
             abs(code.count("(") - code.count(")")),
             len(code) / 1000.0,
             len(code) / max(len(code.splitlines()), 1) / 100.0]
    return np.array(pre), np.array(extra)


def build(kind, tr, te, Xh, Xp, Xs):
    parts_tr, parts_te = [], []
    if kind in ("hidden", "both"):
        mu, comps, sd = G.pca_fit(Xh[tr], D)
        parts_tr.append(G.pca_apply(Xh[tr], mu, comps, sd))
        parts_te.append(G.pca_apply(Xh[te], mu, comps, sd))
    if kind in ("preflight", "struct", "both"):
        X = Xp if kind == "preflight" else Xs
        mu = X[tr].mean(axis=0, keepdims=True)
        sd = X[tr].std(axis=0, keepdims=True)
        sd[sd == 0] = 1.0
        parts_tr.append((X[tr] - mu) / sd)
        parts_te.append((X[te] - mu) / sd)
    return (np.concatenate(parts_tr, axis=1),
            np.concatenate(parts_te, axis=1))


def train(kind, tr, te, Xh, Xp, Xs, y):
    Ftr, Fte = build(kind, tr, te, Xh, Xp, Xs)
    with tempfile.TemporaryDirectory() as td:
        W, _ = G.fit_head(FIT, Ftr.shape[1], Ftr, y[tr], Ftr, y[tr],
                          STEPS, LR, td)
    return G.softmax(Fte @ W)[:, 0]


def select(scores, labels, tasks):
    """Strict-top count and mean normalized rank of the correct candidate.

    Rank 0 is best, 1 is worst; ties get the average rank, so a constant head
    scores ~0.5 (chance) instead of winning on list order.
    """
    by = {}
    for s, l, t in zip(scores, labels, tasks):
        by.setdefault(t, []).append((float(s), int(l)))
    strict = 0
    ranks = []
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
    tasks = make_hard_tasks(seed=7, variants=8)
    tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)
    base = AutoModelForCausalLM.from_pretrained(
        SNAP, dtype=torch.float16, device_map="cuda", local_files_only=True)
    core = base
    core.eval()
    saved = install(core, "fp32_resid")

    feats, y, tnames, fams, kinds = [], [], [], [], []
    try:
        for ti, task in enumerate(tasks):
            for code, label, kind in [(task["reference"], 1, "correct")] + \
                    [(w, 0, f"wrong{i}") for i, w in enumerate(task["wrong"])]:
                feats.append(hidden_of(core, tok, plan_text(task, code)))
                y.append(label)
                tnames.append(task["name"])
                fams.append(task["family"])
                kinds.append(kind)
            print(f"[{ti + 1:2d}/{len(tasks)}] {task['name']}", flush=True)
    finally:
        restore(saved)

    Xh = np.stack(feats).astype(np.float32)
    y = np.array(y, np.int64)
    tnames = np.array(tnames)
    fams = np.array(fams)
    Xp, Xs = [], []
    for task in tasks:
        codes = [task["reference"]] + task["wrong"]
        for code in codes:
            p, e = structs(code)
            Xp.append(p)
            Xs.append(np.concatenate([p, e]))
    Xp = np.stack(Xp)
    Xs = np.stack(Xs)
    print(f"\n{len(y)} candidates, {y.sum()} correct, "
          f"{len(set(tnames))} tasks, {len(set(fams))} families")
    print("preflight constant:", bool(np.all(Xp[:, 0] == 1)
                                      and np.all(Xp[:, 1] == 1)
                                      and np.all(Xp[:, 2] == 1)))
    np.savez_compressed("/tmp/opencode/jobs/geo_gate/hard_feats.npz",
                        feats=Xh, y=y, tnames=tnames, fams=fams,
                        Xp=Xp, Xs=Xs)

    uniq = sorted(set(tnames))
    fold_of = {t: i % 5 for i, t in enumerate(uniq)}
    kinds_h = ("preflight", "struct", "hidden", "both")

    def cv_scores(kind):
        sc = np.zeros(len(y))
        for f in range(5):
            te = np.array([i for i, t in enumerate(tnames)
                           if fold_of[t] == f])
            tr = np.array([i for i, t in enumerate(tnames)
                           if fold_of[t] != f])
            sc[te] = train(kind, tr, te, Xh, Xp, Xs, y)
        return sc

    print(f"\n5-fold task CV      {'AUC':>6s} {'strict':>8s} {'rank':>6s}")
    cv = {}
    for kind in kinds_h:
        sc = cv_scores(kind)
        cv[kind] = sc
        strict, n, rank = select(sc, y, tnames)
        print(f"  {kind:10s} {G.auc(sc, y):6.3f} {strict:4d}/{n:<4d} "
              f"{rank:6.3f}")

    print(f"\nleave-one-family-out   {'AUC':>6s} {'strict':>8s} {'rank':>6s}")
    lofo = {}
    for kind in kinds_h:
        sc = np.zeros(len(y))
        for f in sorted(set(fams)):
            te = np.array([i for i, x in enumerate(fams) if x == f])
            tr = np.array([i for i, x in enumerate(fams) if x != f])
            sc[te] = train(kind, tr, te, Xh, Xp, Xs, y)
        lofo[kind] = sc
        strict, n, rank = select(sc, y, tnames)
        print(f"  {kind:10s} {G.auc(sc, y):6.3f} {strict:4d}/{n:<4d} "
              f"{rank:6.3f}")

    json.dump(dict(cv={k: G.auc(v, y) for k, v in cv.items()},
                   cv_selection={k: select(v, y, tnames) for k, v in cv.items()},
                   lofo={k: G.auc(v, y) for k, v in lofo.items()},
                   lofo_selection={k: select(v, y, tnames)
                                   for k, v in lofo.items()}),
              open("/tmp/opencode/jobs/geo_gate/hard_report.json", "w"),
              indent=1)


if __name__ == "__main__":
    main()
