#!/usr/bin/env python3
"""Real EN <-> code translation with HumanEval.

Pairs: docstring (natural language) and canonical solution (code), 164 problems.
Estimate a code direction on the train split, test on held-out pairs:

  - retrieval: NL + alpha*code_dir -> nearest held-out code (top-1), vs baseline
    (no direction) and a random direction;
  - reverse: code - alpha*code_dir -> nearest held-out NL;
  - classifier: a ridge probe NL-vs-code trained on train, tested held out, then
    applied to steered NL to see whether the direction flips the classifier.

    python llm/tools/en_code_translation.py --layer 14 --out target/en-code
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
HE = "/tmp/opencode/humaneval.jsonl"


def unit(v):
    return v / (np.linalg.norm(v) + 1e-30)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--layer", type=int, default=14)
    ap.add_argument("--train", type=float, default=0.75)
    ap.add_argument("--alphas", default="0.25,0.5,1.0,2.0")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(REPO / "target" / "en-code"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    alphas = [float(x) for x in a.alphas.split(",")]
    L = a.layer

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).to(a.device).eval()

    def embed(texts, mode="mean"):
        H = np.zeros((len(texts), model.config.hidden_size), dtype=np.float64)
        with torch.no_grad():
            for i in range(0, len(texts), 16):
                chunk = texts[i:i + 16]
                enc = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=192).to(a.device)
                hs = model(**enc, output_hidden_states=True).hidden_states[L].float()
                if mode == "last":
                    idx = enc["attention_mask"].sum(1).long() - 1
                    H[i:i + len(chunk)] = hs[torch.arange(len(chunk)), idx].cpu().numpy()
                else:
                    m = enc["attention_mask"].float(); m[:, 0] = 0.0; m[:, -1] = 0.0
                    H[i:i + len(chunk)] = ((hs * m.unsqueeze(-1)).sum(1) / m.sum(1, keepdim=True).clamp(min=1)).cpu().numpy()
        return H

    pairs = []
    for line in Path(HE).read_text().splitlines():
        it = json.loads(line)
        m = re.search(r'"""(.*?)"""', it["prompt"], re.S)
        nl = m.group(1) if m else it["prompt"]
        nl = "\n".join(l for l in nl.splitlines() if not l.strip().startswith(">>>")).strip()
        code = it["canonical_solution"].strip()
        if len(nl) > 20 and len(code) > 10:
            pairs.append((nl, code))
    rng = np.random.default_rng(0)
    order = rng.permutation(len(pairs))
    pairs = [pairs[i] for i in order]
    ntr = int(round(a.train * len(pairs)))
    tr, te = pairs[:ntr], pairs[ntr:]

    Hnl_tr, Hcode_tr = embed([p[0] for p in tr]), embed([p[1] for p in tr])
    Hnl_te, Hcode_te = embed([p[0] for p in te]), embed([p[1] for p in te])
    code_dir = unit((Hcode_tr - Hnl_tr).mean(0))
    nl_dir = unit((Hnl_tr - Hcode_tr).mean(0))
    rnd = unit(np.random.default_rng(1).standard_normal(code_dir.shape[0]))

    def top1(src, tgt, direction, sign, alpha):
        S = np.array([unit(x) for x in src])
        T = np.array([unit(x) for x in tgt])
        hits = 0
        for i in range(len(S)):
            pred = unit(S[i] + sign * alpha * direction)
            hits += int(np.argmax(T @ pred) == i)
        return hits / len(S)

    retrieval = {"nl_to_code": {}, "code_to_nl": {}, "nl_to_code_random": {}}
    retrieval["baseline_nl_to_code"] = top1(Hnl_te, Hcode_te, np.zeros_like(code_dir), 1, 0.0)
    retrieval["baseline_code_to_nl"] = top1(Hcode_te, Hnl_te, np.zeros_like(code_dir), 1, 0.0)
    for al in alphas:
        retrieval["nl_to_code"][str(al)] = top1(Hnl_te, Hcode_te, code_dir, +1, al)
        retrieval["code_to_nl"][str(al)] = top1(Hcode_te, Hnl_te, nl_dir, +1, al)
        retrieval["nl_to_code_random"][str(al)] = top1(Hnl_te, Hcode_te, rnd, +1, al)

    # ridge classifier NL(0) vs code(1)
    def fit_probe(X, y, lam=1.0):
        mu, sd = X.mean(0), X.std(0) + 1e-8
        Xc = (X - mu) / sd
        w = np.linalg.solve(Xc.T @ Xc + lam * np.eye(Xc.shape[1]), Xc.T @ y)
        b = float(y.mean() - (Xc @ w).mean())
        return (w, b, mu, sd)

    def predict(probe, X):
        w, b, mu, sd = probe
        return (X - mu) / sd @ w + b

    Xtr = np.vstack([Hnl_tr, Hcode_tr])
    ytr = np.concatenate([np.zeros(len(Hnl_tr)), np.ones(len(Hcode_tr))])
    probe = fit_probe(Xtr, ytr)
    Xte = np.vstack([Hnl_te, Hcode_te])
    yte = np.concatenate([np.zeros(len(Hnl_te)), np.ones(len(Hcode_te))])
    acc = float(np.mean((predict(probe, Xte) > 0.5) == (yte > 0.5)))

    steer = {}
    for al in alphas:
        steered = np.array([unit(x + al * code_dir) for x in Hnl_te])
        steer[str(al)] = float(np.mean(predict(probe, steered) > 0.5))

    result = {
        "model": a.model, "layer": L, "pairs": len(pairs), "train": ntr, "test": len(te),
        "retrieval": retrieval,
        "classifier": {"heldout_accuracy": acc, "nl_steered_to_code_frac": steer},
        "note": "HumanEval docstring<->solution; retrieval is 1-of-N held-out; measurement",
    }
    (out / f"en_code_{a.model.split('/')[-1]}_L{L}.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
