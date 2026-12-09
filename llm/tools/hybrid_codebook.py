#!/usr/bin/env python3
"""Hybrid branching codebook: topic bits coarse, style bits fine.

A binary tree over sentence representations where:
  - depth < coarse : split along the top principal direction (topic / dominant
    variance);
  - depth >= coarse : split along a DECLARED style direction (sentiment,
    formality, politeness, cycling), at the node median.

This tests whether fine, declared rotations give semantic style bits while the
coarse levels still partition by topic, and whether the codec stays stable.

    python llm/tools/hybrid_codebook.py --layer 14 --depth 6 --coarse 3
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
BOOKS = [
    "/home/balrog/Documents/BACKUP_misc/termly_test4/riemann_constructive/alice.txt",
    "/home/balrog/Documents/BACKUP_misc/termly_test4/riemann_constructive/pride.txt",
    "/home/balrog/Documents/BACKUP_misc/termly_test4/riemann_constructive/moby.txt",
]
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
FRAMES = ("sentiment", "formality", "politeness")


def unit(v):
    return v / (np.linalg.norm(v) + 1e-30)


def load_sentences(n, seed=0):
    sents = []
    for b in BOOKS:
        txt = Path(b).read_text(errors="ignore")
        i = txt.find("*** START OF")
        if i >= 0:
            j = txt.find("***", i + 3)
            if j >= 0:
                txt = txt[j + 3:]
        i = txt.find("*** END OF")
        if i >= 0:
            txt = txt[:i]
        for s in re.split(r"(?<=[.!?])\s+", txt):
            s = " ".join(s.split()); low = s.lower()
            if not (6 <= len(s.split()) <= 32) or not re.search(r"[A-Za-z]{3}", s):
                continue
            if any(bad in low for bad in ("gutenberg", "license", "foundation", "ebook",
                                          "transcriber", "produced by", "chapter", "volume",
                                          "www.", "http")):
                continue
            sents.append(s)
    seen, uniq = set(), []
    for s in sents:
        if s not in seen:
            seen.add(s); uniq.append(s)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(uniq), size=min(n, len(uniq)), replace=False)
    return [uniq[i] for i in idx]


def top_pc(C, iters=20):
    v = C.mean(0); v = v / (np.linalg.norm(v) + 1e-30)
    for _ in range(iters):
        v = C.T @ (C @ v); nv = np.linalg.norm(v)
        if nv < 1e-30:
            break
        v = v / nv
    return v


def build(X, idx, depth, style_dirs, coarse, max_depth, min_leaf=8):
    mean = X[idx].mean(0)
    node = {"n": len(idx), "mean": mean}
    if depth >= max_depth or len(idx) < 2 * min_leaf:
        node["leaf"] = True; node["idx"] = idx; return node
    if depth < coarse:
        u = top_pc(X[idx] - mean); kind = "topic"
    else:
        u = style_dirs[(depth - coarse) % len(style_dirs)]; kind = "style"
    proj = (X[idx] - mean) @ u
    t = float(np.median(proj))
    left = idx[proj <= t]; right = idx[proj > t]
    if len(left) < min_leaf or len(right) < min_leaf:
        node["leaf"] = True; node["idx"] = idx; return node
    node["u"] = u; node["t_raw"] = float(mean @ u + t); node["kind"] = kind
    node["left"] = build(X, left, depth + 1, style_dirs, coarse, max_depth, min_leaf)
    node["right"] = build(X, right, depth + 1, style_dirs, coarse, max_depth, min_leaf)
    return node


def encode(node, x):
    bits = []
    while not node.get("leaf"):
        b = 0 if x @ node["u"] <= node["t_raw"] else 1
        bits.append(b); node = node["left"] if b == 0 else node["right"]
    return bits, node


def leaves(node, acc=None):
    acc = [] if acc is None else acc
    if node.get("leaf"):
        acc.append(node)
    else:
        leaves(node["left"], acc); leaves(node["right"], acc)
    return acc


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--layer", type=int, default=14)
    ap.add_argument("--depth", type=int, default=6)
    ap.add_argument("--coarse", type=int, default=3)
    ap.add_argument("--n", type=int, default=1500)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(REPO / "target" / "hybrid-codebook"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).to(a.device).eval()

    def embed(texts):
        H = np.zeros((len(texts), model.config.hidden_size), dtype=np.float64)
        with torch.no_grad():
            for i in range(0, len(texts), 16):
                chunk = texts[i:i + 16]
                enc = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=128).to(a.device)
                hs = model(**enc, output_hidden_states=True).hidden_states[a.layer].float()
                m = enc["attention_mask"].float(); m[:, 0] = 0.0; m[:, -1] = 0.0
                H[i:i + len(chunk)] = ((hs * m.unsqueeze(-1)).sum(1) / m.sum(1, keepdim=True).clamp(min=1)).cpu().numpy()
        return H

    pairs = json.loads((REPO / "demos/geometric-downcast/frames/minimal_pairs.json").read_text())
    ntr = {name: int(round(0.75 * len(pairs[name]))) for name in FRAMES}
    style_dirs = {}
    for name in FRAMES:
        flat = [t for p in pairs[name][:ntr[name]] for t in p]   # train split only
        H = embed(flat)
        style_dirs[name] = unit((H[0::2] - H[1::2]).mean(0))
    style_list = [style_dirs[n] for n in FRAMES]

    corpus = load_sentences(a.n)
    X = embed(corpus)
    root = build(X, np.arange(len(X)), 0, style_list, a.coarse, a.depth)

    L = leaves(root)
    occup = [l["n"] for l in L]
    rec = [float(np.linalg.norm(x - encode(root, x)[1]["mean"]) / (np.linalg.norm(x) + 1e-30)) for x in X]
    rt = sum(1 for l in L if encode(root, l["mean"])[1] is l)
    rng = np.random.default_rng(0)
    sec = sum(1 for l in L if encode(root, l["mean"])[1] is encode(root, X[l["idx"][rng.integers(0, len(l["idx"]))]])[1])
    sigma = 0.05 * float(np.std(X))
    flip = []
    for i in range(min(300, len(X))):
        b1, _ = encode(root, X[i]); b2, _ = encode(root, X[i] + sigma * rng.standard_normal(X.shape[1]))
        flip.append(float(np.mean(np.array(b1) != np.array(b2))))

    labeled = {}
    for name in FRAMES:
        ps = pairs[name][ntr[name]:]                 # held-out pairs
        flat = [t for p in ps for t in p]
        H = embed(flat)
        bits = [encode(root, H[i])[0] for i in range(len(H))]
        pos, neg = bits[0::2], bits[1::2]
        diff = float(np.mean([a_ != b_ for a_, b_ in zip(pos, neg)]))
        depth = len(pos[0]); accs = []
        for d in range(depth):
            bp = np.array([x[d] for x in pos]); bn = np.array([x[d] for x in neg])
            accs.append(float(max(np.mean(np.concatenate([bp == 0, bn == 1])), np.mean(np.concatenate([bp == 1, bn == 0])))))
        idx = a.coarse + FRAMES.index(name)
        labeled[name] = {"n_test_pairs": len(ps), "pair_bits_differ_frac": diff,
                         "best_single_bit_acc": max(accs),
                         "style_bit_index": idx, "style_bit_acc": accs[idx] if idx < depth else None}

    result = {
        "model": a.model, "layer": a.layer, "depth": a.depth, "coarse": a.coarse, "corpus": len(X),
        "leaves": len(L), "occupancy": {"min": int(np.min(occup)), "median": float(np.median(occup)), "max": int(np.max(occup))},
        "round_trip": f"{rt}/{len(L)}", "section_invariance": f"{sec}/{len(L)}",
        "reconstruction_rel_error_median": float(np.median(rec)), "noise_bit_flip_frac": float(np.mean(flip)),
        "labeled": labeled,
        "note": "hybrid: PCA coarse bits, declared style bits fine; measurement",
    }
    (out / f"hybrid_{a.model.split('/')[-1]}_L{a.layer}.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
