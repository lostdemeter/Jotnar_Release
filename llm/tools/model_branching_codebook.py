#!/usr/bin/env python3
"""Model branching codebook: the horn tree on the representation space.

Build a binary tree over a corpus of model representations (layer 14) by PCA
splits. Each node is a branch rotation (the top principal direction) plus a
threshold; the bit is the side. A leaf is a horn; the path is the bit string.

  - encoder = itinerary (traverse the tree);
  - decoder = section (leaf centroid / medoid / a member);
  - test encode(decode(bits)) = bits, decode(encode(x)) != x, fiber size,
    reconstruction error, section invariance, noise robustness;
  - labeled check: do the bits separate sentiment / formality / politeness pairs?

    python llm/tools/model_branching_codebook.py --layer 14 --depth 6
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
    v = C.mean(0)
    v = v / (np.linalg.norm(v) + 1e-30)
    for _ in range(iters):
        v = C.T @ (C @ v)
        nv = np.linalg.norm(v)
        if nv < 1e-30:
            break
        v = v / nv
    return v


def build(X, idx, depth, max_depth, min_leaf=8):
    node = {"n": len(idx), "mean": X[idx].mean(0)}
    if depth >= max_depth or len(idx) < 2 * min_leaf:
        node["leaf"] = True; node["idx"] = idx
        return node
    C = X[idx] - node["mean"]
    u = top_pc(C)
    proj = C @ u
    t = float(np.median(proj))
    left = idx[proj <= t]; right = idx[proj > t]
    if len(left) < min_leaf or len(right) < min_leaf:
        node["leaf"] = True; node["idx"] = idx
        return node
    node["u"] = u; node["t_raw"] = float(node["mean"] @ u + t)
    node["left"] = build(X, left, depth + 1, max_depth, min_leaf)
    node["right"] = build(X, right, depth + 1, max_depth, min_leaf)
    return node


def encode(node, x):
    bits = []
    while not node.get("leaf"):
        b = 0 if x @ node["u"] <= node["t_raw"] else 1
        bits.append(b)
        node = node["left"] if b == 0 else node["right"]
    return bits, node


def leaves(node, acc=None):
    if acc is None:
        acc = []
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
    ap.add_argument("--n", type=int, default=1500)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(REPO / "target" / "branch-codebook"))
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

    corpus = load_sentences(a.n)
    X = embed(corpus)
    root = build(X, np.arange(len(X)), 0, a.depth)

    L = leaves(root)
    occup = [l["n"] for l in L]
    cents = np.stack([X[l["idx"]].mean(0) for l in L])

    # reconstruction and round trip
    rec = []
    for i, x in enumerate(X):
        bits, leaf = encode(root, x)
        rec.append(float(np.linalg.norm(x - leaf["mean"]) / (np.linalg.norm(x) + 1e-30)))
    # exact round trip: representative of each leaf re-encodes to that leaf
    rt = 0
    for leaf in L:
        bits, back = encode(root, leaf["mean"])
        rt += int(back is leaf)

    # section invariance: centroid vs a random member of the leaf
    rng = np.random.default_rng(0)
    sec_ok = 0
    for leaf in L:
        mem = X[leaf["idx"][rng.integers(0, len(leaf["idx"]))]]
        _, b1 = encode(root, leaf["mean"]); _, b2 = encode(root, mem)
        sec_ok += int(b1 is b2)

    # noise robustness
    sigma = 0.05 * float(np.std(X))
    flipped = []
    for i in range(min(300, len(X))):
        bits, _ = encode(root, X[i])
        bits2, _ = encode(root, X[i] + sigma * rng.standard_normal(X.shape[1]))
        flipped.append(float(np.mean(np.array(bits) != np.array(bits2))))
    noise_flip = float(np.mean(flipped))

    # labeled check: do bits separate sentiment/formality/politeness pairs?
    pairs = json.loads((REPO / "demos/geometric-downcast/frames/minimal_pairs.json").read_text())
    labeled = {}
    for name in ("sentiment", "formality", "politeness"):
        flat = [t for p in pairs[name] for t in p]
        H = embed(flat)
        bits = [tuple(encode(root, H[i])[0]) for i in range(len(H))]
        pos, neg = bits[0::2], bits[1::2]
        diff = float(np.mean([a_ != b_ for a_, b_ in zip(pos, neg)]))
        # best single bit accuracy for pos vs neg
        depth = len(pos[0])
        accs = []
        for d in range(depth):
            bp = np.array([x[d] for x in pos]); bn = np.array([x[d] for x in neg])
            acc = max(np.mean(np.concatenate([bp == 0, bn == 1])), np.mean(np.concatenate([bp == 1, bn == 0])))
            accs.append(float(acc))
        labeled[name] = {"pair_bits_differ_frac": diff, "best_single_bit_acc": max(accs) if accs else 0.0}

    result = {
        "model": a.model, "layer": a.layer, "depth": a.depth, "corpus": len(X),
        "leaves": len(L), "occupancy": {"min": int(np.min(occup)), "median": float(np.median(occup)), "max": int(np.max(occup))},
        "round_trip_leaf_identity": f"{rt}/{len(L)}",
        "section_invariance_centroid_member": f"{sec_ok}/{len(L)}",
        "reconstruction_rel_error_median": float(np.median(rec)),
        "noise_bit_flip_frac": noise_flip,
        "labeled": labeled,
        "note": "binary PCA-split codebook on layer-L representations; measurement",
    }
    (out / f"codebook_{a.model.split('/')[-1]}_L{a.layer}.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
