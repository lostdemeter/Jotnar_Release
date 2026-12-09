#!/usr/bin/env python3
"""Decode to text: from a bit string (leaf) to a generated sentence.

Build the hybrid codebook (coarse topic, fine declared style bits) on a natural
corpus. For a leaf, take its medoid sentence, ask the model to rewrite it, and
re-encode the rewrite. Does the generated sentence land back in the same leaf?

  - retrieval section: the medoid itself (bits = the leaf by construction);
  - generative section: a paraphrase of the medoid, then encode it.

    python llm/tools/decode_to_text.py --layer 14 --depth 6 --coarse 3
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


def build(X, idx, depth, style, coarse, max_depth, min_leaf=8):
    mean = X[idx].mean(0); node = {"n": len(idx), "mean": mean}
    if depth >= max_depth or len(idx) < 2 * min_leaf:
        node["leaf"] = True; node["idx"] = idx; return node
    u = top_pc(X[idx] - mean) if depth < coarse else style[depth - coarse]
    proj = (X[idx] - mean) @ u; t = float(np.median(proj))
    left = idx[proj <= t]; right = idx[proj > t]
    if len(left) < min_leaf or len(right) < min_leaf:
        node["leaf"] = True; node["idx"] = idx; return node
    node["u"] = u; node["t_raw"] = float(mean @ u + t)
    node["left"] = build(X, left, depth + 1, style, coarse, max_depth, min_leaf)
    node["right"] = build(X, right, depth + 1, style, coarse, max_depth, min_leaf)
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
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--max-new", type=int, default=30)
    ap.add_argument("--samples", type=int, default=32)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(REPO / "target" / "decode-text"))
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
    style = []
    for name in FRAMES:
        flat = [t for p in pairs[name] for t in p]
        H = embed(flat)
        style.append(unit((H[0::2] - H[1::2]).mean(0)))

    corpus = load_sentences(a.n)
    X = embed(corpus)
    root = build(X, np.arange(len(X)), 0, style, a.coarse, a.depth)

    L = leaves(root)
    rng = np.random.default_rng(0)
    sample = rng.choice(len(L), size=min(a.samples, len(L)), replace=False)

    def gen(prompt):
        ids = tok(prompt, return_tensors="pt").input_ids.to(a.device)
        with torch.no_grad():
            o = model.generate(ids, max_new_tokens=a.max_new, do_sample=False, pad_token_id=tok.eos_token_id)
        return tok.decode(o[0, ids.shape[1]:], skip_special_tokens=True).strip()

    rows, leaf_hits, bit_matches = [], 0, []
    for si in sample:
        leaf = L[si]
        idxs = leaf["idx"]
        D = np.linalg.norm(X[idxs] - leaf["mean"], axis=1)
        medoid = corpus[idxs[int(np.argmin(D))]]
        target_bits, _ = encode(root, leaf["mean"])
        # retrieval section
        med_bits, med_leaf = encode(root, X[idxs[int(np.argmin(D))]])
        # generative section: paraphrase the medoid
        text = gen(f"Rewrite this sentence in one sentence:\n{medoid}\n\nRewrite:")
        if not text:
            text = medoid
        H = embed([text])
        gbits, gleaf = encode(root, H[0])
        hit = int(gleaf is leaf)
        leaf_hits += hit
        bm = float(np.mean([x == y for x, y in zip(gbits, target_bits)])) if len(gbits) == len(target_bits) else 0.0
        bit_matches.append(bm)
        rows.append({"medoid": medoid[:120], "generated": text[:160],
                     "leaf_match": bool(hit), "bit_match": bm,
                     "retrieval_leaf_match": bool(med_leaf is leaf)})

    result = {
        "model": a.model, "layer": a.layer, "depth": a.depth, "coarse": a.coarse,
        "leaves": len(L), "samples": len(sample),
        "generative_leaf_match_rate": leaf_hits / len(sample),
        "generative_bit_match_mean": float(np.mean(bit_matches)),
        "retrieval_leaf_match_rate": float(np.mean([r["retrieval_leaf_match"] for r in rows])),
        "examples": rows[:8],
        "note": "decode = medoid (section) + paraphrase (generative); re-encode the text",
    }
    (out / f"decode_{a.model.split('/')[-1]}_L{a.layer}.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({k: result[k] for k in ("leaves", "samples", "generative_leaf_match_rate",
                                             "generative_bit_match_mean", "retrieval_leaf_match_rate")}, indent=2))
    for r in rows[:6]:
        print(f"medoid: {r['medoid']}")
        print(f"  gen : {r['generated']}  leaf_match={r['leaf_match']} bit_match={r['bit_match']:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
