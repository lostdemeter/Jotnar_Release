#!/usr/bin/env python3
"""How many style (navigational) bits can the codebook hold?

Hybrid tree: coarse PCA (topic) then a sequence of DECLARED frame directions, one
per fine level. Sweep the number of style bits m and, for each m, measure the
held-out accuracy of each frame's bit at its level.

The hypothesis: the bits are the navigational signs along the implied frame
directions, so the number of usable bits is limited by how independent the
directions are. We also report the pairwise cosines of the frame directions.

    python llm/tools/style_bits_sweep.py --layer 14 --coarse 3
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import frame_battery as fb

BOOKS = [
    "/home/balrog/Documents/BACKUP_misc/termly_test4/riemann_constructive/alice.txt",
    "/home/balrog/Documents/BACKUP_misc/termly_test4/riemann_constructive/pride.txt",
    "/home/balrog/Documents/BACKUP_misc/termly_test4/riemann_constructive/moby.txt",
]
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
STRONG_POS = ["delighted", "thrilled", "elated", "ecstatic", "overjoyed", "exultant"]
MILD_POS = ["pleased", "content", "glad", "satisfied", "fine", "okay"]
STRONG_NEG = ["devastated", "furious", "dismayed", "miserable", "heartbroken", "enraged"]
MILD_NEG = ["upset", "disappointed", "sad", "annoyed", "concerned", "unhappy"]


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


def build(X, idx, depth, style, coarse, max_depth, min_leaf=4):
    mean = X[idx].mean(0); node = {"n": len(idx), "mean": mean}
    if depth >= max_depth or len(idx) < 2 * min_leaf:
        node["leaf"] = True; node["idx"] = idx; return node
    if depth < coarse:
        u = top_pc(X[idx] - mean)
    else:
        u = style[depth - coarse]
    proj = (X[idx] - mean) @ u
    t = float(np.median(proj))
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
    ap.add_argument("--coarse", type=int, default=3)
    ap.add_argument("--n", type=int, default=2500)
    ap.add_argument("--min-leaf", type=int, default=4)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(REPO / "target" / "style-bits"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True) if False else out.mkdir(parents=True, exist_ok=True)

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

    mp = json.loads((REPO / "demos/geometric-downcast/frames/minimal_pairs.json").read_text())
    style_texts = json.loads((REPO / "demos/geometric-downcast/style/texts.json").read_text())
    v1 = fb.sentence_pairs(style_texts)
    intensity = ([(f"I am {STRONG_POS[i % 6]} that {b}.", f"I am {MILD_POS[i % 6]} that {b}.")
                  for i, b in enumerate(fb.BASES)] +
                 [(f"I am {STRONG_NEG[i % 6]} that {b}.", f"I am {MILD_NEG[i % 6]} that {b}.")
                  for i, b in enumerate(fb.BASES)])
    frames = {
        "sentiment": mp["sentiment"],
        "formality": mp["formality"],
        "politeness": mp["politeness"],
        "certainty": [(f"It is certain that {b}.", f"It is possible that {b}.") for b in fb.BASES],
        "tense": v1["tense"],
        "number": v1["number"],
        "intensity": intensity,
        "negation": [(f"{b}.", f"It is not true that {b}.") for b in fb.BASES],
    }
    order = list(frames)

    # style directions on a train split, and held-out pairs
    ntr = {n: int(round(0.75 * len(frames[n]))) for n in order}
    dirs, held = {}, {}
    for n in order:
        flat = [t for p in frames[n][:ntr[n]] for t in p]
        H = embed(flat)
        dirs[n] = unit((H[0::2] - H[1::2]).mean(0))
        held[n] = frames[n][ntr[n]:]

    cos = {n: {m: float(dirs[n] @ dirs[m]) for m in order} for n in order}

    corpus = load_sentences(a.n)
    X = embed(corpus)
    results = {}
    for m in range(1, len(order) + 1):
        style = [dirs[n] for n in order[:m]]
        root = build(X, np.arange(len(X)), 0, style, a.coarse, a.coarse + m, min_leaf=a.min_leaf)
        L = leaves(root)
        occup = [l["n"] for l in L]
        rec = [float(np.linalg.norm(x - encode(root, x)[1]["mean"]) / (np.linalg.norm(x) + 1e-30)) for x in X]
        rt = sum(1 for l in L if encode(root, l["mean"])[1] is l)
        rng = np.random.default_rng(0)
        sec = sum(1 for l in L if encode(root, l["mean"])[1] is encode(root, X[l["idx"][rng.integers(0, len(l["idx"]))]])[1])
        sig = 0.05 * float(np.std(X)); flip = []
        for i in range(min(300, len(X))):
            b1, _ = encode(root, X[i]); b2, _ = encode(root, X[i] + sig * rng.standard_normal(X.shape[1]))
            flip.append(float(np.mean(np.array(b1) != np.array(b2))))
        per = {}
        for j, n in enumerate(order[:m]):
            ps = held[n]; flat = [t for p in ps for t in p]; H = embed(flat)
            bits = [encode(root, H[i])[0] for i in range(len(H))]
            k = a.coarse + j
            pos = [b[k] for b in bits[0::2] if len(b) > k]
            neg = [b[k] for b in bits[1::2] if len(b) > k]
            if not pos or not neg:
                per[n] = None; continue
            bp = np.array(pos); bn = np.array(neg)
            acc = max(np.mean(np.concatenate([bp == 0, bn == 1])), np.mean(np.concatenate([bp == 1, bn == 0])))
            per[n] = float(acc)
        results[str(m)] = {
            "frames": order[:m], "actual_leaves": len(L),
            "occupancy_median": float(np.median(occup)), "round_trip": f"{rt}/{len(L)}",
            "section_invariance": f"{sec}/{len(L)}", "reconstruction_median": float(np.median(rec)),
            "noise_flip": float(np.mean(flip)), "heldout_style_bits": per,
        }

    result = {"model": a.model, "layer": a.layer, "coarse": a.coarse, "corpus": len(X),
              "frame_cosines": cos, "sweep": results,
              "note": "style bits are navigational signs along declared directions; held-out per-frame accuracy as m grows"}
    (out / f"style_bits_{a.model.split('/')[-1]}_L{a.layer}.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({"model": a.model, "layer": a.layer, "coarse": a.coarse, "corpus": len(X),
                      "frame_cosines": cos}, indent=2)[:1200])
    for m, r in results.items():
        print(f"m={m} leaves={r['actual_leaves']} rec={r['reconstruction_median']:.3f} noise={r['noise_flip']:.3f} "
              f"bits={ {k: (round(v,2) if v is not None else None) for k,v in r['heldout_style_bits'].items()} }")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
