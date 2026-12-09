#!/usr/bin/env python3
"""Discover axes by clustering chord directions — implied or declared?

Collect local chord directions (each sentence to its k nearest neighbours),
cluster them on the sphere (spherical k-means), and compare the discovered axes to
the declared frame directions.

  - if a declared frame matches a discovered axis (high |cos|), it is implied by
    the data;
  - if not, it is a declared overlay.

Also reports the coherence of the clusters and the pairwise geometry of the
discovered axes (are they near-orthogonal?).

    python llm/tools/discover_axes.py --layer 14 --k 8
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


def spherical_kmeans(C, K, iters=60, seed=0):
    rng = np.random.default_rng(seed)
    cent = C[rng.choice(len(C), K, replace=False)].copy()
    cent = np.array([unit(c) for c in cent])
    assign = None
    for _ in range(iters):
        sims = C @ cent.T
        assign = np.argmax(sims, axis=1)
        new = np.zeros_like(cent)
        for k in range(K):
            m = assign == k
            new[k] = C[m].mean(0) if m.sum() > 0 else C[rng.integers(len(C))]
        cent = np.array([unit(c) for c in new])
    return cent, assign


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--layer", type=int, default=14)
    ap.add_argument("--n", type=int, default=2500)
    ap.add_argument("--neighbors", type=int, default=4)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(REPO / "target" / "discover-axes"))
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
    Xn = np.array([unit(x) for x in X])
    S = Xn @ Xn.T
    np.fill_diagonal(S, -1.0)
    nbr = np.argsort(-S, axis=1)[:, :a.neighbors]

    chords = []
    for i in range(len(X)):
        for j in nbr[i]:
            d = X[j] - X[i]
            if np.linalg.norm(d) > 1e-9:
                chords.append(unit(d))
    C = np.array(chords)

    cent, assign = spherical_kmeans(C, a.k)
    sizes = [int(np.sum(assign == k)) for k in range(a.k)]
    coh = [float(np.mean([cent[k] @ c for c, asg in zip(C, assign) if asg == k])) if sizes[k] else 0.0
           for k in range(a.k)]
    # shuffled-chord baseline
    rng = np.random.default_rng(1)
    perm = rng.permutation(len(C))
    Crand = C[perm]
    cent_r, assign_r = spherical_kmeans(Crand, a.k, seed=2)
    coh_r = [float(np.mean([cent_r[k] @ c for c, asg in zip(Crand, assign_r) if asg == k])) for k in range(a.k)]

    # declared frame directions
    mp = json.loads((REPO / "demos/geometric-downcast/frames/minimal_pairs.json").read_text())
    style_texts = json.loads((REPO / "demos/geometric-downcast/style/texts.json").read_text())
    v1 = fb.sentence_pairs(style_texts)
    frames = {"sentiment": mp["sentiment"], "formality": mp["formality"],
              "politeness": mp["politeness"], "tense": v1["tense"], "number": v1["number"]}
    frame_dirs = {}
    for name, ps in frames.items():
        flat = [t for p in ps for t in p]
        H = embed(flat)
        frame_dirs[name] = unit((H[0::2] - H[1::2]).mean(0))

    align = {name: [float(abs(cent[k] @ frame_dirs[name])) for k in range(a.k)] for name in frames}
    best = {name: int(np.argmax(align[name])) for name in frames}

    # pairwise geometry of discovered axes
    geo = {f"ax{i+1}": {f"ax{j+1}": float(cent[i] @ cent[j]) for j in range(a.k)} for i in range(a.k)}

    result = {
        "model": a.model, "layer": a.layer, "corpus": len(X), "neighbors": a.neighbors, "chords": len(C), "k": a.k,
        "cluster_sizes": sizes, "cluster_coherence": coh, "baseline_coherence": coh_r,
        "declared_frame_alignment": align, "best_discovered_axis": best,
        "discovered_axis_geometry": geo,
        "note": "discovered = spherical k-means of kNN chord directions; alignment is |cos| to declared frames",
    }
    (out / f"discovered_{a.model.split('/')[-1]}_L{a.layer}.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({k: result[k] for k in ("corpus", "chords", "k", "cluster_sizes",
                                             "cluster_coherence", "baseline_coherence")}, indent=2))
    print("declared-frame best |cos| to a discovered axis:")
    for name in frames:
        print(f"  {name:12s} best |cos| {max(align[name]):.2f} at ax{best[name]+1}")
    print("discovered-axis pairwise cosines (max off-diagonal):",
          max(abs(cent[i] @ cent[j]) for i in range(a.k) for j in range(a.k) if i != j))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
