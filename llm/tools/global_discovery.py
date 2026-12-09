#!/usr/bin/env python3
"""Global discovery: is the style basis in the space's dominant structure?

Local chord clustering was no better than random. This tests global methods:

  - PCA of the corpus: how much of each declared frame lies in the top-K
    variance subspace (capture) and the best |cos| with a PC;
  - k-means centroid scatter (between-cluster PCA): capture and best |cos|;
  - global chord clustering (chords between points in different clusters):
    coherence vs shuffled, best |cos| with a frame;
  - contrastive PCA (target = the frame pairs, background = the corpus): does a
    contrastive method recover the frames?

"Capture" = ||P_K v|| / ||v||, the fraction of a declared frame inside the
method's top-K subspace.

    python llm/tools/global_discovery.py --layer 14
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


def kmeans(X, K, iters=30, seed=0):
    rng = np.random.default_rng(seed)
    cent = X[rng.choice(len(X), K, replace=False)].copy()
    for _ in range(iters):
        d = np.sum(X ** 2, 1)[:, None] - 2 * X @ cent.T + np.sum(cent ** 2, 1)[None, :]
        assign = np.argmin(d, axis=1)
        for k in range(K):
            m = assign == k
            if m.sum():
                cent[k] = X[m].mean(0)
    return cent, assign


def spherical_kmeans(C, K, iters=60, seed=0):
    rng = np.random.default_rng(seed)
    cent = np.array([unit(c) for c in C[rng.choice(len(C), K, replace=False)]])
    for _ in range(iters):
        assign = np.argmax(C @ cent.T, axis=1)
        cent = np.array([unit(C[assign == k].mean(0)) if (assign == k).sum() else C[rng.integers(len(C))]
                         for k in range(K)])
    return cent, assign


def capture(v, dirs):
    return float(np.linalg.norm(dirs @ v) / (np.linalg.norm(v) + 1e-30))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--layer", type=int, default=14)
    ap.add_argument("--n", type=int, default=2500)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(REPO / "target" / "global-discovery"))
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
    Xc = X - X.mean(0)

    mp = json.loads((REPO / "demos/geometric-downcast/frames/minimal_pairs.json").read_text())
    style_texts = json.loads((REPO / "demos/geometric-downcast/style/texts.json").read_text())
    v1 = fb.sentence_pairs(style_texts)
    intensity = ([(f"I am {STRONG_POS[i % 6]} that {b}.", f"I am {MILD_POS[i % 6]} that {b}.")
                  for i, b in enumerate(fb.BASES)] +
                 [(f"I am {STRONG_NEG[i % 6]} that {b}.", f"I am {MILD_NEG[i % 6]} that {b}.")
                  for i, b in enumerate(fb.BASES)])
    frames = {"sentiment": mp["sentiment"], "formality": mp["formality"],
              "politeness": mp["politeness"], "certainty": [(f"It is certain that {b}.", f"It is possible that {b}.") for b in fb.BASES],
              "tense": v1["tense"], "number": v1["number"], "intensity": intensity,
              "negation": [(f"{b}.", f"It is not true that {b}.") for b in fb.BASES]}
    fd = {}
    for name, ps in frames.items():
        flat = [t for p in ps for t in p]
        H = embed(flat)
        fd[name] = unit((H[0::2] - H[1::2]).mean(0))

    # PCA
    _, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    K = a.k
    pca = {n: {"capture": capture(fd[n], Vt[:K]), "best_cos": float(max(abs(Vt[k] @ fd[n]) for k in range(K)))}
           for n in frames}

    # k-means centroid scatter
    cent, assign = kmeans(Xc, 16)
    Cc = cent - cent.mean(0)
    _, Sc, Vc = np.linalg.svd(Cc, full_matrices=False)
    km = {n: {"capture": capture(fd[n], Vc[:K]), "best_cos": float(max(abs(Vc[k] @ fd[n]) for k in range(K)))}
          for n in frames}

    # global chords: between points in different clusters
    rng = np.random.default_rng(0)
    chords = []
    for _ in range(4000):
        i, j = rng.integers(0, len(X), 2)
        if assign[i] != assign[j]:
            d = X[j] - X[i]
            if np.linalg.norm(d) > 1e-9:
                chords.append(unit(d))
    C = np.array(chords)
    cent_c, asg = spherical_kmeans(C, K)
    coh = float(np.mean([cent_c[x_] @ c for c, x_ in zip(C, asg)]))
    Crand = C[np.random.default_rng(1).permutation(len(C))]
    cent_r, asg_r = spherical_kmeans(Crand, K, seed=2)
    coh_r = float(np.mean([cent_r[x_] @ c for c, x_ in zip(Crand, asg_r)]))
    gc = {n: float(max(abs(cent_c[k] @ fd[n]) for k in range(K))) for n in frames}

    # contrastive PCA: target = frame pairs, background = corpus
    target = np.vstack([embed([t for p in frames[n] for t in p]) for n in frames])
    Xt = target - target.mean(0)
    Ct = Xt.T @ Xt / len(Xt)
    Cb = Xc.T @ Xc / len(Xc)
    alpha = 1.0
    Ccov = Ct - alpha * Cb
    evals, evecs = np.linalg.eigh(Ccov)
    order = np.argsort(evals)[::-1]
    Vcp = evecs[:, order[:K]].T
    cpca = {n: {"capture": capture(fd[n], Vcp), "best_cos": float(max(abs(Vcp[k] @ fd[n]) for k in range(K)))}
            for n in frames}

    result = {
        "model": a.model, "layer": a.layer, "corpus": len(X), "k": K,
        "pca": pca, "kmeans_scatter": km,
        "global_chord": {"coherence": coh, "baseline_coherence": coh_r, "best_cos": gc},
        "contrastive_pca": cpca,
        "note": "capture = ||P_K v||/||v||; best_cos = max |axis . frame|",
    }
    (out / f"global_{a.model.split('/')[-1]}_L{a.layer}.json").write_text(json.dumps(result, indent=2))
    print("frame        PCAcap PCAcos | KMc cap KMc cos | cPCAcap cPCAcos | chord cos")
    for n in frames:
        print(f"{n:11s} {pca[n]['capture']:.2f} {pca[n]['best_cos']:.2f}   | "
              f"{km[n]['capture']:.2f} {km[n]['best_cos']:.2f}     | "
              f"{cpca[n]['capture']:.2f} {cpca[n]['best_cos']:.2f}    | {gc[n]:.2f}")
    print(f"global chord coherence {coh:.3f} baseline {coh_r:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
