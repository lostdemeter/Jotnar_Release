#!/usr/bin/env python3
"""Unsupervised contrast: is the style basis the within-topic variation?

No hand-written pairs. Cluster the corpus (k-means = topics), then compare two
covariances:

  - between-cluster: topic / dominant variance;
  - within-cluster: the residual after removing the topic means.

If the style frames are the within-topic residual, the within-cluster subspace
should capture them and the between-cluster subspace should not.

Also clusters the local within-cluster PCA directions and compares them to the
declared frames.

    python llm/tools/unsup_contrast.py --layer 14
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


def capture(v, dirs):
    return float(np.linalg.norm(dirs @ v) / (np.linalg.norm(v) + 1e-30))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--layer", type=int, default=14)
    ap.add_argument("--n", type=int, default=2500)
    ap.add_argument("--clusters", type=int, default=16)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(REPO / "target" / "unsup-contrast"))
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
    cent, assign = kmeans(Xc, a.clusters)

    # between-cluster covariance
    Cb = np.zeros((X.shape[1], X.shape[1]))
    Cw = np.zeros_like(Cb)
    local_dirs = []
    for c in range(a.clusters):
        m = assign == c
        if m.sum() == 0:
            continue
        Y = Xc[m] - Xc[m].mean(0)
        Cw += Y.T @ Y
        Cb += m.sum() * np.outer(cent[c], cent[c])
        if m.sum() >= 3:
            _, _, Vt = np.linalg.svd(Y, full_matrices=False)
            local_dirs.append(Vt[0])
            if len(Vt) > 1:
                local_dirs.append(Vt[1])
    Cw /= len(X); Cb /= len(X)

    ev_w, evec_w = np.linalg.eigh(Cw)
    Vw = evec_w[:, np.argsort(ev_w)[::-1][:a.k]].T
    ev_b, evec_b = np.linalg.eigh(Cb)
    Vb = evec_b[:, np.argsort(ev_b)[::-1][:a.k]].T

    # declared frames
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

    within = {n: {"capture": capture(fd[n], Vw), "best_cos": float(max(abs(Vw[k] @ fd[n]) for k in range(a.k)))}
              for n in frames}
    between = {n: {"capture": capture(fd[n], Vb), "best_cos": float(max(abs(Vb[k] @ fd[n]) for k in range(a.k)))}
               for n in frames}

    # local within-cluster directions vs frames
    D = np.array([unit(d) for d in local_dirs])
    local = {n: float(max(abs(D @ fd[n]))) for n in frames}

    result = {"model": a.model, "layer": a.layer, "corpus": len(X), "clusters": a.clusters, "k": a.k,
              "within_cluster": within, "between_cluster": between, "local_within_best_cos": local,
              "note": "within vs between cluster covariance; does the residual recover the style frames?"}
    (out / f"unsup_contrast_{a.model.split('/')[-1]}_L{a.layer}.json").write_text(json.dumps(result, indent=2))
    print("frame        within cap/cos | between cap/cos | local |cos|")
    for n in frames:
        print(f"{n:11s} {within[n]['capture']:.2f}/{within[n]['best_cos']:.2f}      | "
              f"{between[n]['capture']:.2f}/{between[n]['best_cos']:.2f}       | {local[n]:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
