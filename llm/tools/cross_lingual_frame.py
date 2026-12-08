#!/usr/bin/env python3
"""Cross-lingual frame: one EN->ZH map on the word pairs, and the rank at which
each word axis survives the golden-Hadamard projection.

- Ridge map EN->ZH fitted on 75% of the paired words; held-out top-1 over the
  held-out ZH candidates, vs the no-map cosine baseline (chance = 1/n).
- Per-axis projection: project the word embeddings with the golden Hadamard at
  r in {64..2048}, ridge-classify pos vs neg on train, test held-out; report the
  smallest r whose accuracy >= 0.90 (per axis).

Measurement, held-out; thresholds declared (T0=0.90 for the probe, the map is
reported against its baseline and chance).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import seedless_projection as sp
from frame_battery import WORD_AXES

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
T0 = 0.90


def ridge_fit(X, y, lam=1e-2):
    Xc = X - X.mean(axis=0)
    A = Xc.T @ Xc + lam * np.eye(Xc.shape[1])
    return np.linalg.solve(A, Xc.T @ y), X.mean(axis=0)


def acc(X, y, w, mu):
    return float(np.mean(np.sign((X - mu) @ w) == y))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(REPO / "target" / "frame-v2"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(a.device).eval()
    W_E = model.model.embed_tokens.weight.detach().float().cpu().numpy().astype(np.float64)
    d = W_E.shape[1]

    def wv(w):
        ids = np.asarray(tok(w, add_special_tokens=False)["input_ids"], dtype=np.int64).reshape(-1)
        if ids.size == 0:
            raise ValueError(f"tokenizer produced no ids for {w!r}")
        return W_E[ids].mean(axis=0)

    # EN->ZH paired words (axes present in both languages). Each axis entry is a
    # (positive, negative) pair, so map the same side across languages.
    pairs = []
    for axis in ("gender", "size", "sentiment"):
        en, zh = "en_" + axis, "zh_" + axis
        n = min(len(WORD_AXES[en]), len(WORD_AXES[zh]))
        for i in range(n):
            (en_pos, en_neg), (zh_pos, zh_neg) = WORD_AXES[en][i], WORD_AXES[zh][i]
            pairs.append((en_pos, zh_pos))
            pairs.append((en_neg, zh_neg))
    ntr = max(1, int(round(0.75 * len(pairs))))
    tr, te = pairs[:ntr], pairs[ntr:]

    X = np.array([wv(e) for e, _ in tr])
    Y = np.array([wv(z) for _, z in tr])
    emu, zmu = X.mean(axis=0), Y.mean(axis=0)
    Xc, Yc = X - emu, Y - zmu
    lam = 1e-1 * np.trace(Xc.T @ Xc) / d
    Wmap = np.linalg.solve(Xc.T @ Xc + lam * np.eye(d), Xc.T @ Yc)
    # Orthogonal Procrustes alternative: R = U Vt from the SVD of Xc.T @ Yc.
    M = Xc.T @ Yc
    U, _, Vt = np.linalg.svd(M, full_matrices=False)
    R = U @ Vt

    def rank_acc(Xq, Yq, W, Xmu, Ymu):
        cand = [z for _, z in Yq]
        cand_emb = np.array([wv(z) for z in cand])
        hits = 0
        for (e, z) in Xq:
            x = wv(e)
            mapped = (x - Xmu) @ W + Ymu
            sims = cand_emb @ mapped / (np.linalg.norm(cand_emb, axis=1) * np.linalg.norm(mapped) + 1e-30)
            hits += int(np.argmax(sims) == cand.index(z))
        return hits / max(1, len(Xq))

    cand = [z for _, z in te]
    cand_emb = np.array([wv(z) for z in cand])
    hits_map = hits_base = 0
    for (e, _), z in zip(te, cand):
        x = wv(e)
        mapped = (x - emu) @ Wmap + zmu
        sims = cand_emb @ mapped / (np.linalg.norm(cand_emb, axis=1) * np.linalg.norm(mapped) + 1e-30)
        hits_map += int(np.argmax(sims) == cand.index(z))
        sims0 = cand_emb @ x / (np.linalg.norm(cand_emb, axis=1) * np.linalg.norm(x) + 1e-30)
        hits_base += int(np.argmax(sims0) == cand.index(z))
    nte = len(te)
    map_acc, base_acc = hits_map / nte, hits_base / nte

    # Frame-level rotation test: map each EN axis direction with the word map and
    # ask whether it lands closer to the ZH axis than the raw EN axis does.
    def axis_dir(ps):
        return np.mean([wv(p) - wv(q) for p, q in ps], axis=0)

    def cos(a, b):
        return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))

    frames = {}
    for axis in ("gender", "size", "sentiment"):
        d_en = axis_dir(WORD_AXES["en_" + axis])
        d_zh = axis_dir(WORD_AXES["zh_" + axis])
        raw = cos(d_en, d_zh)
        mapped_df = (d_en - emu) @ Wmap
        mapped_r = d_en @ R
        frames[axis] = {
            "cos_raw": raw,
            "cos_ridge_map": cos(mapped_df, d_zh),
            "cos_procrustes": cos(mapped_r, d_zh),
        }

    procrustes_top1 = rank_acc(te, te, R, np.zeros(d), np.zeros(d))
    ridge_train_top1 = rank_acc(tr, tr, Wmap, emu, zmu)

    # Per-axis projection rank, leave-one-pair-out (each fold holds out one
    # (pos, neg) pair, so 2n predictions and a stable held-out estimate).
    ranks = [64, 128, 256, 512, 768, 1024, 1536, 2048]
    axis_rows = {}
    for name, ps in WORD_AXES.items():
        n = len(ps)
        vals = []
        for r in ranks:
            Pmat = sp.projection(d, r, "hadamard", "golden")
            P = np.array([wv(p) @ Pmat.T for p, _ in ps])
            N = np.array([wv(q) @ Pmat.T for _, q in ps])
            hits = 0
            for i in range(n):
                mask = np.ones(n, dtype=bool)
                mask[i] = False
                Xtr = np.vstack([P[mask], N[mask]])
                ytr = np.array([1.0] * mask.sum() + [-1.0] * mask.sum())
                w, mu = ridge_fit(Xtr, ytr)
                hits += int(np.sign((P[i] - mu) @ w) == 1.0)
                hits += int(np.sign((N[i] - mu) @ w) == -1.0)
            vals.append(hits / (2 * n))
        first = next((r for r, v in zip(ranks, vals) if v >= T0), None)
        axis_rows[name] = {"pairs": n, "loo_acc_by_rank": dict(zip(ranks, vals)),
                           "first_r_ge_0.9": first}

    result = {
        "model": MODEL,
        "en_zh_pairs": len(pairs),
        "train": ntr,
        "test": nte,
        "map_top1": map_acc,
        "baseline_top1": base_acc,
        "procrustes_top1": procrustes_top1,
        "ridge_train_top1": ridge_train_top1,
        "chance": 1.0 / nte,
        "axes": axis_rows,
        "frame_rotation": frames,
        "note": "measurement; the map is a held-out n-way translation, the axes are 2-way probes",
    }
    (out / "cross_lingual.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({k: result[k] for k in ("en_zh_pairs", "train", "test", "map_top1",
                                             "baseline_top1", "procrustes_top1",
                                             "ridge_train_top1", "chance")}, indent=2))
    print("frame rotation (cos to ZH axis):")
    for axis, row in frames.items():
        print(f"  {axis:10s} raw={row['cos_raw']:.3f} ridge={row['cos_ridge_map']:.3f} "
              f"procrustes={row['cos_procrustes']:.3f}")
    for name, row in axis_rows.items():
        print(f"{name:14s} pairs={row['pairs']:2d} first_r>=0.9={row['first_r_ge_0.9']} "
              f"loo_acc={row['loo_acc_by_rank']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
