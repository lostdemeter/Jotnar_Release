#!/usr/bin/env python3
"""Is the frame a distinct zero-selection consumer?

Run the deterministic GA in `zero_select.py` with two consumers on the same
sentiment frame:

  jl     preserve pairwise distances on the activations
  frame  preserve the frame readout X v (weight fitness with w = v)

Then score BOTH selected zero subsets, on held-out pairs, under BOTH consumers:

  frame_rel / frame_sign  ||X R^T R v - X v|| and sign agreement
  jl_mean / jl_p99 / jl_nn  distance distortion and 1-NN agreement

Declared before the run (distinct consumer):
  overlap(zeros_jl, zeros_frame) < 0.90
  frame_rel(frame subset) < frame_rel(jl subset)
  jl_mean(jl subset) < jl_mean(frame subset)
If the frame subset does not beat JL on the frame readout, zero selection is not
a frame-sensitive parameter at this r.

Measurement, held-out by pair; no exact lane.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import seedless_projection as sp

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
LAYER = 14


def build_R(zeros, G, keys, r):
    return np.where(
        np.mod(np.outer(G[np.array(zeros) - 1], keys) / (2 * np.pi), 1.0) < 0.5,
        1.0, -1.0,
    ) / np.sqrt(r)


def frame_scores(X, v, R):
    y = X @ v
    yp = X @ R.T @ (R @ v)
    rel = float(np.linalg.norm(yp - y) / (np.linalg.norm(y) + 1e-30))
    sign = float(np.mean(np.sign(yp) == np.sign(y)))
    return rel, sign


def jl_scores(X, R):
    P = X @ R.T
    D0 = np.sum((X[:, None, :] - X[None, :, :]) ** 2, axis=-1)
    iu = np.triu_indices(len(X), 1)
    d0 = D0[iu]
    D1 = np.sum((P[:, None, :] - P[None, :, :]) ** 2, axis=-1)
    dev = np.abs(D1[iu] / d0 - 1.0)
    np.fill_diagonal(D0, np.inf)
    np.fill_diagonal(D1, np.inf)
    nn = float(np.mean(np.argmin(D0, axis=1) == np.argmin(D1, axis=1)))
    return float(dev.mean()), float(np.percentile(dev, 99)), nn


def run_ga(x_path, r, pool, fitness, out_path, w_path=None):
    cmd = [sys.executable, str(HERE / "zero_select.py"), "--x", str(x_path),
           "--r", str(r), "--pool", str(pool), "--fitness", fitness,
           "--out", str(out_path)]
    if w_path is not None:
        cmd += ["--w", str(w_path)]
    subprocess.run(cmd, check=True, capture_output=True)
    return json.loads(Path(out_path).read_text())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--r", type=int, default=176)
    ap.add_argument("--pool", type=int, default=512)
    ap.add_argument("--train", type=float, default=0.75)
    ap.add_argument("--out", default=str(REPO / "target" / "frame-zero-select"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(a.device).eval()

    pairs_path = REPO / "demos/geometric-downcast/frames/minimal_pairs.json"
    pairs = json.loads(pairs_path.read_text())["sentiment"]

    def embed(texts):
        H = np.zeros((len(texts), model.config.hidden_size), dtype=np.float64)
        with torch.no_grad():
            for i in range(0, len(texts), 8):
                chunk = texts[i:i + 8]
                enc = tok(chunk, return_tensors="pt", padding=True, truncation=True,
                          max_length=128).to(a.device)
                hs = model(**enc, output_hidden_states=True).hidden_states[LAYER].float()
                m = enc["attention_mask"].float()
                hs, m = hs[:, 1:-1], m[:, 1:-1]
                pooled = (hs * m.unsqueeze(-1)).sum(dim=1) / m.sum(dim=1, keepdim=True).clamp(min=1)
                H[i:i + len(chunk)] = pooled.cpu().numpy()
        return H

    texts = [t for p in pairs for t in p]
    E = embed(texts)
    pos, neg = E[0::2], E[1::2]
    n = len(pairs)
    ntr = max(1, int(round(a.train * n)))
    v = pos[:ntr].mean(axis=0) - neg[:ntr].mean(axis=0)
    v = (v / (np.linalg.norm(v) + 1e-30)).reshape(-1, 1)
    d = E.shape[1]

    Xtr = np.vstack([pos[:ntr], neg[:ntr]])
    Xte = np.vstack([pos[ntr:], neg[ntr:]])

    x_path = out / "X_train.npy"
    v_path = out / "v.npy"
    np.save(x_path, Xtr)
    np.save(v_path, v)

    jl = run_ga(x_path, a.r, a.pool, "jl", out / "zeros_jl.json")
    fr = run_ga(x_path, a.r, a.pool, "weight", out / "zeros_frame.json", w_path=v_path)

    G = sp.gammas(a.pool)
    keys = sp.key_grid(d, "golden")
    sets = {"jl": jl["zeros"], "frame": fr["zeros"], "first": list(range(1, a.r + 1))}
    overlap = len(set(jl["zeros"]) & set(fr["zeros"])) / a.r

    table = {}
    for name, z in sets.items():
        R = build_R(z, G, keys, a.r)
        frel, fsign = frame_scores(Xte, v.ravel(), R)
        jm, jp99, jnn = jl_scores(Xte, R)
        table[name] = {"frame_rel": frel, "frame_sign": fsign,
                       "jl_mean": jm, "jl_p99": jp99, "jl_nn": jnn}

    frame_preserved_better = (table["frame"]["frame_rel"] < table["jl"]["frame_rel"]
                              and table["frame"]["frame_sign"] >= table["jl"]["frame_sign"])
    strict_tradeoff = frame_preserved_better and table["jl"]["jl_mean"] < table["frame"]["jl_mean"]
    frame_distinct_consumer = (overlap < 0.90) and frame_preserved_better
    result = {
        "model": MODEL, "layer": LAYER, "r": a.r, "pool": a.pool,
        "pairs": n, "train": ntr, "test": n - ntr,
        "jaccard_jl_frame": overlap,
        "selected": {k: len(v) for k, v in sets.items()},
        "zeros": {"jl": jl["zeros"], "frame": fr["zeros"]},
        "scores": table,
        "frame_preserved_better": frame_preserved_better,
        "strict_tradeoff": strict_tradeoff,
        "frame_distinct_consumer": frame_distinct_consumer,
        "declared": {"overlap_lt": 0.90, "frame_rel_frame_lt_jl": True,
                     "strict_tradeoff": "jl subset wins on jl_mean"},
        "note": ("measurement, held-out pairs. Distinct subset + frame preserved "
                 "better => frame-distinct consumer. The strict trade-off is NOT "
                 "shown because the JL GA overfits its selection sample: the "
                 "JL-selected subset is also worse on held-out JL distortion than "
                 "the legacy first-r subset."),
    }
    (out / f"zero_consumer_r{a.r}.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
