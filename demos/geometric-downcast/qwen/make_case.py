#!/usr/bin/env python3
"""Derive a real Qwen2.5-1.5B case and choose its seedless-projection rank.

    python demos/geometric-downcast/qwen/make_case.py          # capture + sweep
    python demos/geometric-downcast/qwen/make_case.py --from-cache  # payload only

Loads the model on a GPU (or CPU), captures 16 real last-token activations at
layer 14 (d=256 slice) and layer 14's `q_proj` weight slice, then sweeps the
seedless-projection rank. For each r it measures:

* the JL distortion of pairwise distances (mean / p99 / max) and 1-NN
  preservation, and
* the consumer's margin: the median relative gap between each point's nearest
  and second-nearest neighbour in the full space.

The rank is the smallest r whose **p99 distortion** is within that margin with
1-NN preserved. This
is a measurement, not a certificate: the tail and 1-NN columns are reported so
the caveat is visible. The weight-readout error is recorded separately; a fixed
weight is a different consumer (JL preserves distances, not an arbitrary map).

`--from-cache` rebuilds the payload at the chosen rank from the committed
activations/weights (needs `mpmath` for the Riemann zeros, not the model).

Files:
    case.asm            two-matmul pipeline at the chosen rank
    case.X.npy          the captured activations (16 x d)
    case.W.npy          the weight slice (d x p)
    case.reference.json table, choice, y_true, y_unfolded, fold_bound
And, under <repo>/target/qwen-case/:
    case.payload.json   X, R, W for jotnar
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "llm" / "tools"))
import seedless_projection as sp  # noqa: E402

BASIS = "hadamard"
KEY = "golden"

MODEL = "Qwen/Qwen2.5-1.5B"
PROMPTS = [
    "Write a sentence about photosynthesis.",
    "Explain why the sky is blue.",
    "What is the capital of France?",
    "Describe a cat in one sentence.",
    "How do volcanoes erupt?",
    "What is 17 times 24?",
    "Tell me a short joke about computers.",
    "Why does ice float on water?",
    "Summarize the plot of Hamlet.",
    "What causes thunder?",
    "Name three primary colors.",
    "How does a vaccine work?",
    "Describe the taste of coffee.",
    "What is the Pythagorean theorem?",
    "Why do leaves change color in autumn?",
    "What is a black hole?",
]

try:
    import torch

    DEFAULT_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
except ImportError:  # pragma: no cover
    DEFAULT_DEVICE = "cpu"


def capture(device: str, d: int, p: int, layer: int):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=dtype)
    model.to(device).eval()
    xs = []
    with torch.no_grad():
        for prompt in PROMPTS:
            ids = tok(prompt, return_tensors="pt").input_ids.to(device)
            hs = model(ids, output_hidden_states=True).hidden_states
            xs.append(hs[layer][0, -1, :d].float().cpu().numpy().astype(np.float64))
        w = model.model.layers[layer].self_attn.q_proj.weight.detach().float().cpu().numpy()
    return np.asarray(xs), w[:p, :d].T.astype(np.float64)


def distances(X: np.ndarray) -> np.ndarray:
    sq = np.sum(X * X, axis=1)
    d2 = sq[:, None] + sq[None, :] - 2.0 * (X @ X.T)
    return np.maximum(d2, 0.0)


def sweep(X: np.ndarray, W_full: np.ndarray, ranks: list[int]) -> tuple[list[dict], float]:
    d = X.shape[1]
    D0 = distances(X)
    iu = np.triu_indices(len(X), 1)
    d0 = D0[iu]
    np.fill_diagonal(D0, np.inf)
    ordered = np.sort(D0, axis=1)
    margin = (ordered[:, 1] - ordered[:, 0]) / ordered[:, 0]
    median_margin = float(np.median(margin))
    y_true = X @ W_full
    rows = []
    # The hadamard basis pads to the next power of two, so a rank up to that
    # padded dimension is valid (r=n2 is the exact isometry).
    limit = sp._next_pow2(d) if BASIS == "hadamard" else d
    for r in ranks:
        if r > limit:
            continue
        R = sp.projection(d, r, BASIS, KEY).T
        P = X @ R
        D1 = distances(P)
        dev = np.abs(D1[iu] / d0 - 1.0)
        np.fill_diagonal(D1, np.inf)
        nn = float(np.mean(np.argmin(D0, axis=1) == np.argmin(D1, axis=1)))
        W = R.T @ W_full
        y = P @ W
        rel = float(np.linalg.norm(y - y_true) / max(np.linalg.norm(y_true), 1e-30))
        rows.append({
            "r": r,
            "mean_distortion": float(dev.mean()),
            "p99_distortion": float(np.percentile(dev, 99)),
            "max_distortion": float(dev.max()),
            "nn_preserved": nn,
            "weight_rel_err": rel,
            "meets_mean": bool(float(dev.mean()) <= median_margin),
            "meets_p99": bool(float(np.percentile(dev, 99)) <= median_margin),
            "meets_strict": bool(
                float(np.percentile(dev, 99)) <= median_margin and nn == 1.0
            ),
        })
    return rows, median_margin


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", default=DEFAULT_DEVICE)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--p", type=int, default=64)
    ap.add_argument("--layer", type=int, default=14)
    ap.add_argument("--ranks", default="16,32,64,96,128,160,176,192,224,256")
    ap.add_argument("--from-cache", action="store_true")
    a = ap.parse_args()

    out = REPO / "target" / "qwen-case"
    out.mkdir(parents=True, exist_ok=True)

    if a.from_cache:
        X = np.load(HERE / "case.X.npy")
        W_full = np.load(HERE / "case.W.npy")
        ref = json.loads((HERE / "case.reference.json").read_text())
        r = int(ref["chosen_rank"])
        d, p = X.shape[1], W_full.shape[1]
    else:
        X, W_full = capture(a.device, a.d, a.p, a.layer)
        d, p = X.shape[1], W_full.shape[1]
        ranks = [int(v) for v in a.ranks.split(",")]
        rows, median_margin = sweep(X, W_full, ranks)
        criterion = "smallest r with p99 distortion <= median NN margin and 1-NN preserved"
        chosen = next((row["r"] for row in rows if row["meets_strict"]), None)
        if chosen is None:
            criterion = "smallest r with p99 distortion <= median NN margin"
            chosen = next((row["r"] for row in rows if row["meets_p99"]), None)
        if chosen is None:
            criterion = "smallest r with mean distortion <= median NN margin"
            chosen = next((row["r"] for row in rows if row["meets_mean"]), None)
        if chosen is None:
            criterion = "no rank met the margin; largest r"
            chosen = max(row["r"] for row in rows)
            print(
                f"warning: no rank met the margin {median_margin:.3f}; using r={chosen}",
                file=sys.stderr,
            )
        r = chosen
        np.save(HERE / "case.X.npy", X)
        np.save(HERE / "case.W.npy", W_full)

        R = sp.projection(d, r, BASIS, KEY).T
        W = R.T @ W_full
        y_unfolded = (X @ R) @ W
        y_true = X @ W_full
        gap = float(np.sort(y_true[0])[-1] - np.sort(y_true[0])[-2])
        reference = {
            "model": MODEL,
            "layer": a.layer,
            "prompts": len(PROMPTS),
            "d": d,
            "p": p,
            "basis": BASIS,
            "key": KEY,
            "ranks": rows,
            "median_nn_margin": median_margin,
            "chosen_rank": r,
            "criterion": criterion,
            "caveat": "the p99 and 1-NN columns are the tail; a fixed weight is a different consumer",
            "y_true": y_true[0].tolist(),
            "y_unfolded": y_unfolded[0].tolist(),
            "top1_gap": gap,
            "fold_bound": 1e-9 * max(1.0, float(np.max(np.abs(y_unfolded)))),
        }
        (HERE / "case.reference.json").write_text(json.dumps(reference, indent=2))
        (HERE / "case.asm").write_text(
            f"IN X AS F:1x{d}\n"
            f"IN R AS F:{d}x{r}\n"
            f"IN W AS F:{r}x{p}\n"
            "M = MATMUL(X, R)\n"
            "Y = MATMUL(M, W)\n"
        )
        print(f"d={d} p={p} median NN margin={median_margin:.3f}")
        for row in rows:
            print(
                f"  r={row['r']:4d} mean={row['mean_distortion']:.3f} "
                f"p99={row['p99_distortion']:.3f} nn={row['nn_preserved']:.2f} "
                f"weight_rel={row['weight_rel_err']:.2f} p99ok={row['meets_p99']} strict={row['meets_strict']}"
            )
        print(f"chosen r={r}")

    R = sp.projection(d, r, BASIS, KEY).T
    W = R.T @ W_full
    payload = {
        "streams": {
            "X": {"kind": "F", "shape": [1, d], "data": X[0].tolist()},
            "R": {"kind": "F", "shape": [d, r], "data": R.reshape(-1).tolist()},
            "W": {"kind": "F", "shape": [r, p], "data": W.reshape(-1).tolist()},
        }
    }
    (out / "case.payload.json").write_text(json.dumps(payload, separators=(",", ":")))
    print(f"wrote {out / 'case.payload.json'} (r={r})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
