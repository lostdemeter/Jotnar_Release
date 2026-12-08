#!/usr/bin/env python3
"""Select a subset of Riemann zeros for a sign projection (the GA/Bloom analogue).

    python llm/tools/zero_select.py --x acts.npy --r 176 --pool 512 \
        --key mix64 --out zeros.json

The zeros are a *selectable* family: a zero with gamma/(2*pi) near an integer is
near-constant on a key grid, and some pairs duplicate. `seedless_projection.py`
uses the first r by default (legacy). This tool searches for the subset that
fits a consumer:

  --fitness jl      minimise mean + 0.5*p99 distance distortion + (1 - 1-NN)
                    on the supplied activations.
  --fitness weight  minimise ||X R (R^T W) - X W|| / ||X W|| (needs --w).

The search is a small deterministic genetic algorithm (elitism, tournament
selection, uniform crossover, mutation). Its RNG is seeded from gamma_1, so the
selection is reproducible and seedless in the same sense as the projection. The
chosen subset is a *frame parameter*: record it with the basis.

Output: {zeros, fitness, criterion, history, report}.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import seedless_projection as sp


def evaluate(zeros, X, G, keys, r, W=None, fitness="jl"):
    R = np.where(
        np.mod(np.outer(G[np.array(zeros) - 1], keys) / (2 * np.pi), 1.0) < 0.5,
        1.0,
        -1.0,
    ) / np.sqrt(r)
    P = X @ R.T
    if fitness == "weight":
        y = P @ (R.T @ W)
        yt = X @ W
        rel = float(np.linalg.norm(y - yt) / max(np.linalg.norm(yt), 1e-30))
        return rel, {"weight_rel": rel}
    D0 = np.sum((X[:, None, :] - X[None, :, :]) ** 2, axis=-1)
    iu = np.triu_indices(len(X), 1)
    d0 = D0[iu]
    D1 = np.sum((P[:, None, :] - P[None, :, :]) ** 2, axis=-1)
    dev = np.abs(D1[iu] / d0 - 1.0)
    np.fill_diagonal(D0, np.inf)
    np.fill_diagonal(D1, np.inf)
    nn = float(np.mean(np.argmin(D0, axis=1) == np.argmin(D1, axis=1)))
    mean, p99 = float(dev.mean()), float(np.percentile(dev, 99))
    score = mean + 0.5 * p99 + (1.0 - nn)
    return score, {"mean": mean, "p99": p99, "nn": nn}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--x", required=True, help="activations .npy (n x d)")
    ap.add_argument("--w", help="weight .npy (d x p) for --fitness weight")
    ap.add_argument("--r", type=int, required=True)
    ap.add_argument("--pool", type=int, default=512, help="zeros to search (1..pool)")
    ap.add_argument("--key", choices=["linear", "mix64", "golden"], default="golden")
    ap.add_argument("--fitness", choices=["jl", "weight"], default="jl")
    ap.add_argument("--generations", type=int, default=12)
    ap.add_argument("--population", type=int, default=24)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    X = np.load(a.x).astype(np.float64)
    d = X.shape[1]
    if a.r > min(a.pool, d):
        raise SystemExit("zero_select: r must be <= min(pool, d)")
    W = np.load(a.w).astype(np.float64) if a.w else None
    if a.fitness == "weight" and W is None:
        raise SystemExit("zero_select: --fitness weight needs --w")

    G = sp.gammas(a.pool)
    keys = sp.key_grid(d, a.key)

    seed = sp.mix64(int(abs(G[0]) * 1e9)) & 0xFFFFFFFF
    rng = np.random.default_rng(seed)

    def rand_subset():
        return tuple(sorted(int(v) for v in rng.choice(a.pool, size=a.r, replace=False)))

    def stride_subset(k):
        z = list(range(1, a.pool + 1, k))[: a.r]
        return tuple(z) if len(z) == a.r else None

    pop = [tuple(range(1, a.r + 1))]
    for k in (2, 3):
        s = stride_subset(k)
        if s is not None and s not in pop:
            pop.append(s)
    while len(pop) < a.population:
        s = rand_subset()
        if s not in pop:
            pop.append(s)
    pop = pop[: a.population]

    history = []
    best = None
    for gen in range(a.generations):
        scored = []
        for z in pop:
            score, info = evaluate(z, X, G, keys, a.r, W, a.fitness)
            scored.append((score, z, info))
        scored.sort(key=lambda t: t[0])
        if best is None or scored[0][0] < best[0] - 1e-12:
            best = scored[0]
        history.append({"generation": gen + 1, "best": scored[0][0],
                        "info": scored[0][2]})
        elite = [z for _, z, _ in scored[: max(2, a.population // 6)]]
        next_pop = list(elite)

        def pick():
            k = 3
            cand = rng.choice(len(scored), size=k, replace=False)
            return min((scored[i] for i in cand), key=lambda t: t[0])[1]

        while len(next_pop) < a.population:
            p1, p2 = pick(), pick()
            union = sorted(set(p1) | set(p2))
            if len(union) < a.r:
                child = list(p1)
            else:
                child = list(rng.choice(union, size=a.r, replace=False))
            if rng.random() < 0.3:
                for _ in range(max(1, a.r // 20)):
                    child[int(rng.integers(0, a.r))] = int(rng.integers(1, a.pool + 1))
            s = tuple(sorted(set(int(v) for v in child)))
            if len(s) != a.r:
                continue
            if s not in next_pop:
                next_pop.append(s)
        pop = next_pop

    score, zeros, info = best
    R = np.where(
        np.mod(np.outer(G[np.array(zeros) - 1], keys) / (2 * np.pi), 1.0) < 0.5,
        1.0, -1.0,
    ) / np.sqrt(a.r)
    report = sp.basis_report(R)
    out = {
        "r": a.r,
        "pool": a.pool,
        "key": a.key,
        "fitness": a.fitness,
        "seed": seed,
        "best_score": score,
        "zeros": list(zeros),
        "report": info,
        "basis_check": report,
        "history": history,
    }
    text = json.dumps(out)
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=2))
        print(f"wrote {a.out}")
    else:
        print(text)
    print(json.dumps({k: out[k] for k in ("best_score", "report", "basis_check")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
