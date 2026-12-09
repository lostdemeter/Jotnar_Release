#!/usr/bin/env python3
"""Second nested level (intensity) + forward navigation.

Level 1 was: within-topic sentiment ⊂ global sentiment.
Level 2 test: is there an *intensity* ideal (strong vs mild) that is shared across
topics, and does the within-topic polarity residual align with it?

Forward navigation: start from the global mean, add a topic axis and a polarity
axis, and check that the nearest (topic, polarity) cell is the intended one.

    python llm/tools/nested_level2.py --layer 14 --out target/nested2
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
import frame_battery as fb

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
STRONG_POS = ["delighted", "thrilled", "elated", "ecstatic", "overjoyed", "exultant"]
STRONG_NEG = ["devastated", "furious", "dismayed", "miserable", "heartbroken", "enraged"]
STRONG_NEG[0] = "devastated"
MILD_POS = ["pleased", "content", "glad", "satisfied", "fine", "okay"]
MILD_NEG = ["upset", "disappointed", "sad", "annoyed", "concerned", "unhappy"]


def unit(v):
    return v / (np.linalg.norm(v) + 1e-30)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--layer", type=int, default=14)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(REPO / "target" / "nested2"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    L = a.layer

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(a.device).eval()

    def embed(texts):
        H = np.zeros((len(texts), model.config.hidden_size), dtype=np.float64)
        with torch.no_grad():
            for i in range(0, len(texts), 16):
                chunk = texts[i:i + 16]
                enc = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=128).to(a.device)
                hs = model(**enc, output_hidden_states=True).hidden_states[L].float()
                m = enc["attention_mask"].float(); m[:, 0] = 0.0; m[:, -1] = 0.0
                H[i:i + len(chunk)] = ((hs * m.unsqueeze(-1)).sum(1) / m.sum(1, keepdim=True).clamp(min=1)).cpu().numpy()
        return H

    topics = fb.BASES
    cells = {}  # topic -> {sp, sn, mp, mn}
    for b in topics:
        cells[b] = {
            "sp": [f"I am {w} that {b}." for w in STRONG_POS],
            "sn": [f"I am {w} that {b}." for w in STRONG_NEG],
            "mp": [f"I am {w} that {b}." for w in MILD_POS],
            "mn": [f"I am {w} that {b}." for w in MILD_NEG],
        }

    M = {}
    for b in topics:
        m = {}
        for k in ("sp", "sn", "mp", "mn"):
            m[k] = embed(cells[b][k]).mean(0)
        M[b] = m

    v_pol = {b: unit((M[b]["sp"] + M[b]["mp"]) - (M[b]["sn"] + M[b]["mn"])) for b in topics}
    v_int = {b: unit((M[b]["sp"] + M[b]["sn"]) - (M[b]["mp"] + M[b]["mn"])) for b in topics}
    g_pol = unit(np.mean(list(v_pol.values()), axis=0))
    g_int = unit(np.mean(list(v_int.values()), axis=0))
    cos_pol = {b: float(v_pol[b] @ g_pol) for b in topics}
    cos_int = {b: float(v_int[b] @ g_int) for b in topics}
    resid = {b: unit(v_pol[b] - (v_pol[b] @ g_pol) * g_pol) for b in topics}
    cos_resid_int = {b: float(resid[b] @ v_int[b]) for b in topics}

    def int_transfer(src):
        d = []
        for o in topics:
            if o == src:
                continue
            d.append(v_int[src] @ (M[o]["sp"] - M[o]["mp"]) > 0)
            d.append(v_int[src] @ (M[o]["sn"] - M[o]["mn"]) > 0)
        return float(np.mean(d))

    int_trans = {b: int_transfer(b) for b in topics}

    # forward navigation: global mean + topic + polarity + intensity -> cell
    grand = np.mean([M[b][k] for b in topics for k in ("sp", "sn", "mp", "mn")], axis=0)
    u_topic = {b: unit((M[b]["sp"] + M[b]["sn"] + M[b]["mp"] + M[b]["mn"]) / 4 - grand) for b in topics}
    cell_names = [(b, k) for b in topics for k in ("sp", "sn", "mp", "mn")]
    cell_reps = np.stack([M[b][k] for b, k in cell_names])
    cell_reps_u = np.array([unit(x) for x in cell_reps])

    def navigate(alpha, beta, gamma, rng, random_axes=False):
        hits = 0
        for b in topics:
            for k in ("sp", "sn", "mp", "mn"):
                sign_pol = +1 if k in ("sp", "mp") else -1
                sign_int = +1 if k in ("sp", "sn") else -1
                if random_axes:
                    ut = unit(rng.standard_normal(grand.shape[0]))
                    gp = unit(rng.standard_normal(grand.shape[0]))
                    gi = unit(rng.standard_normal(grand.shape[0]))
                else:
                    ut, gp, gi = u_topic[b], g_pol, g_int
                pred = unit(grand + alpha * ut + sign_pol * beta * gp + sign_int * gamma * gi)
                sims = cell_reps_u @ pred
                j = int(np.argmax(sims))
                hits += int(cell_names[j] == (b, k))
        return hits / (len(topics) * 4)

    rng = np.random.default_rng(0)
    grid, rand_grid = {}, {}
    for alpha in (1.0, 2.0, 4.0):
        for beta in (1.0, 2.0, 4.0):
            for gamma in (0.0, 1.0, 2.0, 4.0):
                key = f"a{alpha}_b{beta}_g{gamma}"
                grid[key] = navigate(alpha, beta, gamma, rng)
                rand_grid[key] = navigate(alpha, beta, gamma, rng, random_axes=True)

    result = {
        "model": MODEL, "layer": L, "topics": len(topics),
        "level2": {
            "mean_cos_pol_to_global": float(np.mean(list(cos_pol.values()))),
            "mean_cos_int_to_global": float(np.mean(list(cos_int.values()))),
            "cos_global_pol_int": float(g_pol @ g_int),
            "mean_cos_pol_resid_to_int": float(np.mean(list(cos_resid_int.values()))),
            "mean_intensity_transfer": float(np.mean(list(int_trans.values()))),
            "min_intensity_transfer": float(np.min(list(int_trans.values()))),
        },
        "forward_navigation": {"grid": grid, "random_grid": rand_grid,
                               "best": max(grid, key=grid.get), "best_acc": max(grid.values()),
                               "best_random": max(rand_grid.values())},
        "note": "level-2 nesting (intensity) + forward navigation; measurement",
    }
    (out / f"nested2_L{L}.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
