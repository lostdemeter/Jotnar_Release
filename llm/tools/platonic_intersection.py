#!/usr/bin/env python3
"""Platonic intersection control: is the intersection concept the same on two axes?

At the word level the prior work found ideals at intersections of dimensions.
This tests the operationally clean version:

    a (base) --gender--> b (female)      a --age--> c (young)
    a --gender + age--> d (both)         and b --age--> d, c --gender--> d

If d is "the same on two axes", it is reachable from a by either order and is
the top-1 retrieval of a + u_gender + u_age.

Quadruples: (man, woman, boy, girl), (king, queen, prince, princess),
(man, woman, king, queen) [gender x royalty], (dog, cat, puppy, kitten)
[species x age].

    python llm/tools/platonic_intersection.py --out target/platonic
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"

QUADS = [
    ("gender x age", "man", "woman", "boy", "girl"),
    ("gender x age (royal)", "king", "queen", "prince", "princess"),
    ("gender x royalty", "man", "woman", "king", "queen"),
    ("species x age", "dog", "cat", "puppy", "kitten"),
]


def unit(v):
    return v / (np.linalg.norm(v) + 1e-30)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(REPO / "target" / "platonic"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(a.device).eval()
    W = model.model.embed_tokens.weight.detach().float().cpu().numpy().astype(np.float64)
    Wn = np.array([unit(v) for v in W], dtype=np.float64)

    def emb(word):
        for pre in (" ", ""):
            ids = tok(pre + word, add_special_tokens=False)["input_ids"]
            if len(ids) == 1:
                return W[ids[0]].copy(), ids[0]
        # multi-token fallback: mean
        ids = tok(word, add_special_tokens=False)["input_ids"]
        return W[ids].mean(0), ids[0] if ids else -1

    def topk(pred, exclude_ids, k=5):
        p = unit(pred)
        sims = Wn @ p
        for e in exclude_ids:
            if e >= 0:
                sims[e] = -1e9
        order = np.argsort(sims)[::-1][:k]
        return [(tok.decode([int(i)]).strip(), float(sims[i])) for i in order]

    def acc(pred, target, exclude):
        return topk(pred, exclude, 1)[0][0].lower() == target.lower()

    def search(axis_pred, target_word, exclude, lo=0.0, hi=3.0, n=61):
        for s in np.linspace(lo, hi, n):
            if acc(axis_pred(s), target_word, exclude):
                return float(s), True, s
        return float(hi), False, None

    report = {"model": MODEL, "quads": {}}
    for name, wa, wb, wc, wd in QUADS:
        ea, ia = emb(wa); eb, ib = emb(wb); ec, ic = emb(wc); ed, id_ = emb(wd)
        # axes: gender (a->b, c->d), second (a->c, b->d)
        u_g = unit(((eb - ea) + (ed - ec)) / 2)
        u_s = unit(((ec - ea) + (ed - eb)) / 2)

        s_g, ok_g, _ = search(lambda s: ea + s * u_g, wb, [ia])
        s_s, ok_s, _ = search(lambda s: ea + s * u_s, wc, [ia])

        # joint search: find s1,s2 giving d as top-1
        found = None
        for s1 in np.linspace(0.0, 3.0, 31):
            for s2 in np.linspace(0.0, 3.0, 31):
                if acc(ea + s1 * u_g + s2 * u_s, wd, [ia]):
                    found = (float(s1), float(s2)); break
            if found: break
        # order tests at the found scales (or the single-axis scales)
        s1, s2 = found if found else (s_g if ok_g else 1.0, s_s if ok_s else 1.0)
        order1 = topk(ea + s1 * u_g + s2 * u_s, [ia], 5)
        # apply gender then second (same linear sum; report the intermediate target)
        report["quads"][name] = {
            "words": [wa, wb, wc, wd],
            "axis_gender": {"scale": s_g, "retrieves_female_top1": ok_g,
                            "top1": topk(ea + s_g * u_g, [ia], 1)[0][0]},
            "axis_second": {"scale": s_s, "retrieves_young_top1": ok_s,
                            "top1": topk(ea + s_s * u_s, [ia], 1)[0][0]},
            "joint": {"scales": [s1, s2], "found_intersection_top1": found is not None,
                      "top5": order1},
            "same_on_two_axes": {
                "female_plus_second_axis_top1": topk(eb + s_s * u_s, [ib], 1)[0][0],
                "young_plus_gender_axis_top1": topk(ec + s_g * u_g, [ic], 1)[0][0],
            },
        }

    (out / "platonic_intersection.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
