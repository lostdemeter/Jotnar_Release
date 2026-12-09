#!/usr/bin/env python3
"""Nested ideals and navigation.

Hypothesis: every within-topic ideal is contained in a larger ideal, and the
space is navigable by composing axes.

A. Nesting: a within-topic sentiment direction v_t decomposes as
       v_t = cos(v_t, v_global) * v_global + r_t
   If the residual r_t is still a sentiment direction (transfers to other
   topics) and is not the topic axis, the within-topic ideal is a nested
   sub-ideal, not noise.

B. Navigation: the parallelogram law. If style is the same across topics,
       (A,pos) - (A,neg) = (B,pos) - (B,neg)
   so (A,pos) + (B,neg) - (A,neg) should recover (B,pos). High cosine = additive
   navigation; low = the axes interact (curved navigation).

C. Modality: estimate an EN->code direction from paired descriptions/statements
   and test whether adding it moves a description representation to the matching
   code (nearest-neighbour), and vice versa.

    python llm/tools/nested_navigation.py --layer 14 --out target/nested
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
SENT_MARKERS = [("delighted", "devastated"), ("thrilled", "furious"),
                ("pleased", "upset"), ("glad", "sad"), ("happy", "miserable"),
                ("content", "disappointed"), ("elated", "dismayed"),
                ("satisfied", "annoyed")]
NL_CODE = [
    ("assign ten to x", "x = 10"),
    ("add x and y", "x + y"),
    ("subtract y from x", "x - y"),
    ("multiply x and y", "x * y"),
    ("divide x by y", "x / y"),
    ("print hello", "print('hello')"),
    ("print the value of x", "print(x)"),
    ("create a list of one two three", "[1, 2, 3]"),
    ("compare x and y", "x == y"),
    ("return x", "return x"),
    ("increment x", "x += 1"),
    ("call f with x", "f(x)"),
    ("set the name to alice", "name = 'alice'"),
    ("check if x is greater than y", "x > y"),
    ("make an empty dictionary", "{}"),
    ("append x to the list", "list.append(x)"),
]


def unit(v):
    return v / (np.linalg.norm(v) + 1e-30)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--layer", type=int, default=14)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(REPO / "target" / "nested"))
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

    # ---- A/B: within-topic sentiment --------------------------------------
    topics = fb.BASES
    pairs = {}
    for i, b in enumerate(topics):
        ps = [(f"I am {SENT_MARKERS[(i+j) % 8][0]} that {b}.",
               f"I am {SENT_MARKERS[(i+j) % 8][1]} that {b}.") for j in range(8)]
        pairs[b] = ps

    mean_pos, mean_neg, mean_t = {}, {}, {}
    for b, ps in pairs.items():
        flat = [t for p in ps for t in p]
        H = embed(flat)
        pos, neg = H[0::2], H[1::2]
        mean_pos[b] = pos.mean(0); mean_neg[b] = neg.mean(0)
        mean_t[b] = H.mean(0)

    grand = np.mean(list(mean_t.values()), axis=0)
    v_global = unit(np.mean([mean_pos[b] - mean_neg[b] for b in topics], axis=0))
    v_t = {b: unit(mean_pos[b] - mean_neg[b]) for b in topics}

    cos_global = {b: float(v_t[b] @ v_global) for b in topics}
    resid = {b: unit(v_t[b] - (v_t[b] @ v_global) * v_global) for b in topics}
    u_topic = {b: unit(mean_t[b] - grand) for b in topics}
    cos_resid_topic = {b: float(resid[b] @ u_topic[b]) for b in topics}

    # does the residual still transfer as sentiment to other topics?
    def resid_transfer(b):
        v = resid[b]
        return float(np.mean([v @ (mean_pos[o] - mean_neg[o]) > 0 for o in topics if o != b]))
    res_trans = {b: resid_transfer(b) for b in topics}

    # ---- B: parallelogram navigation (centered, with a random control) ----
    names = topics
    cells = np.stack([mean_pos[b] for b in names] + [mean_neg[b] for b in names])
    grand_c = cells.mean(0)

    def cz(x):
        return x - grand_c

    par, style_cos = [], []
    for i in range(len(names)):
        for j in range(len(names)):
            if i == j:
                continue
            A, B = names[i], names[j]
            pred = cz(mean_pos[A]) - cz(mean_neg[A]) + cz(mean_neg[B])
            par.append(float(unit(pred) @ unit(cz(mean_pos[B]))))
            style_cos.append(float(unit(mean_pos[A] - mean_neg[A]) @ unit(mean_pos[B] - mean_neg[B])))
    par_rand = []
    rng = np.random.default_rng(0)
    for _ in range(len(par)):
        i, j = rng.integers(0, len(names), 2)
        A, B = names[i], names[j]
        # random sign flips break the style relation while keeping the magnitudes
        pred = cz(mean_pos[A]) - rng.choice([-1, 1]) * cz(mean_neg[B])
        par_rand.append(float(unit(pred) @ unit(cz(mean_pos[B]))))

    # ---- C: EN <-> code direction -----------------------------------------
    nl = [p[0] for p in NL_CODE]
    code = [p[1] for p in NL_CODE]
    Hnl, Hcode = embed(nl), embed(code)
    code_dir = unit((Hcode - Hnl).mean(0))
    Hnl_u = np.array([unit(x) for x in Hnl])
    Hcode_u = np.array([unit(x) for x in Hcode])

    def translate_acc(src, tgt, direction, sign, alphas):
        out = {}
        for al in alphas:
            hits = 0
            for i in range(len(src)):
                pred = unit(src[i] + sign * al * direction)
                sims = tgt @ pred
                hits += int(np.argmax(sims) == i)
            out[str(al)] = hits / len(src)
        return out

    alphas = [0.25, 0.5, 1.0, 2.0, 4.0]
    nl_to_code = translate_acc(Hnl_u, Hcode_u, code_dir, +1, alphas)
    code_to_nl = translate_acc(Hcode_u, Hnl_u, code_dir, -1, alphas)
    rnd = unit(rng.standard_normal(code_dir.shape[0]))
    nl_to_code_rand = translate_acc(Hnl_u, Hcode_u, rnd, +1, alphas)
    # baseline: no direction
    base = {}
    for al in ["0.0"]:
        hits = sum(int(np.argmax(Hcode_u @ Hnl_u[i]) == i) for i in range(len(nl)))
        base[al] = hits / len(nl)

    result = {
        "model": MODEL, "layer": L, "topics": len(topics),
        "nesting": {
            "mean_cos_topic_to_global": float(np.mean(list(cos_global.values()))),
            "min_cos_topic_to_global": float(np.min(list(cos_global.values()))),
            "mean_cos_resid_to_topic": float(np.mean(list(cos_resid_topic.values()))),
            "mean_resid_sentiment_transfer": float(np.mean(list(res_trans.values()))),
            "min_resid_sentiment_transfer": float(np.min(list(res_trans.values()))),
        },
        "navigation": {
            "parallelogram_cos_mean": float(np.mean(par)),
            "parallelogram_cos_min": float(np.min(par)),
            "style_difference_cos_mean": float(np.mean(style_cos)),
            "random_parallelogram_cos_mean": float(np.mean(par_rand)),
        },
        "modality": {
            "pairs": len(NL_CODE),
            "baseline_nl_to_code": base,
            "nl_to_code_acc": nl_to_code,
            "code_to_nl_acc": code_to_nl,
            "nl_to_code_random": nl_to_code_rand,
        },
        "note": "nesting + parallelogram + a small EN/code direction; measurement",
    }
    (out / f"nested_L{L}.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
