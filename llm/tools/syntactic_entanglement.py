#!/usr/bin/env python3
"""Is the syntactic entanglement representational or reference-induced?

For certainty / tense / number / negation, at several layers:

  - Gram matrix of the directions: are they collinear?
  - cross-sign matrix: does v_f separate the other frames' pairs?
  - orthogonalized residual: remove the other three directions from v_f; does the
    residual still separate its own pairs (a specific part), and does the cross
    drop?
  - matched pairs: a lexically controlled variant, to test the pair design.

If the directions stay collinear and the residual has no transfer at every layer,
the entanglement is representational. If some layer separates them, it is
reference/layer-induced.

    python llm/tools/syntactic_entanglement.py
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
FRAMES = ("certainty", "tense", "number", "negation")


def unit(v):
    return v / (np.linalg.norm(v) + 1e-30)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--layers", default="8,10,12,14,16,18,22")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(REPO / "target" / "syntactic"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    layers = [int(x) for x in a.layers.split(",")]

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).to(a.device).eval()

    def embed(texts, L):
        H = np.zeros((len(texts), model.config.hidden_size), dtype=np.float64)
        with torch.no_grad():
            for i in range(0, len(texts), 16):
                chunk = texts[i:i + 16]
                enc = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=128).to(a.device)
                hs = model(**enc, output_hidden_states=True).hidden_states[L].float()
                m = enc["attention_mask"].float(); m[:, 0] = 0.0; m[:, -1] = 0.0
                H[i:i + len(chunk)] = ((hs * m.unsqueeze(-1)).sum(1) / m.sum(1, keepdim=True).clamp(min=1)).cpu().numpy()
        return H

    style = json.loads((REPO / "demos/geometric-downcast/style/texts.json").read_text())
    v1 = fb.sentence_pairs(style)
    frames = {
        "certainty" if False else "certainty": [(f"It is certain that {b}.", f"It is possible that {b}.") for b in fb.BASES],
        "tense": v1["tense"],
        "number": v1["number"],
        "negation": [(f"It is true that {b}.", f"It is not true that {b}.") for b in fb.BASES],
    }
    # lexically matched variants: same clause, one controlled change
    nouns = ["cat", "dog", "book", "car", "tree", "bird", "door", "cup"]
    adj = ["open", "quiet", "ready", "clean", "warm", "bright"]
    matched = {
        "tense": [(f"The {n} walks.", f"The {n} walked.") for n in nouns],
        "number": [(f"The {n} is here.", f"The {n}s are here.") for n in nouns],
        "negation": [(f"The {n} is {ad}." if False else f"The {n} is {ad}.", f"The {n} is not {ad}.")
                     for n in nouns for ad in adj[:2]],
        "certainty": [(f"It is certain that the {n} is {ad}.", f"It is possible that the {n} is {ad}.")
                      for n in nouns for ad in adj[:2]],
    }

    def analyse(frame_pairs, L):
        dirs, test = {}, {}
        for f, ps in frame_pairs.items():
            n = len(ps); ntr = max(1, int(round(0.75 * n)))
            flat = [t for p in ps[:ntr] for t in p]
            H = embed(flat, L)
            dirs[f] = unit((H[0::2] - H[1::2]).mean(0))
            te = ps[ntr:]
            flat_te = [t for p in te for t in p]
            Hte = embed(flat_te, L)
            test[f] = Hte[0::2] - Hte[1::2]
        gram = {f: {g: float(dirs[f] @ dirs[g]) for g in dirs} for f in dirs}
        cross = {f: {g: float(np.mean([dirs[f] @ d > 0 for d in test[g]])) for g in dirs} for f in dirs}
        orth = {}
        for f in dirs:
            r = dirs[f].copy()
            for g in dirs:
                if g != f:
                    r = r - (r @ dirs[g]) * dirs[g]
            r = unit(r)
            own = float(np.mean([r @ d > 0 for d in test[f]]))
            others = [float(np.mean([r @ d > 0 for d in test[g]])) for g in dirs if g != f]
            orth[f] = {"transfer": own, "cross_mean": float(np.mean(others)),
                       "cross_max": float(np.max(others))}
        off = [cross[f][g] for f in dirs for g in dirs if f != g]
        return {"gram": gram, "cross": cross, "orthogonalized": orth,
                "cross_mean": float(np.mean(off)), "cross_min": float(np.min(off))}

    results = {}
    for L in layers:
        results[str(L)] = analyse(frames, L)
    matched14 = analyse(matched, 14)

    result = {"model": a.model, "layers": layers, "results": results, "matched_pairs_L14": matched14,
              "note": "syntactic entanglement: Gram, cross, orthogonalized residual, layer sweep, matched pairs"}
    (out / f"syntactic_{a.model.split('/')[-1]}.json").write_text(json.dumps(result, indent=2))

    print(f"{'layer':>5} {'gram_off_mean':>13} {'cross_mean':>10} {'cross_min':>9} "
          f"{'orth_transfer':>13} {'orth_cross':>10}")
    for L in layers:
        r = results[str(L)]
        go = np.mean([r["gram"][f][g] for f in FRAMES for g in FRAMES if f != g])
        ot = np.mean([r["orthogonalized"][f]["transfer"] for f in FRAMES])
        oc = np.mean([r["orthogonalized"][f]["cross_mean"] for f in FRAMES])
        print(f"{L:>5} {go:>13.2f} {r['cross_mean']:>10.2f} {r['cross_min']:>9.2f} {ot:>13.2f} {oc:>10.2f}")
    print("\nlayer 14 cross matrix (v_f on g's pairs):")
    for f in FRAMES:
        print(f"  {f:10s} " + " ".join(f"{results['14']['cross'][f][g]:.2f}" for g in FRAMES))
    print("\nlayer 14 orthogonalized residual:")
    for f in FRAMES:
        r = results['14']["orthogonalized"][f]
        print(f"  {f:10s} own-transfer {r['transfer']:.2f}  cross_mean {r['cross_mean']:.2f}  cross_max {r['cross_max']:.2f}")
    print(f"\nmatched pairs L14: cross_mean {matched14['cross_mean']:.2f} cross_min {matched14['cross_min']:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
