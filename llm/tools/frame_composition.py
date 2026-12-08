#!/usr/bin/env python3
"""Frame composition: is a 2x2 (sentiment x formality) factorial additive, and do
the independently estimated sentiment/formality frame directions compose?

For each base with four rewritten cells (pos|neg) x (formal|informal):

  S = ((pf + pi) - (nf + ni)) / 2      sentiment main effect
  F = ((pf + nf) - (pi + ni)) / 2      formality main effect
  I = (pf - pi) - (nf - ni)            interaction (should be ~0 if additive)

Reports:
  - additivity:  mean||I|| / mean||S|| and / mean||F||
  - alignment:   cos(v_sent, mean S), cos(v_formal, mean F)   (frame reproduces effect)
  - cross:       cos(v_sent, mean F), cos(v_formal, mean S)   (specificity)
  - composition: cos(v_sent + v_formal, mean(S + F))     (do the frames add?)
  - diagonal:    cos(v_sent + v_formal, mean(pf - ni))   (texts carrying both)
  - held-out sign of v_sent on (pf - nf) and v_formal on (pf - pi)

Measurement, held-out by base; thresholds declared: alignment/composition >= 0.90,
cross <= 0.60, additivity ratio I/S <= 0.50.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
LAYER = 14
A0, X0, R0 = 0.90, 0.60, 0.50


def unit(v):
    return v / (np.linalg.norm(v) + 1e-30)


def cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--pairs", default=str(REPO / "demos/geometric-downcast/frames/minimal_pairs.json"))
    ap.add_argument("--factorial", default=str(REPO / "demos/geometric-downcast/frames/v2/factorial.json"))
    ap.add_argument("--out", default=str(REPO / "target" / "frame-v2"))
    ap.add_argument("--train", type=float, default=0.75)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(a.device).eval()

    def embed(texts: list[str]) -> np.ndarray:
        H = np.zeros((len(texts), model.config.hidden_size), dtype=np.float64)
        batch = 8
        with torch.no_grad():
            for i in range(0, len(texts), batch):
                chunk = texts[i:i + batch]
                enc = tok(chunk, return_tensors="pt", padding=True, truncation=True,
                          max_length=128).to(a.device)
                hs = model(**enc, output_hidden_states=True).hidden_states[LAYER].float()
                m = enc["attention_mask"].float()
                if hs.shape[1] > 2:
                    hs, m = hs[:, 1:-1], m[:, 1:-1]
                pooled = (hs * m.unsqueeze(-1)).sum(dim=1) / m.sum(dim=1, keepdim=True).clamp(min=1)
                H[i:i + len(chunk)] = pooled.cpu().numpy()
        return H

    # Independent frame directions from the minimal-edit pairs.
    pairs = json.loads(Path(a.pairs).read_text())
    v = {}
    for name in ("sentiment", "formality"):
        ps = pairs[name]
        texts = [t for p in ps for t in p]
        E = embed(texts)
        pos = E[0::2]
        neg = E[1::2]
        v[name] = unit((pos - neg).mean(axis=0))

    # Factorial cells.
    fact = json.loads(Path(a.factorial).read_text())
    bases = list(fact)
    keys = ["pos_formal", "pos_informal", "neg_formal", "neg_informal"]
    cells = {k: embed([fact[b][k] for b in bases]) for k in keys}

    def vec(name):
        return cells[name]

    S = ((vec("pos_formal") + vec("pos_informal")) - (vec("neg_formal") + vec("neg_informal"))) / 2
    F = ((vec("pos_formal") + vec("neg_formal")) - (vec("pos_informal") + vec("neg_informal"))) / 2
    I = (vec("pos_formal") - vec("pos_informal")) - (vec("neg_formal") - vec("neg_informal"))

    mS, mF, mI = unit(S.mean(axis=0)), unit(F.mean(axis=0)), unit(I.mean(axis=0))
    nS = float(np.mean(np.linalg.norm(S, axis=1)))
    nF = float(np.mean(np.linalg.norm(F, axis=1)))
    nI = float(np.mean(np.linalg.norm(I, axis=1)))

    # Held-out by base.
    nb = len(bases)
    ntr = max(1, int(round(a.train * nb)))
    te = np.arange(ntr, nb)
    sign_s = float(np.mean([v["sentiment"] @ S[i] > 0 for i in te]))
    sign_f = float(np.mean([v["formality"] @ F[i] > 0 for i in te]))

    composed = unit(v["sentiment"] + v["formality"])
    diagonal = unit((vec("pos_formal") - vec("neg_informal")).mean(axis=0))

    result = {
        "model": MODEL, "layer": LAYER, "bases": nb, "train": ntr, "test": len(te),
        "thresholds": {"alignment": A0, "cross": X0, "additivity": R0},
        "additivity": {"mean_norm_S": nS, "mean_norm_F": nF, "mean_norm_I": nI,
                       "I_over_S": nI / (nS + 1e-30), "I_over_F": nI / (nF + 1e-30),
                       "cos_I_S": cos(mI, mS), "cos_I_F": cos(mI, mF)},
        "alignment": {"sentiment": cos(v["sentiment"], mS),
                      "formality": cos(v["formality"], mF),
                      "sentiment_heldout_sign": sign_s,
                      "formality_heldout_sign": sign_f},
        "cross": {"v_sent_on_F": cos(v["sentiment"], mF),
                  "v_formal_on_S": cos(v["formality"], mS)},
        "composition": {"cos_sum_vs_sum_effect": cos(composed, unit(mS + mF)),
                        "cos_sum_vs_diagonal": cos(composed, diagonal)},
        "note": "measurement, held-out by base; factorial rewrites are model-generated and noisy",
    }
    (out / "composition.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
