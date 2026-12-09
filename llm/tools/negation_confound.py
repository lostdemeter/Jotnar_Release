#!/usr/bin/env python3
"""Localize the negation specificity confound (mean site only, fast, no causal).

The 2-D subspace did not pull the leading direction's cross below 0.60. This
reports, per layer:
  - the cross on each other frame for the raw mean direction and the mean
    residualized against all other means;
  - the cross if we remove only one other frame's mean direction at a time;
  - the cross of the *second* residual component (does the 2nd dim help?);
  - the singular-value spectrum of the residual negation differences.

No model forward beyond embeddings; no causal. This is diagnostic, not a gate.

    python llm/tools/negation_confound.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
NOUNS = ["cat", "dog", "book", "car", "tree", "bird", "door", "cup", "chair", "lamp", "pen", "phone"]
ADJ = ["open", "quiet", "ready", "clean", "warm", "bright"]
SYNTAX = ("certainty", "tense", "number", "negation")
OTHERS = tuple(f for f in SYNTAX if f != "negation")


def unit(v):
    return v / (np.linalg.norm(v) + 1e-30)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--layers", default="14,16,18,22")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(REPO / "target" / "negation-confound"))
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
                enc = tok(texts[i:i + 16], return_tensors="pt", padding=True, truncation=True,
                          max_length=128).to(a.device)
                hs = model(**enc, output_hidden_states=True).hidden_states[L].float()
                m = enc["attention_mask"].float(); m[:, 0] = 0.0; m[:, -1] = 0.0
                H[i:i + len(enc["input_ids"])] = ((hs * m.unsqueeze(-1)).sum(1) /
                                                  m.sum(1, keepdim=True).clamp(min=1)).cpu().numpy()
        return H

    pairs = {
        "tense": [(f"The {n} walks.", f"The {n} walked.") for n in NOUNS],
        "number": [(f"The {n} is here.", f"The {n}s are here.") for n in NOUNS],
        "negation": [(f"The {n} is {ad}.", f"The {n} is not {ad}.") for n in NOUNS for ad in ADJ],
        "certainty": [(f"It is certain that the {n} is {ad}.", f"It is possible that the {n} is {ad}.")
                      for n in NOUNS for ad in ADJ],
    }
    ntr = {f: max(1, int(round(0.75 * len(pairs[f])))) for f in pairs}
    result = {"model": a.model, "layers": layers, "per_layer": {}}

    for L in layers:
        d = {}
        for f in SYNTAX:
            ps = pairs[f]
            Htr = embed([t for p in ps[:ntr[f]] for t in p], L)
            Dtr = Htr[0::2] - Htr[1::2]
            Hte = embed([t for p in ps[ntr[f]:] for t in p], L)
            Dte = Hte[0::2] - Hte[1::2]
            d[f] = {"mean": unit(Dtr.mean(0)), "Dte": Dte, "Dtr": Dtr,
                    "pos": Hte[0::2], "neg": Hte[1::2]}

        def cross_of(v):
            return {g: float(np.mean([v @ x > 0 for x in d[g]["Dte"]])) for g in OTHERS}

        def resid(remove):
            v = d["negation"]["mean"].copy()
            for g in remove:
                m = d[g]["mean"]; v = v - (v @ m) * m
            return unit(v)

        entry = {"raw_mean": cross_of(d["negation"]["mean"]),
                 "resid_all": cross_of(resid(OTHERS))}
        for g in OTHERS:
            entry[f"remove_{g}_only"] = cross_of(resid((g,)))
        for g in OTHERS:
            entry[f"remove_all_but_{g}"] = cross_of(resid(tuple(h for h in OTHERS if h != g)))

        B = np.stack([d[g]["mean"] for g in OTHERS], axis=1)
        B, _ = np.linalg.qr(B)
        D = d["negation"]["Dtr"]
        D_res = D - D @ B @ B.T
        _, s, Vt = np.linalg.svd(D_res, full_matrices=False)
        u1, u2 = Vt[0], Vt[1]
        entry["sv"] = s[:6].tolist()
        entry["u1_cross"] = cross_of(u1)
        entry["u2_cross"] = cross_of(u2)
        entry["u1_transfer"] = float(np.mean([u1 @ x > 0 for x in d["negation"]["Dte"]]))
        entry["u2_transfer"] = float(np.mean([u2 @ x > 0 for x in d["negation"]["Dte"]]))
        entry["u1_u2_absdot"] = float(abs(u1 @ u2))
        entry["mean_resid_u1_absdot"] = float(abs(resid(OTHERS) @ u1))
        result["per_layer"][str(L)] = entry
        print(f"\n=== L{L}  (sv {[round(x,2) for x in s[:4]]}) ===")
        for k in ("raw_mean", "resid_all", "u1_cross", "u2_cross"):
            print(f"{k:>16}: " + "  ".join(f"{g} {v:.2f}" for g, v in entry[k].items()))
        for g in OTHERS:
            e = entry[f"remove_{g}_only"]
            print(f"{'remove '+g:>16}: " + "  ".join(f"{h} {v:.2f}" for h, v in e.items()))
        print(f"{'u1 transfer':>16}: {entry['u1_transfer']:.2f}   u2 transfer: {entry['u2_transfer']:.2f}   "
              f"|u1.u2| {entry['u1_u2_absdot']:.3f}   |resid.u1| {entry['mean_resid_u1_absdot']:.3f}")

    (out / f"neg_confound_{a.model.split('/')[-1]}.json").write_text(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
