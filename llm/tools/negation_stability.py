#!/usr/bin/env python3
"""Stability of the negation specificity estimate across random splits.

The expanded re-gate passed at one cell (remove_cert_only, L14: orth 0.38) but
the same construction was 0.65-0.75 at L16-22. Before trusting a single 75/25
split, resample the split many times and report the distribution of held-out
orth cross. Directions are refit from the negation train split each time; the
cross is measured on the other frames' held-out pairs.

Embeddings are cached, so the K splits are cheap. Specificity only (no causal;
causal is a separate site, already stable at 1.00). This is a stability check,
not a gate.

    python llm/tools/negation_stability.py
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
NOUNS = ["cat", "dog", "book", "car", "tree", "bird", "door", "cup", "chair", "lamp",
         "pen", "phone", "table", "window", "bottle", "key", "hat", "coat", "shoe", "bag",
         "map", "clock", "plate", "bowl", "fork", "spoon", "towel", "shirt", "sock", "ring",
         "stick", "stone", "cloud", "river", "road", "wall", "field", "bridge", "garden", "ladder"]
ADJ = ["open", "quiet", "ready", "clean", "warm", "bright"]
SYNTAX = ("certainty", "tense", "number", "negation")
OTHERS = tuple(f for f in SYNTAX if f != "negation")


def unit(v):
    return v / (np.linalg.norm(v) + 1e-30)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--layers", default="14,16,18,22")
    ap.add_argument("--splits", type=int, default=20)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(REPO / "target" / "negation-stability"))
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

    result = {"model": a.model, "layers": layers, "splits": a.splits,
              "nouns": len(NOUNS), "methods": ("resid_all", "remove_cert_only"), "per_layer": {}}

    for L in layers:
        E = {}
        for f in SYNTAX:
            ps = pairs[f]
            H = embed([t for p in ps for t in p], L)
            E[f] = {"pos": H[0::2], "neg": H[1::2], "D": H[0::2] - H[1::2]}
        n = {f: len(pairs[f]) for f in SYNTAX}

        def stab(remove, seed):
            rng = np.random.default_rng(seed)
            tr = {f: rng.choice(n[f], size=max(2, int(round(0.75 * n[f]))), replace=False) for f in SYNTAX}
            test = {f: np.setdiff1d(np.arange(n[f]), tr[f]) for f in SYNTAX}
            mean_dir = {f: unit(E[f]["D"][tr[f]].mean(0)) for f in SYNTAX}
            v = mean_dir["negation"].copy()
            for g in remove:
                m = mean_dir[g]; v = v - (v @ m) * m
            v = unit(v)
            transfer = float(np.mean([v @ x > 0 for x in E["negation"]["D"][test["negation"]]]))
            cross_frames = {g: float(np.mean([v @ x > 0 for x in E[g]["D"][test[g]]])) for g in OTHERS}
            cross = max(cross_frames.values())
            same = []
            for i in test["negation"]:
                aa = E["negation"]["pos"][i] - (E["negation"]["pos"][i] @ v) * v
                bb = E["negation"]["neg"][i] - (E["negation"]["neg"][i] @ v) * v
                same.append(float(aa @ bb / (np.linalg.norm(aa) * np.linalg.norm(bb) + 1e-30)))
            return transfer, float(np.mean(same)), cross, cross_frames

        entry = {}
        for name, remove in (("resid_all", OTHERS), ("remove_cert_only", ("certainty",))):
            crosses, trans, conts = [], [], []
            per_frame = {g: [] for g in OTHERS}
            for s in range(a.splits):
                t, c, x, cf = stab(remove, s)
                crosses.append(x); trans.append(t); conts.append(c)
                for g in OTHERS:
                    per_frame[g].append(cf[g])
            arr = np.array(crosses)
            entry[name] = {"cross_mean": float(arr.mean()), "cross_std": float(arr.std()),
                           "cross_min": float(arr.min()), "cross_max": float(arr.max()),
                           "pass_rate": float(np.mean(arr <= 0.6)),
                           "transfer_mean": float(np.mean(trans)),
                           "content_mean": float(np.mean(conts)),
                           "per_frame_mean": {g: float(np.mean(per_frame[g])) for g in OTHERS}}
        result["per_layer"][str(L)] = entry
        print(f"\n=== L{L} ({a.splits} splits) ===")
        for name, e in entry.items():
            print(f"{name:>18}: cross {e['cross_mean']:.3f} +/- {e['cross_std']:.3f} "
                  f"[{e['cross_min']:.2f},{e['cross_max']:.2f}]  pass {e['pass_rate']:.2f}  "
                  f"trans {e['transfer_mean']:.2f}  cont {e['content_mean']:.2f}")
            print(f"{'':>18}  per-frame " + "  ".join(f"{g} {v:.2f}" for g, v in e['per_frame_mean'].items()))

    (out / f"neg_stability_{a.model.split('/')[-1]}.json").write_text(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
