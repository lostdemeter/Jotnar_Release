#!/usr/bin/env python3
"""Explain Mistral: is its politeness direction representationally weak or just
behaviourally disconnected?

For each model, at layers 0.6n and 0.75n, measure from the politeness pairs alone:
  coherence : mean cos(per-pair direction d_i, mean_dir)  (is the direction consistent?)
  transfer  : held-out fraction with cos(d_test, mean_dir) > 0  (does it separate?)
  snr       : ||mean_dir|| / mean||d_i||                  (signal-to-noise)
Then compare with the certificate outcomes (6bl/6bm). A model whose politeness
direction has high coherence/transfer but no decision effect is a behaviour
disconnect; low coherence/transfer is a representation problem.

    python llm/tools/negation_explain_mistral.py --models mistral-7b,qwen25-1.5b-instruct
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]

MODELS = {
    "qwen25-1.5b-instruct": "Qwen/Qwen2.5-1.5B-Instruct",
    "qwen25-1.5b-base": "Qwen/Qwen2.5-1.5B",
    "qwen25-coder-1.5b": "Qwen/Qwen2.5-Coder-1.5B-Instruct",
    "tinyllama-1.1b": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    "mistral-7b": "mistralai/Mistral-7B-Instruct-v0.3",
    "pythia-1.4b": "EleutherAI/pythia-1.4b",
    "qwen25-7b-instruct": "Qwen/Qwen2.5-7B-Instruct",
    "qwen2-7b-instruct": "Qwen/Qwen2-7B-Instruct",
    "mistral-7b-v02": "mistralai/Mistral-7B-Instruct-v0.2",
}


def unit(v):
    v = np.asarray(v, dtype=np.float64)
    return v / (np.linalg.norm(v) + 1e-30)


def get_layers(m):
    for path in ("model.layers", "gpt_neox.layers", "transformer.h", "model.decoder.layers"):
        cur, ok = m, True
        for p in path.split("."):
            if hasattr(cur, p):
                cur = getattr(cur, p)
            else:
                ok = False
                break
        if ok and hasattr(cur, "__len__"):
            return list(cur)
    raise SystemExit(f"no decoder layer list in {type(m).__name__}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", default="mistral-7b,qwen25-1.5b-instruct")
    ap.add_argument("--fracs", default="0.6,0.75")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(REPO / "target" / "negation-mistral"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    fracs = [float(x) for x in a.fracs.split(",")]

    import gc
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    style = json.loads((REPO / "demos/geometric-downcast/frames/minimal_pairs.json").read_text())
    pairs = [tuple(p) for p in style["politeness"]]
    rng = np.random.default_rng(a.seed)
    idx = rng.permutation(len(pairs)); ntr = int(round(0.75 * len(pairs)))
    tr, te = np.sort(idx[:ntr]), np.sort(idx[ntr:])

    results = {}
    for key in [k.strip() for k in a.models.split(",") if k.strip()]:
        name = MODELS.get(key, key)
        print(f"\n########## {key} :: {name} ##########", flush=True)
        tok = AutoTokenizer.from_pretrained(name)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).to(a.device).eval()
        layers = get_layers(model)
        nl = len(layers)

        def last_states(texts, L):
            H = np.zeros((len(texts), model.config.hidden_size), dtype=np.float64)
            with torch.no_grad():
                for i in range(0, len(texts), 16):
                    enc = tok(texts[i:i + 16], return_tensors="pt", padding=True, truncation=True,
                              max_length=160).to(a.device)
                    hs = model(**enc, output_hidden_states=True).hidden_states[L].float()
                    ix = enc["attention_mask"].sum(1).long() - 1
                    H[i:i + len(enc["input_ids"])] = hs[torch.arange(len(enc["input_ids"])), ix].cpu().numpy()
            return H

        results[key] = {"model": name, "n_layers": nl, "per_layer": {}}
        for fr in fracs:
            L = max(1, min(nl, int(round(fr * nl))))
            Htr = last_states([t for i in tr for t in pairs[i]], L)
            D = Htr[0::2] - Htr[1::2]
            mean_dir = D.mean(0)
            coh = float(np.mean([unit(d) @ unit(mean_dir) for d in D]))
            norms = np.linalg.norm(D, axis=1)
            snr = float(np.linalg.norm(mean_dir) / (norms.mean() + 1e-30))
            Hte = last_states([t for i in te for t in pairs[i]], L)
            Dte = Hte[0::2] - Hte[1::2]
            transfer = float(np.mean([unit(x) @ unit(mean_dir) > 0 for x in Dte]))
            results[key]["per_layer"][f"L{L}"] = {"frac": fr, "coherence": coh,
                                                  "transfer": transfer, "snr": snr}
            print(f"  L{L:<3} f{fr:.2f}  coherence {coh:+.3f}  transfer {transfer:.2f}  snr {snr:.3f}", flush=True)
        del model
        gc.collect()
        if "cuda" in a.device:
            torch.cuda.empty_cache()

    (out / "neg_mistral_all.json").write_text(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
