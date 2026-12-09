#!/usr/bin/env python3
"""Carrier-robustness test for politeness: is the recovery carrier-specific?

The register probe used the carrier "Phrase:" for politeness (no common prefix).
If politeness dominance is real (a whole-utterance decision), it should survive
different neutral carriers. If it only works with "Phrase:", it is a carrier artifact.

For each carrier, and each frame direction f, measure the effect on the POLITENESS
decision (full-continuation log-prob, direction at the carrier boundary):
  M[f] = effect_f(politeness decision)
A carrier is "robust" if the politeness direction (M[politeness]) is the largest of
the 7 directions (diagonal dominance for that decision).

    python llm/tools/negation_certify_carrier.py --models qwen25-1.5b-instruct
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]

NOUNS = ["cat", "dog", "book", "car", "tree", "bird", "door", "cup", "chair", "lamp",
         "pen", "phone", "table", "window", "bottle", "key", "hat", "coat", "shoe", "bag",
         "map", "clock", "plate", "bowl", "fork", "spoon", "towel", "shirt", "sock", "ring",
         "stick", "stone", "cloud", "river", "road", "wall", "field", "bridge", "garden", "ladder"]
ADJ = ["open", "quiet", "ready", "clean", "warm", "bright"]
CARRIERS = ["Phrase:", "Sentence:", "Text:", "Say:", "Request:", "Rewrite:"]

MODELS = {
    "qwen25-1.5b-instruct": "Qwen/Qwen2.5-1.5B-Instruct",
    "qwen25-1.5b-base": "Qwen/Qwen2.5-1.5B",
    "qwen25-coder-1.5b": "Qwen/Qwen2.5-Coder-1.5B-Instruct",
    "tinyllama-1.1b": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    "mistral-7b": "mistralai/Mistral-7B-Instruct-v0.3",
    "pythia-1.4b": "EleutherAI/pythia-1.4b",
}
DIRS = ("negation", "certainty", "tense", "number", "sentiment", "formality", "politeness")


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


def grammar_pairs(frame):
    if frame == "negation":
        return [(f"The {n} is {ad}.", f"The {n} is not {ad}.") for n in NOUNS for ad in ADJ]
    if frame == "certainty":
        return [(f"It is certain that the {n} is {ad}.", f"It is possible that the {n} is {ad}.")
                for n in NOUNS for ad in ADJ]
    if frame == "tense":
        return [(f"The {n} walks.", f"The {n} walked.") for n in NOUNS]
    if frame == "number":
        return [(f"The {n} is here.", f"The {n}s are here.") for n in NOUNS]
    raise ValueError(frame)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", default="qwen25-1.5b-instruct")
    ap.add_argument("--ctrl-frac", type=float, default=0.6)
    ap.add_argument("--alphas", default="0.2")
    ap.add_argument("--max-prompts", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(REPO / "target" / "negation-certify-carrier"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    alphas = [float(x) for x in a.alphas.split(",")]

    import gc
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    style = json.loads((REPO / "demos/geometric-downcast/frames/minimal_pairs.json").read_text())

    def pairs_for(frame):
        if frame in ("negation", "certainty", "tense", "number"):
            return grammar_pairs(frame)
        return [tuple(p) for p in style[frame]]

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
        Lc = max(1, min(nl, int(round(a.ctrl_frac * nl))))
        print(f"n_layers {nl}  layer L{Lc}", flush=True)

        splits = {}
        for f in DIRS:
            ps = pairs_for(f)
            rng = np.random.default_rng(a.seed)
            idx = rng.permutation(len(ps)); ntr = max(1, int(round(0.75 * len(ps))))
            splits[f] = (np.sort(idx[:ntr]), np.sort(idx[ntr:]))

        def last_states(texts):
            H = np.zeros((len(texts), model.config.hidden_size), dtype=np.float64)
            with torch.no_grad():
                for i in range(0, len(texts), 16):
                    enc = tok(texts[i:i + 16], return_tensors="pt", padding=True, truncation=True,
                              max_length=160).to(a.device)
                    hs = model(**enc, output_hidden_states=True).hidden_states[Lc].float()
                    ix = enc["attention_mask"].sum(1).long() - 1
                    H[i:i + len(enc["input_ids"])] = hs[torch.arange(len(enc["input_ids"])), ix].cpu().numpy()
            return H

        direction = {}
        for f in DIRS:
            ps = pairs_for(f); tr = splits[f][0]
            H = last_states([t for i in tr for t in ps[i]])
            direction[f] = unit((H[0::2] - H[1::2]).mean(0))

        with torch.no_grad():
            mean_norm = float(model(torch.tensor([tok("The meeting went")["input_ids"]], device=a.device),
                                    output_hidden_states=True).hidden_states[Lc].float()[0, -1].norm())

        pol = pairs_for("politeness"); pol_te = list(splits["politeness"][1])[: a.max_prompts]
        pol_cont = []
        for i in pol_te:
            p, q = pol[i]
            pol_cont.append((tok(p)["input_ids"], tok(q)["input_ids"]))

        def add_hook(ipos, vec, alpha):
            if vec is None or alpha == 0.0:
                return None
            tv = torch.tensor(vec, dtype=torch.bfloat16, device=a.device)

            def hook(m, i, o):
                def add(h):
                    h = h.clone()
                    if h.ndim == 3:
                        h[:, ipos, :] = h[:, ipos, :] + (alpha * mean_norm) * tv[None, :]
                    else:
                        h[ipos, :] = h[ipos, :] + (alpha * mean_norm) * tv
                    return h
                return (add(o[0]),) + tuple(o[1:]) if isinstance(o, tuple) else add(o)
            return layers[Lc - 1].register_forward_hook(hook)

        def carrier_effect(carrier, vec, alpha):
            pref = tok(carrier, add_special_tokens=False)["input_ids"]
            ipos = max(0, len(pref) - 1)
            def score(cont):
                ids = torch.tensor([pref + cont], device=a.device)
                handle = add_hook(ipos, vec, alpha)
                try:
                    with torch.no_grad():
                        lg = model(ids).logits[0].float()
                finally:
                    if handle is not None:
                        handle.remove()
                lp = torch.log_softmax(lg, dim=-1)
                return float(sum(lp[ipos + k, c] for k, c in enumerate(cont)))
            return float(np.mean([(score(p) - score(q)) for p, q in pol_cont]))

        def effect(carrier, vec):
            vals = []
            for al in alphas:
                vals.append((carrier_effect(carrier, vec, +al) - carrier_effect(carrier, vec, -al))
                            / (2 * al * mean_norm))
            return float(np.mean(vals))

        rows = {}
        for carrier in CARRIERS:
            M = {f: effect(carrier, direction[f]) for f in DIRS}
            mx = max(abs(M[f]) for f in DIRS)
            pol_val = M["politeness"]
            others = [abs(M[f]) for f in DIRS if f != "politeness"]
            robust = bool(abs(pol_val) >= max(others) - 1e-12)
            rows[carrier] = {"M": M, "pol": pol_val, "max_abs": mx, "robust": robust}

        results[key] = {"model": name, "n_layers": nl, "layer": Lc, "carriers": rows}
        (out / f"neg_car_{key}.json").write_text(json.dumps(results[key], indent=2))

        print("  carrier        politeness_diag   max_other|.|   robust?")
        for carrier, r in rows.items():
            others = max(abs(r["M"][f]) for f in DIRS if f != "politeness")
            print(f"    {carrier:>12} {r['pol']*1e3:>+12.1f} {others*1e3:>14.1f}   {'Y' if r['robust'] else 'N'}", flush=True)
        del model
        gc.collect()
        if "cuda" in a.device:
            torch.cuda.empty_cache()

    (out / "neg_car_all.json").write_text(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
