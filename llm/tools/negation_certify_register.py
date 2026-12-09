#!/usr/bin/env python3
"""Faithful register decisions: score the WHOLE continuation, not one token.

The atlas (6bg) used a single first-diverging token as the decision margin, which is
a proxy for register frames (formality/politeness span the utterance). This re-runs
the atlas with a full-continuation log-probability margin:

  g = logP(pos continuation | common prefix) - logP(neg continuation | common prefix)

with the direction injected at the common-prefix boundary. For pairs with no common
prefix (most politeness), a neutral carrier "Phrase:" supplies the decision site.
Same matrix M[f][g], diagonal-dominance check. Question: does the diagonal recover
for formality/politeness (esp. on Coder/TinyLlama)?

    python llm/tools/negation_certify_register.py --models qwen25-1.5b-instruct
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
CARRIER = "Phrase:"

MODELS = {
    "qwen25-1.5b-instruct": "Qwen/Qwen2.5-1.5B-Instruct",
    "qwen25-1.5b-base": "Qwen/Qwen2.5-1.5B",
    "qwen25-coder-1.5b": "Qwen/Qwen2.5-Coder-1.5B-Instruct",
    "tinyllama-1.1b": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    "mistral-7b": "mistralai/Mistral-7B-Instruct-v0.3",
    "pythia-1.4b": "EleutherAI/pythia-1.4b",
}
DIRS = ("negation", "certainty", "tense", "number", "sentiment", "formality", "politeness")
DECISIONS = DIRS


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
    ap.add_argument("--out", default=str(REPO / "target" / "negation-certify-register"))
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

        carrier = tok(CARRIER, add_special_tokens=False)["input_ids"]
        with torch.no_grad():
            mean_norm = float(model(torch.tensor([tok("The meeting went")["input_ids"]], device=a.device),
                                    output_hidden_states=True).hidden_states[Lc].float()[0, -1].norm())

        def decision_items(frame):
            ps = pairs_for(frame); te = list(splits[frame][1]); outl = []
            for i in te:
                p, q = ps[i]
                pid = tok(p)["input_ids"]; qid = tok(q)["input_ids"]
                j = 0
                while j < min(len(pid), len(qid)) and pid[j] == qid[j]:
                    j += 1
                if j >= 1:
                    pref = pid[:j]; cp = pid[j:]; cq = qid[j:]; ipos = j - 1
                else:
                    pref = carrier; cp = pid; cq = qid; ipos = len(carrier) - 1
                if len(cp) == 0 or len(cq) == 0 or len(pref) == 0:
                    continue
                outl.append((pref, cp, cq, ipos))
                if len(outl) >= a.max_prompts:
                    break
            return outl

        ditems = {g: decision_items(g) for g in DECISIONS}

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

        def seq_g(pref, cp, cq, ipos, vec, alpha):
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
            return score(cp) - score(cq)

        def effect(vec, items):
            vals = []
            for al in alphas:
                ds = [(seq_g(pref, cp, cq, ipos, vec, +al) - seq_g(pref, cp, cq, ipos, vec, -al))
                      / (2 * al * mean_norm) for pref, cp, cq, ipos in items]
                vals.append(float(np.mean(ds)))
            return float(np.mean(vals))

        M = {f: {g: effect(direction[f], ditems[g]) for g in DECISIONS if len(ditems[g]) >= 2}
             for f in DIRS}
        valid = [g for g in DECISIONS if len(ditems[g]) >= 2]
        norm = {f: {g: M[f][g] / (M[g][g] + 1e-30) for g in valid} for f in DIRS}
        diag_dom = {g: bool(abs(M[g][g]) >= max(abs(M[f][g]) for f in DIRS) - 1e-12) for g in valid}

        results[key] = {"model": name, "n_layers": nl, "layer": Lc, "M": M, "norm": norm,
                        "valid_decisions": valid, "diag_dominance": diag_dom,
                        "n_prompts": {g: len(ditems[g]) for g in valid}}
        (out / f"neg_reg_{key}.json").write_text(json.dumps(results[key], indent=2))

        print("  matrix (x1e3), rows=direction cols=decision:")
        print(f"    {'dir':>11} " + " ".join(f"{g[:8]:>9}" for g in valid))
        for f in DIRS:
            print(f"    {f:>11} " + " ".join(f"{M[f][g]*1e3:>+9.1f}" for g in valid))
        print("  diagonal: " + " ".join(f"{g[:6]}={'Y' if diag_dom[g] else 'N'}" for g in valid))
        print(f"  prompts: " + " ".join(f"{g[:6]}={len(ditems[g])}" for g in valid), flush=True)
        del model
        gc.collect()
        if "cuda" in a.device:
            torch.cuda.empty_cache()

    (out / "neg_reg_all.json").write_text(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
