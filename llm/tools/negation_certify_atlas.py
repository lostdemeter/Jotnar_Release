#!/usr/bin/env python3
"""Atlas matrix: cross-decision effects of every frame direction (grammar + style).

Extends 6bf from a 3x3 to the whole atlas. For every frame a *direction* is the
last-token mean difference of its pairs; for every frame with a usable common
prefix a *decision* is (common prefix, first-diverging token) and the margin is
logit(pos token) - logit(neg token). M[f][g] = effect of direction f on decision g,
held-out. Diagonal dominance = each decision's top mover is its own direction.

Frames: negation, certainty, tense, number (grammar); sentiment, formality,
politeness (style; from minimal_pairs.json). Politeness diverges at token 0, so it
is a direction row only (no decision column).

    python llm/tools/negation_certify_atlas.py --models qwen25-1.5b-instruct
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
DIRS = ("negation", "certainty", "tense", "number", "sentiment", "formality", "politeness")
DECISIONS = ("negation", "certainty", "tense", "number", "sentiment", "formality")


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
    ap.add_argument("--alphas", default="0.2,0.3")
    ap.add_argument("--max-prompts", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(REPO / "target" / "negation-certify-atlas"))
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
                              max_length=128).to(a.device)
                    hs = model(**enc, output_hidden_states=True).hidden_states[Lc].float()
                    ix = enc["attention_mask"].sum(1).long() - 1
                    H[i:i + len(enc["input_ids"])] = hs[torch.arange(len(enc["input_ids"])), ix].cpu().numpy()
            return H

        direction = {}
        for f in DIRS:
            ps = pairs_for(f); tr = splits[f][0]
            H = last_states([t for i in tr for t in ps[i]])
            direction[f] = unit((H[0::2] - H[1::2]).mean(0))

        def decision_prompts(frame):
            ps = pairs_for(frame); te = list(splits[frame][1])
            outl = []
            for i in te:
                p, q = ps[i]
                pid = tok(p)["input_ids"]; qid = tok(q)["input_ids"]
                j = 0
                while j < min(len(pid), len(qid)) and pid[j] == qid[j]:
                    j += 1
                if j < 1 or j >= len(pid) or j >= len(qid):
                    continue
                outl.append((torch.tensor([pid[:j]], device=a.device), pid[j], qid[j]))
                if len(outl) >= a.max_prompts:
                    break
            return outl

        dprom = {g: decision_prompts(g) for g in DECISIONS}
        valid_dec = [g for g in DECISIONS if len(dprom[g]) >= 2]
        with torch.no_grad():
            mean_norm = float(model(torch.tensor([tok("The meeting went")["input_ids"]], device=a.device),
                                    output_hidden_states=True).hidden_states[Lc].float()[0, -1].norm())

        def g_at(ids, pi, ni, vec, alpha):
            handle = None
            if vec is not None and alpha != 0.0:
                tv = torch.tensor(vec, dtype=torch.bfloat16, device=a.device)

                def hook(m, i, o):
                    def add(h):
                        h = h.clone(); h[:, -1, :] = h[:, -1, :] + (alpha * mean_norm) * tv[None, :]
                        return h
                    return (add(o[0]),) + tuple(o[1:]) if isinstance(o, tuple) else add(o)
                handle = layers[Lc - 1].register_forward_hook(hook)
            try:
                with torch.no_grad():
                    lg = model(ids).logits[0, -1].float()
            finally:
                if handle is not None:
                    handle.remove()
            return float(lg[pi] - lg[ni])

        def effect(vec, prompts):
            vals = []
            for al in alphas:
                ds = [(g_at(ids, pi, ni, vec, +al) - g_at(ids, pi, ni, vec, -al)) / (2 * al * mean_norm)
                      for ids, pi, ni in prompts]
                vals.append(float(np.mean(ds)))
            return float(np.mean(vals))

        M = {f: {g: effect(direction[f], dprom[g]) for g in valid_dec} for f in DIRS}
        norm = {f: {g: M[f][g] / (M[g][g] + 1e-30) for g in valid_dec} for f in DIRS}
        # diagonal dominance: for each decision g, |M[g][g]| is the max |M[f][g]| over directions
        diag_dom = {}
        for g in valid_dec:
            colvals = {f: abs(M[f][g]) for f in DIRS}
            diag_dom[g] = bool(colvals[g] >= max(colvals.values()) - 1e-12)

        results[key] = {"model": name, "n_layers": nl, "layer": Lc, "M": M, "norm": norm,
                        "valid_decisions": valid_dec, "diag_dominance": diag_dom,
                        "n_prompts": {g: len(dprom[g]) for g in valid_dec}}
        (out / f"neg_atlas_{key}.json").write_text(json.dumps(results[key], indent=2))

        print("  matrix (x1e3), rows=direction cols=decision:")
        print(f"    {'dir':>12} " + " ".join(f"{g[:8]:>9}" for g in valid_dec))
        for f in DIRS:
            print(f"    {f:>12} " + " ".join(f"{M[f][g]*1e3:>+9.1f}" for g in valid_dec))
        print(f"  diagonal dominance: " + " ".join(f"{g[:6]}={'Y' if diag_dom[g] else 'N'}" for g in valid_dec))
        od = max((abs(norm[f][g]) for g in valid_dec for f in DIRS if f != g), default=0.0)
        print(f"  off-diagonal |max| {od:.2f}", flush=True)
        del model
        gc.collect()
        if "cuda" in a.device:
            torch.cuda.empty_cache()

    (out / "neg_atlas_all.json").write_text(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
