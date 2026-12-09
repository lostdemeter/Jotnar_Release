#!/usr/bin/env python3
"""Uniqueness gate: cross-decision matrix of frame directions vs decisions.

The random-null certificate (6be) proves each frame direction beats CHANCE on its
decision. This asks the stricter question: is each frame direction specific against
OTHER FRAMES? Build M[f][g] = effect of frame f's last-token direction on frame g's
decision margin, held-out (directions from train, effects on test).

Decisions (different decision sites, all at layer Lc):
  negation : prefix "The {n} is",   margin logit(" adj") - logit(" not")
  certainty: prefix "It is",        margin logit(" certain") - logit(" possible")
  tense    : prefix "The {n}",      margin logit(" walks") - logit(" walked")
Directions: negation, certainty, tense, content (noun swap) last-token directions.

Gate (uniqueness on the negation decision): M[neg][neg] > 0 and strictly greater
than M[f][neg] for every other direction f. Also report the column-normalised matrix
(each decision divided by its own diagonal): diagonal 1.00, off-diagonal = cross-talk.

    python llm/tools/negation_certify_unique.py --models qwen25-1.5b-instruct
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
}
DIRS = ("negation", "certainty", "tense")
DECISIONS = ("negation", "certainty", "tense")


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


def pairs_for(frame):
    if frame == "negation":
        return [(f"The {n} is {ad}.", f"The {n} is not {ad}.") for n in NOUNS for ad in ADJ]
    if frame == "certainty":
        return [(f"It is certain that the {n} is {ad}.", f"It is possible that the {n} is {ad}.")
                for n in NOUNS for ad in ADJ]
    if frame == "tense":
        return [(f"The {n} walks.", f"The {n} walked.") for n in NOUNS]
    if frame == "content":
        out = []
        for n in NOUNS:
            n2 = NOUNS[(NOUNS.index(n) + 1) % len(NOUNS)]
            out += [(f"The {n} is {ad}.", f"The {n2} is {ad}.") for ad in ADJ]
        return out
    raise ValueError(frame)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", default="qwen25-1.5b-instruct")
    ap.add_argument("--ctrl-frac", type=float, default=0.6)
    ap.add_argument("--alphas", default="0.2,0.3")
    ap.add_argument("--test-prompts", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(REPO / "target" / "negation-certify-unique"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    alphas = [float(x) for x in a.alphas.split(",")]
    dirs = ["negation", "certainty", "tense", "content"]

    import gc
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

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
        for f in dirs:
            ps = pairs_for(f)
            rng = np.random.default_rng(a.seed)
            idx = rng.permutation(len(ps)); ntr = int(round(0.75 * len(ps)))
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
        for f in dirs:
            ps = pairs_for(f); tr = splits[f][0]
            H = last_states([t for i in tr for t in ps[i]])
            direction[f] = unit((H[0::2] - H[1::2]).mean(0))

        def decision_prompts(frame):
            ps = pairs_for(frame); te = list(splits[frame][1])[: a.test_prompts]
            out = []
            for i in te:
                p = ps[i][0]
                if frame == "negation":
                    nn, ad = p[4:-1].split(" is ", 1)
                    out.append((tok(f"The {nn} is", return_tensors="pt").input_ids.to(a.device),
                                tok(" " + ad, add_special_tokens=False)["input_ids"][0],
                                tok(" not", add_special_tokens=False)["input_ids"][0]))
                elif frame == "certainty":
                    out.append((tok("It is", return_tensors="pt").input_ids.to(a.device),
                                tok(" certain", add_special_tokens=False)["input_ids"][0],
                                tok(" possible", add_special_tokens=False)["input_ids"][0]))
                elif frame == "tense":
                    nn = p[4:].split(" ", 1)[0]
                    out.append((tok(f"The {nn}", return_tensors="pt").input_ids.to(a.device),
                                tok(" walks", add_special_tokens=False)["input_ids"][0],
                                tok(" walked", add_special_tokens=False)["input_ids"][0]))
            return out

        dprom = {g: decision_prompts(g) for g in DECISIONS}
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

        M = {f: {g: effect(direction[f], dprom[g]) for g in DECISIONS} for f in dirs}
        # uniqueness on the negation decision
        col = {f: M[f]["negation"] for f in dirs}
        others = [col[f] for f in dirs if f != "negation"]
        passed = bool(col["negation"] > 0 and col["negation"] > max(others))
        # column-normalised matrix (each decision / its own diagonal)
        norm = {f: {g: M[f][g] / (M[g][g] + 1e-30) for g in DECISIONS} for f in dirs}

        results[key] = {"model": name, "n_layers": nl, "layer": Lc, "M": M,
                        "col_negation": col, "passed_unique": passed, "norm": norm}
        (out / f"neg_uniq_{key}.json").write_text(json.dumps(results[key], indent=2))

        print("  effect on each decision (x1e3), rows=direction cols=decision:")
        print(f"    {'dir':>10} " + " ".join(f"{g:>10}" for g in DECISIONS))
        for f in dirs:
            print(f"    {f:>10} " + " ".join(f"{M[f][g]*1e3:>+10.2f}" for g in DECISIONS))
        print(f"  uniqueness(negation col): neg {col['negation']*1e3:+.2f} vs max-other "
              f"{max(others)*1e3:+.2f} -> {'PASS' if passed else 'FAIL'}")
        print(f"  normalised (col / diagonal): off-diagonal max "
              f"{max(norm[f][g] for f in dirs for g in DECISIONS if f != g):+.2f}", flush=True)
        del model
        gc.collect()
        if "cuda" in a.device:
            torch.cuda.empty_cache()

    (out / "neg_uniq_all.json").write_text(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
