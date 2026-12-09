#!/usr/bin/env python3
"""Composition gate: do two axis directions compose additively, or interfere?

For a pair (f, g) of frame directions, at the decision site of each, measure the shift of
the margin when injecting:
  solo_f  = d_f alone on decision f
  cross_gf = d_g alone on decision f      (the leak)
  comp_f  = (d_f + d_g) together on decision f
Linear prediction: comp_f ~= solo_f + cross_gf. The ratio
  interaction_f = comp_f / (solo_f + cross_gf)
is ~1 if composition stays linear, <1 if the sum saturates, >1 if synergistic.
leak_g_into_f = cross_gf / solo_f : how much g over-drives f's decision.

Pairs: coupled (negation, sentiment) vs low-coupling (negation, tense; certainty, tense;
sentiment, formality). Composition in the calibrated linear regime (alpha ~0.5).

    python llm/tools/frame_compose_gate.py --models qwen25-1.5b-instruct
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
PAIRS = [("negation", "sentiment"), ("negation", "tense"),
         ("certainty", "tense"), ("sentiment", "formality")]
MODELS = {
    "qwen25-1.5b-instruct": "Qwen/Qwen2.5-1.5B-Instruct",
    "qwen25-7b-instruct": "Qwen/Qwen2.5-7B-Instruct",
    "mistral-7b-v02": "mistralai/Mistral-7B-Instruct-v0.2",
}
FRAMES = ("negation", "certainty", "tense", "number", "sentiment", "formality")


def unit(v):
    return v / (np.linalg.norm(v) + 1e-30)


def get_layers(m):
    for p in ("model.layers", "gpt_neox.layers", "transformer.h", "model.decoder.layers"):
        cur, ok = m, True
        for q in p.split("."):
            if hasattr(cur, q):
                cur = getattr(cur, q)
            else:
                ok = False
                break
        if ok and hasattr(cur, "__len__"):
            return list(cur)
    raise SystemExit("no layers")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", default="qwen25-1.5b-instruct")
    ap.add_argument("--alphas", default="0.5,1.0")
    ap.add_argument("--ctrl-frac", type=float, default=0.6)
    ap.add_argument("--max-prompts", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(REPO / "target" / "compose-gate"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    alphas = [float(x) for x in a.alphas.split(",")]

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    style = json.loads((REPO / "demos/geometric-downcast/frames/minimal_pairs.json").read_text())

    def pairs_for(f):
        if f == "negation":
            return [(f"The {n} is {ad}.", f"The {n} is not {ad}.") for n in NOUNS for ad in ADJ]
        if f == "certainty":
            return [(f"It is certain that the {n} is {ad}.", f"It is possible that the {n} is {ad}.")
                    for n in NOUNS for ad in ADJ]
        if f == "tense":
            return [(f"The {n} walks.", f"The {n} walked.") for n in NOUNS]
        return [tuple(p) for p in style[f]]

    results = {}
    for key in [k.strip() for k in a.models.split(",") if k.strip()]:
        name = MODELS.get(key, key)
        print(f"\n########## {key} :: {name} ##########", flush=True)
        tok = AutoTokenizer.from_pretrained(name)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).to(a.device).eval()
        layers = get_layers(model); nl = len(layers)
        L = max(1, min(nl, int(round(a.ctrl_frac * nl))))
        print(f"n_layers {nl} layer L{L}", flush=True)

        def last_states(texts):
            H = np.zeros((len(texts), model.config.hidden_size), dtype=np.float64)
            with torch.no_grad():
                for i in range(0, len(texts), 16):
                    enc = tok(texts[i:i + 16], return_tensors="pt", padding=True, truncation=True,
                              max_length=160).to(a.device)
                    hs = model(**enc, output_hidden_states=True).hidden_states[L].float()
                    ix = enc["attention_mask"].sum(1).long() - 1
                    H[i:i + len(enc["input_ids"])] = hs[torch.arange(len(enc["input_ids"])), ix].cpu().numpy()
            return H
        with torch.no_grad():
            mean_norm = float(model(torch.tensor([tok("The meeting went")["input_ids"]], device=a.device),
                                    output_hidden_states=True).hidden_states[L].float()[0, -1].norm())

        def direction(f):
            ps = pairs_for(f); rng = np.random.default_rng(a.seed)
            idx = rng.permutation(len(ps)); ntr = max(1, int(round(0.75 * len(ps))))
            H = last_states([t for i in np.sort(idx[:ntr]) for t in ps[i]])
            return unit((H[0::2] - H[1::2]).mean(0))

        def decision_prompts(f):
            ps = pairs_for(f); rng = np.random.default_rng(a.seed)
            idx = rng.permutation(len(ps)); ntr = max(1, int(round(0.75 * len(ps))))
            outl = []
            for i in np.sort(idx[ntr:]):
                p, q = ps[i]
                pid = tok(p)["input_ids"]; qid = tok(q)["input_ids"]
                j = 0
                while j < min(len(pid), len(qid)) and pid[j] == qid[j]:
                    j += 1
                if j >= 1 and j < len(pid) and j < len(qid):
                    outl.append((torch.tensor([pid[:j]], device=a.device), pid[j], qid[j]))
                if len(outl) >= a.max_prompts:
                    break
            return outl

        def gap(ids, pt, nt, vec, alpha):
            handle = None
            if vec is not None and alpha != 0.0:
                tv = torch.tensor(vec, dtype=torch.bfloat16, device=a.device)
                def hook(m, i, o):
                    def add(h):
                        h = h.clone(); h[:, -1, :] = h[:, -1, :] + (alpha * mean_norm) * tv[None, :]
                        return h
                    return (add(o[0]),) + tuple(o[1:]) if isinstance(o, tuple) else add(o)
                handle = layers[L - 1].register_forward_hook(hook)
            try:
                with torch.no_grad():
                    lg = model(ids).logits[0, -1].float()
            finally:
                if handle is not None:
                    handle.remove()
            return float(lg[pt] - lg[nt])

        frames = sorted({f for pr in PAIRS for f in pr})
        dirs = {f: direction(f) for f in frames}
        dprom = {f: decision_prompts(f) for f in frames}

        def shift(vec, prompts, alpha):
            g0 = np.mean([gap(i, pt, nt, None, 0.0) for i, pt, nt in prompts])
            return float(np.mean([gap(i, pt, nt, vec, alpha) - g0 for i, pt, nt in prompts]))

        res = {}
        for (f, g) in PAIRS:
            pair = {}
            for alpha in alphas:
                row = {"alpha": alpha}
                for dec, solo_dir, cross_dir in ((f, dirs[f], dirs[g]), (g, dirs[g], dirs[f])):
                    prompts = dprom[dec]
                    solo = shift(solo_dir, prompts, alpha)
                    cross = shift(cross_dir, prompts, alpha)
                    comp = shift(solo_dir + cross_dir, prompts, alpha)
                    lin = solo + cross
                    inter = (comp / lin) if abs(lin) > 1e-9 else None
                    row[dec] = {"solo": solo, "cross": cross, "comp": comp,
                                "linear_pred": lin, "interaction": inter,
                                "leak": (cross / solo) if abs(solo) > 1e-9 else None}
                pair[str(alpha)] = row
            res[f"{f}+{g}"] = pair
            r = res[f"{f}+{g}"][str(alphas[0])]
            print(f"  {f}+{g}: a={alphas[0]}  "
                  f"{f}[solo {r[f]['solo']:+.2f} cross {r[f]['cross']:+.2f} comp {r[f]['comp']:+.2f} "
                  f"inter {('%.2f' % r[f]['interaction']) if r[f]['interaction'] else '-'} leak {('%.2f' % r[f]['leak']) if r[f]['leak'] else '-'}]  "
                  f"{g}[inter {('%.2f' % r[g]['interaction']) if r[g]['interaction'] else '-'} leak {('%.2f' % r[g]['leak']) if r[g]['leak'] else '-'}]",
                  flush=True)
        results[key] = {"model": name, "layer": L, "alphas": alphas, "pairs": res}
        (out / f"compose_{key}.json").write_text(json.dumps(results[key], indent=2))
        del model
        import gc; gc.collect()
        if "cuda" in a.device:
            torch.cuda.empty_cache()

    (out / "compose_all.json").write_text(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
