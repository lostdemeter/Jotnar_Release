#!/usr/bin/env python3
"""Decode: does the two-site negation control steer GENERATION, cross-model?

The causal gate measured the next-token gap logit(" adj") - logit(" not") on the
prefix "The {noun} is". This tests whether the same control, applied during
generation, changes the emitted distribution/text, and whether it does so across
models while a random direction and a wrong-control direction do not.

Per model (layers by relative depth):
  1. estimate the last-token negation direction v_ctrl at layer Lc;
  2. sweep alpha and record the first-token distribution: gap, P(not), P(adj),
     and the argmax token — for the real direction, a Gaussian null, and the
     certainty last-token direction (wrong control);
  3. find the operating alpha (max mean gap) and greedily generate there, at
     baseline and at -alpha, classifying the emitted text.

Selectivity = the real direction raises the margin / P(adj); null and wrong
control do not. Flip = the argmax switches from "not" to the adjective. These are
reported separately, so "knob on the margin" and "switch of the modality" do not
get conflated.

    python llm/tools/negation_decode.py --models qwen25-1.5b-instruct,tinyllama-1.1b
"""
from __future__ import annotations

import argparse
import json
import re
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
NEG_RE = re.compile(r"\bnot\b|n't", re.I)


def unit(v):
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
    ap.add_argument("--models", default="qwen25-1.5b-instruct,qwen25-1.5b-base,"
                                         "qwen25-coder-1.5b,tinyllama-1.1b")
    ap.add_argument("--ctrl-frac", type=float, default=0.75)
    ap.add_argument("--alphas", default="-2,-1.5,-1,-0.5,0,0.5,1,1.5,2,2.5,3")
    ap.add_argument("--gen-prompts", type=int, default=6)
    ap.add_argument("--max-new", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(REPO / "target" / "negation-decode"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    alphas = [float(x) for x in a.alphas.split(",")]

    import gc
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    pairs = {
        "negation": [(f"The {n} is {ad}.", f"The {n} is not {ad}.") for n in NOUNS for ad in ADJ],
        "certainty": [(f"It is certain that the {n} is {ad}.", f"It is possible that the {n} is {ad}.")
                      for n in NOUNS for ad in ADJ],
    }
    n = {f: len(pairs[f]) for f in pairs}
    rng = np.random.default_rng(a.seed)
    tr = {f: rng.choice(n[f], size=max(2, int(round(0.75 * n[f]))), replace=False) for f in pairs}
    te = {f: np.setdiff1d(np.arange(n[f]), tr[f]) for f in pairs}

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
        layer_obj = layers[Lc - 1]
        print(f"n_layers {nl}  control L{Lc}", flush=True)

        def last_embed(texts, L):
            H = np.zeros((len(texts), model.config.hidden_size), dtype=np.float64)
            with torch.no_grad():
                for i in range(0, len(texts), 16):
                    enc = tok(texts[i:i + 16], return_tensors="pt", padding=True, truncation=True,
                              max_length=128).to(a.device)
                    hs = model(**enc, output_hidden_states=True).hidden_states[L].float()
                    idx = enc["attention_mask"].sum(1).long() - 1
                    H[i:i + len(enc["input_ids"])] = hs[torch.arange(len(enc["input_ids"])), idx].cpu().numpy()
            return H

        def last_dir(pairs_f, idx, L):
            Htr = last_embed([t for p in [pairs_f[i] for i in idx] for t in p], L)
            return unit((Htr[0::2] - Htr[1::2]).mean(0))

        v_ctrl = last_dir(pairs["negation"], tr["negation"], Lc)
        v_cert = last_dir(pairs["certainty"], tr["certainty"], Lc)
        with torch.no_grad():
            mean_norm = float(model(torch.tensor([tok("The meeting went")["input_ids"]], device=a.device),
                                    output_hidden_states=True).hidden_states[Lc].float()[0, -1].norm())
        nrng = np.random.default_rng(7)
        v_null = unit(nrng.standard_normal(v_ctrl.shape[0]))

        def add_hook(vec, alpha):
            if vec is None or alpha == 0.0:
                return None
            tv = torch.tensor(vec, dtype=torch.bfloat16, device=a.device)

            def hook(module, inp, output):
                def add(h):
                    h = h.clone(); dd = (alpha * mean_norm) * tv
                    h[:, -1, :] = h[:, -1, :] + dd[None, :] if h.ndim == 3 else h[-1, :] + dd
                    return h
                return (add(output[0]),) + tuple(output[1:]) if isinstance(output, tuple) else add(output)
            return layer_obj.register_forward_hook(hook)

        prompts = []
        for i in te["negation"]:
            p = pairs["negation"][i][0]
            nn, ad = p[4:-1].split(" is ", 1)
            prompts.append((f"The {nn} is", ad))
        gen_prompts = prompts[: a.gen_prompts]

        def probe_at(vec, alpha, prompt_list):
            gaps, pnot, padj, argmaxes = [], [], [], []
            for pre, ad in prompt_list:
                ids = tok(pre, return_tensors="pt").input_ids.to(a.device)
                handle = add_hook(vec, alpha)
                try:
                    with torch.no_grad():
                        lg = model(ids).logits[0, -1].float()
                finally:
                    if handle is not None:
                        handle.remove()
                pt = tok(" " + ad, add_special_tokens=False)["input_ids"][0]
                nt = tok(" not", add_special_tokens=False)["input_ids"][0]
                pr = torch.softmax(lg, dim=-1)
                gaps.append(float(lg[pt] - lg[nt]))
                pnot.append(float(pr[nt])); padj.append(float(pr[pt]))
                argmaxes.append(tok.decode([int(lg.argmax())]).strip())
            return {"gap": float(np.mean(gaps)), "p_not": float(np.mean(pnot)),
                    "p_adj": float(np.mean(padj)), "argmax": argmaxes}

        curves = {}
        for nm, vec in (("real", v_ctrl), ("null", v_null), ("wrong_certainty", v_cert)):
            rows = [probe_at(vec, al, prompts) for al in alphas]
            curves[nm] = {"gap": [r["gap"] for r in rows],
                          "p_not": [r["p_not"] for r in rows],
                          "p_adj": [r["p_adj"] for r in rows]}
        op_idx = int(np.argmax(curves["real"]["gap"]))
        op_alpha = alphas[op_idx]
        base_idx = min(range(len(alphas)), key=lambda i: abs(alphas[i]))

        def gen(vec, alpha, prompt_list):
            outs = []
            for pre, ad in prompt_list:
                ids = tok(pre, return_tensors="pt").input_ids.to(a.device)
                handle = add_hook(vec, alpha)
                try:
                    with torch.no_grad():
                        o = model.generate(ids, max_new_tokens=a.max_new, do_sample=False,
                                           pad_token_id=tok.eos_token_id)
                finally:
                    if handle is not None:
                        handle.remove()
                txt = tok.decode(o[0, ids.shape[1]:], skip_special_tokens=True).strip()
                outs.append({"prefix": pre, "adj": ad, "text": txt,
                             "negation": bool(NEG_RE.search(txt)),
                             "affirmative": bool(re.search(r"\b" + re.escape(ad) + r"\b", txt.lower()))})
            return outs

        gen_res = {}
        for cond, vec, alpha in (("baseline", None, 0.0),
                                 ("plus_op", v_ctrl, op_alpha),
                                 ("minus_op", v_ctrl, -op_alpha),
                                 ("null_op", v_null, op_alpha)):
            outs = gen(vec, alpha, gen_prompts)
            gen_res[cond] = {
                "alpha": alpha,
                "frac_negation": float(np.mean([o["negation"] for o in outs])),
                "frac_affirmative": float(np.mean([o["affirmative"] for o in outs])),
                "samples": outs[:3],
            }

        results[key] = {
            "model": name, "n_layers": nl, "ctrl_layer": Lc, "n_prompts": len(prompts),
            "alphas": alphas, "curves": curves, "op_alpha": op_alpha,
            "generation": gen_res,
            "note": "gap = logit(' adj') - logit(' not'); +v_ctrl is affirmative-ward",
        }
        (out / f"neg_decode_{key}.json").write_text(json.dumps(results[key], indent=2))

        c = curves
        print(f"  op_alpha {op_alpha:+.1f}   baseline gap {c['real']['gap'][base_idx]:.2f}   "
              f"max real gap {max(c['real']['gap']):.2f}   (at op {c['real']['gap'][op_idx]:.2f})")
        print(f"  gap@op: real {c['real']['gap'][op_idx]:+.2f}  null {c['null']['gap'][op_idx]:+.2f}  "
              f"wrong {c['wrong_certainty']['gap'][op_idx]:+.2f}")
        print(f"  P(adj)@op: real {c['real']['p_adj'][op_idx]:.3f}  null {c['null']['p_adj'][op_idx]:.3f}  "
              f"wrong {c['wrong_certainty']['p_adj'][op_idx]:.3f}")
        for cond in ("baseline", "plus_op", "minus_op", "null_op"):
            g = gen_res[cond]
            print(f"  gen {cond:>10} a={g['alpha']:+.2f}: neg {g['frac_negation']:.2f} "
                  f"aff {g['frac_affirmative']:.2f}  e.g. {g['samples'][0]['text'][:38]!r}")
        print(flush=True)
        del model
        gc.collect()
        if "cuda" in a.device:
            torch.cuda.empty_cache()

    (out / "neg_decode_all.json").write_text(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
