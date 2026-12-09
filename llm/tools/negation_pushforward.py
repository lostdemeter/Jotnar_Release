#!/usr/bin/env python3
"""Gauge-fixed pushforward: does the frame direction lie along the DECISION gradient?

A connection (Procrustes or Jacobian) carries every tangent direction, so "does the
frame transport?" is true for any contrast by construction (6bc). The gauge-fixed
question is functional: push a direction forward to the DECISION and ask whether it
moves it. The network's own pushforward is the decision gradient

    g(h) = logit(" adj") - logit(" not")   at the decision site
    grad = dK g / dh                      (d x 1, fixed by the network)

We project the frame and null directions onto grad:
  - v_last(negation)  = causal half -> should align with grad
  - v_mean(negation)  = specific half (certainty removed) -> the two-site split says it should NOT
  - v_last(certainty / tense / number / content-swap / random) -> cross-frame / null

If v_last(negation) aligns and the nulls do not, the causal direction is functionally
specific and gauge-fixed. If everything aligns, nothing is specific.

    python llm/tools/negation_pushforward.py --models qwen25-1.5b-instruct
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


def frame_pairs(frame):
    rng = np.random.default_rng(11)
    if frame == "negation":
        return [(f"The {n} is {ad}.", f"The {n} is not {ad}.") for n in NOUNS for ad in ADJ]
    if frame == "certainty":
        return [(f"It is certain that the {n} is {ad}.", f"It is possible that the {n} is {ad}.")
                for n in NOUNS for ad in ADJ]
    if frame == "tense":
        return [(f"The {n} walks.", f"The {n} walked.") for n in NOUNS]
    if frame == "number":
        return [(f"The {n} is here.", f"The {n}s are here.") for n in NOUNS]
    if frame == "content":
        out = []
        for n in NOUNS:
            n2 = NOUNS[(NOUNS.index(n) + 1) % len(NOUNS)]
            out += [(f"The {n} is {ad}.", f"The {n2} is {ad}.") for ad in ADJ]
        return out
    if frame == "random":
        base = [f"The {n} is {ad}." for n in NOUNS for ad in ADJ]
        perm = rng.permutation(len(base))
        return [(base[i], base[(perm[i] + 1) % len(base)]) for i in range(len(base))]
    raise ValueError(frame)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", default="qwen25-1.5b-instruct")
    ap.add_argument("--ctrl-frac", type=float, default=0.6)
    ap.add_argument("--n-prompts", type=int, default=24)
    ap.add_argument("--frames", default="negation,certainty,tense,number,content,random")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(REPO / "target" / "negation-pushforward"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    frames = [x.strip() for x in a.frames.split(",") if x.strip()]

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

        def last_states(texts):
            H = np.zeros((len(texts), model.config.hidden_size), dtype=np.float64)
            with torch.no_grad():
                for i in range(0, len(texts), 16):
                    enc = tok(texts[i:i + 16], return_tensors="pt", padding=True, truncation=True,
                              max_length=128).to(a.device)
                    hs = model(**enc, output_hidden_states=True).hidden_states[Lc].float()
                    idx = enc["attention_mask"].sum(1).long() - 1
                    H[i:i + len(enc["input_ids"])] = hs[torch.arange(len(enc["input_ids"])), idx].cpu().numpy()
            return H

        # directions per frame at Lc: last-token difference (and mean for negation)
        dr = {}
        for f in frames:
            ps = frame_pairs(f)
            rng = np.random.default_rng(0)
            sel = rng.choice(len(ps), size=min(a.n_prompts, len(ps)), replace=False)
            sel = np.sort(sel)
            Hs = last_states([t for i in sel for t in ps[i]])
            dr[f] = unit((Hs[0::2] - Hs[1::2]).mean(0))
        # negation mean-pooled difference, certainty removed (the specific half)
        neg = frame_pairs("negation")

        def mean_states(texts):
            H = np.zeros((len(texts), model.config.hidden_size), dtype=np.float64)
            with torch.no_grad():
                for i in range(0, len(texts), 16):
                    enc = tok(texts[i:i + 16], return_tensors="pt", padding=True, truncation=True,
                              max_length=128).to(a.device)
                    hs = model(**enc, output_hidden_states=True).hidden_states[Lc].float()
                    m = enc["attention_mask"].float(); m[:, 0] = 0.0; m[:, -1] = 0.0
                    H[i:i + len(enc["input_ids"])] = ((hs * m.unsqueeze(-1)).sum(1) /
                                                      m.sum(1, keepdim=True).clamp(min=1)).cpu().numpy()
            return H
        allneg = [t for p in neg for t in p]
        Hm = mean_states(allneg); Dm = Hm[0::2] - Hm[1::2]
        mean_neg = unit(Dm.mean(0))
        cert = frame_pairs("certainty")
        Hc = mean_states([t for p in cert for t in p]); Dc = Hc[0::2] - Hc[1::2]
        mean_cert = unit(Dc.mean(0))
        dr["negation_mean_spec"] = unit(mean_neg - (mean_neg @ mean_cert) * mean_cert)

        # decision pushforward: directional derivative of g = logit(adj)-logit(not) along v,
        # at the decision site (last-token, layer Lc), via finite differences.
        with torch.no_grad():
            mean_norm = float(model(torch.tensor([tok("The meeting went")["input_ids"]], device=a.device),
                                    output_hidden_states=True).hidden_states[Lc].float()[0, -1].norm())

        def g_at(ids, adj_id, not_id, vec, alpha):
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
            return float(lg[adj_id] - lg[not_id])

        prompts_g = []
        for i in range(min(a.n_prompts, len(neg))):
            p = neg[i][0]
            nn, ad = p[4:-1].split(" is ", 1)
            ids = tok(f"The {nn} is", return_tensors="pt").input_ids.to(a.device)
            prompts_g.append((ids,
                              tok(" " + ad, add_special_tokens=False)["input_ids"][0],
                              tok(" not", add_special_tokens=False)["input_ids"][0]))
        margins = [g_at(ids, ai, ni, None, 0.0) for ids, ai, ni in prompts_g]
        alpha = 0.2
        effects = {}
        for f, v in dr.items():
            ds = [(g_at(ids, ai, ni, v, +alpha) - g_at(ids, ai, ni, v, -alpha)) / (2 * alpha * mean_norm)
                  for ids, ai, ni in prompts_g]
            effects[f] = float(np.mean(ds))
        base_eff = effects.get("negation", 1.0)
        gnorm = float(np.mean([abs(x) for x in effects.values()]))

        proj = {f: effects[f] for f in effects}
        results[key] = {"model": name, "n_layers": nl, "layer": Lc,
                        "effect_per_unit": proj,
                        "effect_ratio_to_negation_last": {f: effects[f] / (base_eff + 1e-30) for f in effects},
                        "mean_margin": float(np.mean(margins)), "mean_norm": mean_norm}
        (out / f"neg_push_{key}.json").write_text(json.dumps(results[key], indent=2))

        print(f"  mean margin {np.mean(margins):+.2f}   dg/dv (per unit, x1e3):")
        for f in ("negation", "negation_mean_spec", "certainty", "tense", "number", "content", "random"):
            if f in effects:
                print(f"    {f:>20}: {effects[f]*1e3:+7.3f}   (ratio {effects[f]/base_eff:+.2f})", flush=True)
        del model
        gc.collect()
        if "cuda" in a.device:
            torch.cuda.empty_cache()

    (out / "neg_push_all.json").write_text(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
