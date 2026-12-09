#!/usr/bin/env python3
"""Why does the second axis not survive composition? A causal diagnostic.

Candidates:
  (i)   weak realization : sentiment's design/content direction is just weak;
  (ii)  site mismatch     : the two axes steer best at different layers, but composition
                            applies both at the primary axis's chosen layer;
  (iii) interference      : adding the two directions cancels/overwrites the second.

For a layer sweep, estimate v_formality (design_register), v_sentiment (design and content),
and measure on each axis's own probe set:
  baseline, formality-alone, sentiment-alone (design/content),
  composed (formality + sentiment design/content), null (unit), null (x sqrt2).
Also report the cosine between the directions at each layer.

If sentiment-alone moves but composed does not -> interference (iii).
If sentiment-alone peaks at a different layer than formality -> site mismatch (ii).
If sentiment-alone is weak everywhere -> weak realization (i).

    python llm/tools/frame_compose_diag.py --model mistral-7b-v02 --layers 16,19,22
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import frame_steer_discover as fsd  # noqa: E402

REPO = HERE.parents[1]

BROAD_POS = set(fsd.POS) | {"enlightening", "inspiring", "magnificent", "exquisite",
    "breathtaking", "picturesque", "charming", "unforgettable", "exceptional", "must-see",
    "delicious", "splendid", "marvelous", "remarkable", "outstanding", "engaging",
    "enriching", "stunning", "glorious", "serene", "cozy", "inviting", "delightful",
    "vibrant", "superb", "fabulous", "wondrous", "breathtakingly", "radiant"}


def polarity_broad(text):
    w = re.findall(r"[a-z]+", text.lower())
    return sum(x in BROAD_POS for x in w) - sum(x in fsd.NEG for x in w)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="mistral-7b-v02")
    ap.add_argument("--layers", default="16,19,22")
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--probes", type=int, default=3)
    ap.add_argument("--samples", type=int, default=6)
    ap.add_argument("--max-new", type=int, default=16)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(REPO / "target" / "compose-diag"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    layers = [int(x) for x in a.layers.split(",")]
    name = fsd.REGISTRY.get(a.model, a.model)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    style = json.loads((REPO / "demos/geometric-downcast/frames/minimal_pairs.json").read_text())
    cfg_f = fsd.portfolio("formality", style)
    cfg_s = fsd.portfolio("sentiment", style)
    m_f, m_s = cfg_f["marker"], cfg_s["marker"]
    P_f = cfg_f["gen_prompts"][:a.probes]
    P_s = cfg_s["gen_prompts"][:a.probes]

    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).to(a.device).eval()
    Ls = fsd.get_layers(model); nl = len(Ls)

    def last_hidden(texts, layer):
        H = np.zeros((len(texts), model.config.hidden_size), dtype=np.float64)
        with torch.no_grad():
            for i in range(0, len(texts), 8):
                enc = tok(texts[i:i + 8], return_tensors="pt", padding=True, truncation=True,
                          max_length=220).to(a.device)
                hs = model(**enc, output_hidden_states=True).hidden_states[layer].float()
                ix = enc["attention_mask"].sum(1).long() - 1
                H[i:i + len(enc["input_ids"])] = hs[torch.arange(len(enc["input_ids"])), ix].cpu().numpy()
        return H

    def direction(pairs, layer):
        H = last_hidden([t for p in pairs for t in p], layer)
        return fsd.unit((H[0::2] - H[1::2]).mean(0))

    def gen(prompt, vec, alpha, mean_norm, layer, samples, seed=10):
        ids = tok(prompt, return_tensors="pt").input_ids.to(a.device)
        handle = None
        if vec is not None and alpha != 0.0:
            tv = torch.tensor(vec, dtype=torch.bfloat16, device=a.device)
            def hook(module, inp, output):
                def add(h):
                    h = h.clone(); d = (alpha * mean_norm) * tv
                    if h.ndim == 3:
                        h[:, -1, :] = h[:, -1, :] + d[None, :]
                    else:
                        h[-1, :] = h[-1, :] + d
                    return h
                return (add(output[0]),) + tuple(output[1:]) if isinstance(output, tuple) else add(output)
            handle = Ls[layer - 1].register_forward_hook(hook)
        torch.manual_seed(seed)
        try:
            with torch.no_grad():
                o = model.generate(ids, max_new_tokens=a.max_new, do_sample=True,
                                   temperature=a.temperature, num_return_sequences=samples,
                                   pad_token_id=tok.eos_token_id)
        finally:
            if handle is not None:
                handle.remove()
        return [tok.decode(o[i, ids.shape[1]:], skip_special_tokens=True).strip() for i in range(o.shape[0])]

    def cond(vec, alpha, mean_norm, layer, prompts, mk):
        texts = []
        for p in prompts:
            texts.extend(gen(p, vec, alpha, mean_norm, layer, a.samples))
        return float(np.mean([mk(t) for t in texts])), texts

    results = {"model": name, "alpha": a.alpha, "probes": a.probes, "samples": a.samples, "layers": {}}
    for L in layers:
        with torch.no_grad():
            probe = torch.tensor([tok("Write a short message.")["input_ids"]], device=a.device)
            mean_norm = float(model(probe, output_hidden_states=True).hidden_states[L].float()[0, -1].norm())
        v_f = direction(cfg_f["realizations"]["design_register"], L)
        v_sd = direction(cfg_s["realizations"]["design_review"], L)
        v_sc = direction(cfg_s["content_pairs"], L)
        u = fsd.unit(np.random.default_rng(3).standard_normal(v_f.shape[0]))
        conds = {"baseline": None, "formality": v_f, "sentiment_design": v_sd,
                 "sentiment_content": v_sc, "compose_design": v_f + v_sd,
                 "compose_content": v_f + v_sc, "null_unit": u, "null_2": u * np.sqrt(2.0)}
        cell = {"cos_f_sd": float(v_f @ v_sd), "cos_f_sc": float(v_f @ v_sc),
                "cos_sd_sc": float(v_sd @ v_sc), "means": {}}
        for cname, vec in conds.items():
            mf, tf = cond(vec, a.alpha, mean_norm, L, P_f, m_f)
            ms, ts = cond(vec, a.alpha, mean_norm, L, P_s, m_s)
            msb = float(np.mean([polarity_broad(t) for t in ts]))
            cell["means"][cname] = {"formality": mf, "sentiment": ms, "sentiment_broad": msb,
                                    "f_texts": tf, "s_texts": ts}
        results["layers"][str(L)] = cell
        b = cell["means"]
        print(f"\n== L{L}: cos(f, s_design) {cell['cos_f_sd']:+.2f}  cos(f, s_content) "
              f"{cell['cos_f_sc']:+.2f}  (n_layers {nl})", flush=True)
        print(f"   formality marker on P_f: base {b['baseline']['formality']:+.2f}  "
              f"f {b['formality']['formality']:+.2f}  comp_d {b['compose_design']['formality']:+.2f}  "
              f"null {b['null_unit']['formality']:+.2f}/{b['null_2']['formality']:+.2f}", flush=True)
        print(f"   sentiment marker on P_s (narrow): base {b['baseline']['sentiment']:+.2f}  "
              f"s_design {b['sentiment_design']['sentiment']:+.2f}  "
              f"s_content {b['sentiment_content']['sentiment']:+.2f}  "
              f"comp_d {b['compose_design']['sentiment']:+.2f}  "
              f"comp_c {b['compose_content']['sentiment']:+.2f}  "
              f"null {b['null_unit']['sentiment']:+.2f}/{b['null_2']['sentiment']:+.2f}", flush=True)
        print(f"   sentiment marker on P_s (broad):  base {b['baseline']['sentiment_broad']:+.2f}  "
              f"s_design {b['sentiment_design']['sentiment_broad']:+.2f}  "
              f"s_content {b['sentiment_content']['sentiment_broad']:+.2f}  "
              f"comp_d {b['compose_design']['sentiment_broad']:+.2f}  "
              f"comp_c {b['compose_content']['sentiment_broad']:+.2f}  "
              f"null {b['null_unit']['sentiment_broad']:+.2f}/{b['null_2']['sentiment_broad']:+.2f}", flush=True)

    (out / f"diag_{a.model}.json").write_text(json.dumps(results, indent=2))
    print("\nwrote", out / f"diag_{a.model}.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
