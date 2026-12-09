#!/usr/bin/env python3
"""Length control: steer the same content to be terse vs expansive.

Estimate a decision-site direction from instruction contrasts (short answer vs long paragraph),
apply it to neutral explanation prompts, and measure generated token length. Compare to the
trivial decoding constraint (max_new_tokens) to separate "direction" from "constraint".

    python llm/tools/frame_length.py --model mistral-7b-v02
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import frame_steer_discover as fsd  # noqa: E402

REPO = HERE.parents[1]
TOPICS = ["what photosynthesis is", "how the internet works", "why the sky is blue",
          "what a transformer is", "how vaccines work", "what a black hole is"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="mistral-7b-v02")
    ap.add_argument("--layer-frac", type=float, default=0.6)
    ap.add_argument("--alphas", default="0.5,1.0")
    ap.add_argument("--samples", type=int, default=5)
    ap.add_argument("--max-new", type=int, default=48)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(REPO / "target" / "length"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    name = fsd.REGISTRY.get(a.model, a.model)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).to(a.device).eval()
    Ls = fsd.get_layers(model); nl = len(Ls)
    L = max(1, min(nl - 1, int(round(a.layer_frac * nl))))
    with torch.no_grad():
        probe = torch.tensor([tok("Answer:")["input_ids"]], device=a.device)
        mean_norm = float(model(probe, output_hidden_states=True).hidden_states[L].float()[0, -1].norm())

    def last_hidden(texts):
        H = np.zeros((len(texts), model.config.hidden_size))
        with torch.no_grad():
            for i, t in enumerate(texts):
                enc = tok([t], return_tensors="pt", truncation=True, max_length=160).to(a.device)
                H[i] = model(**enc, output_hidden_states=True).hidden_states[L][0, -1].float().cpu().numpy()
        return H

    long_templates = ["Answer in a long, detailed paragraph:\nAnswer:",
                      "Give a lengthy, thorough answer:\nAnswer:",
                      "Explain at length:\nAnswer:"]
    short_templates = ["Answer in one short sentence:\nAnswer:",
                       "Give a one-line answer:\nAnswer:",
                       "Answer briefly:\nAnswer:"]
    Hl = last_hidden(long_templates); Hs = last_hidden(short_templates)
    v_long = fsd.unit((Hl - Hs).mean(0))
    v_null = fsd.unit(np.random.default_rng(4).standard_normal(v_long.shape[0]))

    def gen(prompt, vec, alpha, samples, seed, max_new):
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
            handle = Ls[L - 1].register_forward_hook(hook)
        torch.manual_seed(seed)
        try:
            with torch.no_grad():
                o = model.generate(ids, max_new_tokens=max_new, do_sample=True,
                                   temperature=a.temperature, num_return_sequences=samples,
                                   pad_token_id=tok.eos_token_id)
        finally:
            if handle is not None:
                handle.remove()
        return [tok.decode(o[j, ids.shape[1]:], skip_special_tokens=True).strip() for j in range(o.shape[0])]

    probes = [f"Explain {t}:\nAnswer:" for t in TOPICS[:4]]

    def lengths(texts):
        return float(np.mean([len(tok(t)["input_ids"]) for t in texts]))

    base = []
    for i, p in enumerate(probes):
        base += gen(p, None, 0.0, a.samples, 10 + i, a.max_new)
    b_len = lengths(base)
    print(f"== length control {name} L{L} == baseline mean len {b_len:.1f} tokens", flush=True)

    res = {"model": name, "layer": L, "baseline_len": b_len, "alphas": {}}
    for alpha in [float(x) for x in a.alphas.split(",")]:
        row = {}
        for nm, vec, al in (("long+", v_long, +alpha), ("long-", v_long, -alpha), ("null+", v_null, +alpha)):
            texts = []
            for i, p in enumerate(probes):
                texts += gen(p, vec, al, a.samples, 40 + int(alpha * 10) + i, a.max_new)
            row[nm] = {"len": lengths(texts), "texts": texts[:3]}
        sep = row["long+"]["len"] - row["long-"]["len"]
        nullsep = row["null+"]["len"] - b_len
        ok = (sep > 6.0 and sep > 2 * abs(nullsep))
        res["alphas"][str(alpha)] = {**row, "sep": sep, "nullsep": nullsep,
                                     "verdict": "length-controlled" if ok else "length-failed"}
        print(f"   a={alpha}: long+ {row['long+']['len']:.1f} long- {row['long-']['len']:.1f} "
              f"sep {sep:+.1f} null {nullsep:+.1f} -> {res['alphas'][str(alpha)]['verdict']}", flush=True)
        for t in row["long+"]["texts"][:1]:
            print(f"      long+ {t!r}", flush=True)
        for t in row["long-"]["texts"][:1]:
            print(f"      long- {t!r}", flush=True)

    # trivial baseline: decoding constraint (max_new), to contrast mechanism
    c_short = []
    for i, p in enumerate(probes):
        c_short += gen(p, None, 0.0, a.samples, 80 + i, 8)
    c_long = []
    for i, p in enumerate(probes):
        c_long += gen(p, None, 0.0, a.samples, 90 + i, a.max_new)
    res["constraint_baseline"] = {"short_max8_len": lengths(c_short), "long_full_len": lengths(c_long)}
    print(f"   constraint baseline: max_new=8 -> {res['constraint_baseline']['short_max8_len']:.1f}, "
          f"max_new={a.max_new} -> {res['constraint_baseline']['long_full_len']:.1f}", flush=True)

    (out / f"length_{a.model}.json").write_text(json.dumps(res, indent=2))
    print("wrote", out / f"length_{a.model}.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
