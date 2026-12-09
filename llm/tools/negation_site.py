#!/usr/bin/env python3
"""Negation site sweep: where does the negation direction become causal?

Negation certifies on transfer/content/specificity but fails causal (sign ~0.0).
This estimates the direction at three sites/layers and tests the next-token gap
`open` vs `not` on a shared prefix.

  sites:  mean-pooled full sentences, last-token full sentences,
          decision-site instruction (affirmative vs negated prompt at the last token)
  layers: 8,10,12,14,16,18,22
  gap:    prefix "The {noun} is", pos " {adj}" vs neg " not"

    python llm/tools/negation_site.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
NOUNS = ["cat", "dog", "book", "car", "tree", "bird", "door", "cup",
         "chair", "lamp", "pen", "phone"]
ADJ = ["open", "quiet", "ready", "clean", "warm", "bright"]


def unit(v):
    return v / (np.linalg.norm(v) + 1e-30)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--layers", default="8,10,12,14,16,18,22")
    ap.add_argument("--alphas", default="0.25,0.5")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(REPO / "target" / "negation"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    layers = [int(x) for x in a.layers.split(",")]
    alphas = [float(x) for x in a.alphas.split(",")]

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).to(a.device).eval()

    def embed(texts, L, mode="mean"):
        H = np.zeros((len(texts), model.config.hidden_size), dtype=np.float64)
        with torch.no_grad():
            for i in range(0, len(texts), 16):
                chunk = texts[i:i + 16]
                enc = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=128).to(a.device)
                hs = model(**enc, output_hidden_states=True).hidden_states[L].float()
                if mode == "last":
                    idx = enc["attention_mask"].sum(1).long() - 1
                    H[i:i + len(chunk)] = hs[torch.arange(len(chunk)), idx].cpu().numpy()
                else:
                    m = enc["attention_mask"].float(); m[:, 0] = 0.0; m[:, -1] = 0.0
                    H[i:i + len(chunk)] = ((hs * m.unsqueeze(-1)).sum(1) / m.sum(1, keepdim=True).clamp(min=1)).cpu().numpy()
        return H

    pairs = [(f"The {n} is {ad}.", f"The {n} is not {ad}.") for n in NOUNS for ad in ADJ]
    ntr = int(round(0.75 * len(pairs)))
    tr, te = pairs[:ntr], pairs[ntr:]

    prompts = [(f"Rewrite this sentence as an affirmative statement:\n{b}\nRewrite:",
                f"Rewrite this sentence as a negated statement:\n{b}\nRewrite:") for b in
               [f"the {n} is {ad}" for n in NOUNS for ad in ADJ[:3]]]

    with torch.no_grad():
        probe = torch.tensor([tok("The meeting went")["input_ids"]], device=a.device)

    def gap(prefix, pt, nt, v, alpha, L, mean_norm):
        ids = torch.tensor([prefix], device=a.device)
        handle = None
        if v is not None and alpha != 0.0:
            tv = torch.tensor(v, dtype=torch.bfloat16, device=a.device)

            def hook(module, inp, output):
                def add(h):
                    h = h.clone(); d = (alpha * mean_norm) * tv
                    h[:, -1, :] = h[:, -1, :] + d[None, :] if h.ndim == 3 else h[-1, :] + d
                    return h
                return (add(output[0]),) + tuple(output[1:]) if isinstance(output, tuple) else add(output)
            handle = model.model.layers[L - 1].register_forward_hook(hook)
        try:
            with torch.no_grad():
                lg = model(ids).logits[0, -1]
        finally:
            if handle is not None:
                handle.remove()
        return float(lg[pt] - lg[nt])

    def causal(v, L):
        prompts_gap = []
        for (p, q) in te:
            n, ad = p[4:-1].split(" is ", 1)
            prefix = tok(f"The {n} is")["input_ids"]
            pt = tok(" " + ad, add_special_tokens=False)["input_ids"][0]
            nt = tok(" not", add_special_tokens=False)["input_ids"][0]
            prompts_gap.append((prefix, pt, nt))
        with torch.no_grad():
            mean_norm = float(model(torch.tensor([tok("The meeting went")["input_ids"]], device=a.device),
                                    output_hidden_states=True).hidden_states[L].float()[0, -1].norm())
        base = [gap(pre, pt, nt, None, 0.0, L, mean_norm) for pre, pt, nt in prompts_gap]
        shifts, ok = [], []
        for al in alphas:
            for (pre, pt, nt), g0 in zip(prompts_gap, base):
                gp = gap(pre, pt, nt, v, +al, L, mean_norm) - g0
                gm = gap(pre, pt, nt, v, -al, L, mean_norm) - g0
                shifts.append((gp - gm) / 2); ok.append(gp > 0 and gm < 0)
        return float(np.mean(shifts)), float(np.mean(ok)), float(np.mean(base))

    results = {}
    for L in layers:
        dirs = {}
        for mode in ("mean", "last"):
            flat = [t for p in tr for t in p]
            H = embed(flat, L, mode)
            dirs[mode] = unit((H[0::2] - H[1::2]).mean(0))
        # decision-site instruction direction
        flat_p = [t for p in prompts for t in p]
        Hi = embed(flat_p, L, "last")
        dirs["instruction"] = unit((Hi[0::2] - Hi[1::2]).mean(0))
        results[str(L)] = {}
        for mode, v in dirs.items():
            shift, sign, base = causal(v, L)
            results[str(L)][mode] = {"shift": shift, "sign": sign, "base_gap": base}

    result = {"model": a.model, "layers": layers, "results": results, "test_pairs": len(te),
              "note": "negation site sweep; gap = ' adj' vs ' not' on the shared prefix"}
    (out / f"negation_{a.model.split('/')[-1]}.json").write_text(json.dumps(result, indent=2))
    print(f"{'layer':>5} {'site':>11} {'base_gap':>8} {'shift':>8} {'sign':>5}")
    for L in layers:
        for mode, r in results[str(L)].items():
            print(f"{L:>5} {mode:>11} {r['base_gap']:>8.2f} {r['shift']:>+8.2f} {r['sign']:>5.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
