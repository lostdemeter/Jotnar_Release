#!/usr/bin/env python3
"""Diagnose why a model separates pairs but does not steer.

For a model/layer, on the sentiment minimal pairs:

  1. tokenisation: decode the first differing token of each held-out pair and
     check whether it is a whole word (a meaningful next-token target);
  2. estimation site: v_mean (mean-pooled) vs v_last (last-token);
  3. transfer and causal shift/sign for each v;
  4. readout alignment: g = d(gap)/d h at the injection site, and
     cos(v, g), |g.v|/||g|| (how much a unit v moves the next-token gap).

If v_last steers but v_mean does not, the failure is estimation site. If neither
steers and cos(v,g) is low, the direction is misaligned with the readout. If the
differing tokens are not words, the causal test itself is invalid for that model.

    python llm/tools/diag_causal_site.py --model EleutherAI/pythia-1.4b --layer 14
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
sys.path.insert(0, str(HERE))

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"


def unit(v):
    return v / (np.linalg.norm(v) + 1e-30)


def common_prefix(a, b):
    i = 0
    while i < min(len(a), len(b)) and a[i] == b[i]:
        i += 1
    return a[:i], a[i] if i < len(a) else None, b[i] if i < len(b) else None


def get_layers(m):
    for path in ("model.layers", "gpt_neox.layers", "transformer.h", "model.decoder.layers"):
        obj, ok = m, True
        for part in path.split("."):
            if hasattr(obj, part):
                obj = getattr(obj, part)
            else:
                ok = False
                break
        if ok and hasattr(obj, "__len__"):
            return obj
    raise SystemExit("no layer list")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--layer", type=int, default=14)
    ap.add_argument("--train", type=float, default=0.75)
    ap.add_argument("--alphas", default="0.25,0.5")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(REPO / "target" / "diag"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    alphas = [float(x) for x in a.alphas.split(",")]
    L = a.layer

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).to(a.device).eval()
    layers = get_layers(model)
    pairs = json.loads((REPO / "demos/geometric-downcast/frames/minimal_pairs.json").read_text())["sentiment"]
    n = len(pairs); ntr = max(1, int(round(a.train * n)))
    tr, te = pairs[:ntr], pairs[ntr:]

    def hidden(ids_batch, mode):
        maxlen = max(len(x) for x in ids_batch)
        ids = torch.zeros((len(ids_batch), maxlen), dtype=torch.long)
        mask = torch.zeros((len(ids_batch), maxlen))
        for i, x in enumerate(ids_batch):
            ids[i, :len(x)] = torch.tensor(x); mask[i, :len(x)] = 1.0
        ids, mask = ids.to(a.device), mask.to(a.device)
        with torch.no_grad():
            hs = model(input_ids=ids, attention_mask=mask, output_hidden_states=True).hidden_states[L].float()
        if mode == "last":
            idx = mask.sum(1).long() - 1
            return hs[torch.arange(len(ids_batch)), idx].cpu().numpy()
        m = mask.clone(); m[:, 0] = 0.0
        return ((hs * m.unsqueeze(-1)).sum(1) / m.sum(1, keepdim=True).clamp(min=1)).cpu().numpy()

    flat = [t for p in tr for t in p]
    v_mean = unit((hidden([tok(t)["input_ids"] for t in flat], "mean")[0::2]
                   - hidden([tok(t)["input_ids"] for t in flat], "mean")[1::2]).mean(0))
    v_last = unit((hidden([tok(t)["input_ids"] for t in flat], "last")[0::2]
                   - hidden([tok(t)["input_ids"] for t in flat], "last")[1::2]).mean(0))

    def transfer(v):
        d = [v @ (hidden([tok(p)["input_ids"]], "last")[0] - hidden([tok(q)["input_ids"]], "last")[0]) for p, q in te]
        return float(np.mean([x > 0 for x in d]))

    # ---- tokenisation of the causal target --------------------------------
    prompts, toks = [], []
    for p, q in te:
        pids, qids = tok(p)["input_ids"], tok(q)["input_ids"]
        pre, pt, qt = common_prefix(pids, qids)
        if pt is not None and qt is not None and pre:
            prompts.append((pre, pt, qt))
            toks.append((tok.decode([pt]).strip(), tok.decode([qt]).strip()))
    word = [bool(re.fullmatch(r"[A-Za-z]+", x)) and bool(re.fullmatch(r"[A-Za-z]+", y)) for x, y in toks]
    tokstats = {"n_pairs": len(toks), "whole_word_frac": float(np.mean(word)) if word else 0.0,
                "examples": toks[:10]}

    with torch.no_grad():
        probe = torch.tensor([tok("The meeting went")["input_ids"]], device=a.device)
        mean_norm = float(model(probe, output_hidden_states=True).hidden_states[L].float()[0, -1].norm())

    def gap(prefix, pt, nt, v, alpha, capture=False):
        ids = torch.tensor([prefix], device=a.device)
        handle = None
        cap = {}
        if v is not None and alpha != 0.0:
            tv = torch.tensor(v, dtype=torch.bfloat16, device=a.device)

            def hook(module, inp, output):
                def add(h):
                    h = h.clone(); d = (alpha * mean_norm) * tv
                    h[:, -1, :] = h[:, -1, :] + d[None, :] if h.ndim == 3 else h[-1, :] + d
                    return h
                return (add(output[0]),) + tuple(output[1:]) if isinstance(output, tuple) else add(output)
            handle = layers[L - 1].register_forward_hook(hook)
        ch = None
        if capture:
            def caphook(module, inp, output):
                hs = output[0] if isinstance(output, tuple) else output
                hs.retain_grad(); cap["h"] = hs
                return output
            ch = layers[L - 1].register_forward_hook(caphook)
        try:
            logits = model(ids).logits[0, -1]
            g = float(logits[pt] - logits[nt])
            grad = None
            if capture:
                g_t = logits[pt] - logits[nt]
                g_t.backward()
                grad = cap["h"].grad[0, -1].float().cpu().numpy()
        finally:
            if handle is not None: handle.remove()
            if ch is not None: ch.remove()
        return g, grad

    def causal(v):
        shifts, ok = [], []
        for al in alphas:
            for pre, pt, nt in prompts:
                g0, _ = gap(pre, pt, nt, None, 0.0)
                gp, _ = gap(pre, pt, nt, v, +al)
                gm, _ = gap(pre, pt, nt, v, -al)
                shifts.append(((gp - g0) - (gm - g0)) / 2)
                ok.append((gp - g0) > 0 and (gm - g0) < 0)
        return float(np.mean(shifts)), float(np.mean(ok))

    # ---- readout alignment ------------------------------------------------
    aligns = []
    for pre, pt, nt in prompts:
        _, grad = gap(pre, pt, nt, None, 0.0, capture=True)
        if grad is not None:
            aligns.append((float(v_mean @ grad) / (np.linalg.norm(grad) + 1e-30),
                           float(v_last @ grad) / (np.linalg.norm(grad) + 1e-30),
                           float(np.linalg.norm(grad))))
    am = np.array(aligns) if aligns else np.zeros((1, 3))

    result = {
        "model": a.model, "layer": L,
        "tokenisation": tokstats,
        "v_mean": {"transfer": transfer(v_mean), "causal": causal(v_mean)},
        "v_last": {"transfer": transfer(v_last), "causal": causal(v_last)},
        "cos_vmean_vlast": float(v_mean @ v_last),
        "readout_alignment": {
            "cos_vmean_grad_mean": float(np.mean(am[:, 0])),
            "cos_vlast_grad_mean": float(np.mean(am[:, 1])),
            "grad_norm_mean": float(np.mean(am[:, 2])),
        },
        "note": "cos > 0 means the direction points along the gap-increasing gradient",
    }
    (out / f"diag_{a.model.split('/')[-1]}_L{L}.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
