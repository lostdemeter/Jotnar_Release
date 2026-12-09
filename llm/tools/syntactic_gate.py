#!/usr/bin/env python3
"""Gate the matched syntactic pairs at a deeper layer with pairwise refs.

Grammar is rule-governed style. The matched pairs are the rules (same clause, one
controlled change). Gate them at L14 and L22 with PAIRWISE specificity (remove the
other three syntactic directions from v_f, then measure the residual's cross).

  frames: certainty, tense, number, negation
  pair sets: matched (lexically controlled) and original
  layers: 14, 22

    python llm/tools/syntactic_gate.py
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
import frame_battery as fb

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
FRAMES = ("certainty", "tense", "number", "negation")
NOUNS = ["cat", "dog", "book", "car", "tree", "bird", "door", "cup",
         "chair", "lamp", "pen", "phone"]
ADJ = ["open", "quiet", "ready", "clean", "warm", "bright"]


def unit(v):
    return v / (np.linalg.norm(v) + 1e-30)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--layers", default="14,22")
    ap.add_argument("--alphas", default="0.25,0.5")
    ap.add_argument("--nulls", type=int, default=5)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(REPO / "target" / "syntactic-gate"))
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

    def embed(texts, L):
        H = np.zeros((len(texts), model.config.hidden_size), dtype=np.float64)
        with torch.no_grad():
            for i in range(0, len(texts), 16):
                chunk = texts[i:i + 16]
                enc = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=128).to(a.device)
                hs = model(**enc, output_hidden_states=True).hidden_states[L].float()
                m = enc["attention_mask"].float(); m[:, 0] = 0.0; m[:, -1] = 0.0
                H[i:i + len(chunk)] = ((hs * m.unsqueeze(-1)).sum(1) / m.sum(1, keepdim=True).clamp(min=1)).cpu().numpy()
        return H

    style = json.loads((REPO / "demos/geometric-downcast/style/texts.json").read_text())
    v1 = fb.sentence_pairs(style)
    original = {
        "certainty": [(f"It is certain that {b}.", f"It is possible that {b}.") for b in fb.BASES],
        "tense": v1["tense"],
        "number": v1["number"],
        "negation": [(f"It is true that {b}.", f"It is not true that {b}.") for b in fb.BASES],
    }
    matched = {
        "tense": [(f"The {n} walks.", f"The {n} walked.") for n in NOUNS],
        "number": [(f"The {n} is here.", f"The {n}s are here.") for n in NOUNS],
        "negation": [(f"The {n} is {ad}.", f"The {n} is not {ad}.") for n in NOUNS for ad in ADJ],
        "certainty": [(f"It is certain that the {n} is {ad}.", f"It is possible that the {n} is {ad}.")
                      for n in NOUNS for ad in ADJ],
    }

    def build(pairset, L):
        dirs, test = {}, {}
        for f in FRAMES:
            ps = pairset[f]; n = len(ps); ntr = max(1, int(round(0.75 * n)))
            flat = [t for p in ps[:ntr] for t in p]
            H = embed(flat, L)
            dirs[f] = unit((H[0::2] - H[1::2]).mean(0))
            te = ps[ntr:]
            Hte = embed([t for p in te for t in p], L)
            test[f] = {"pairs": te, "pos": Hte[0::2], "neg": Hte[1::2]}
        return dirs, test

    with torch.no_grad():
        probe = torch.tensor([tok("The meeting went")["input_ids"]], device=a.device)
        mean_norm = float(model(probe, output_hidden_states=True).hidden_states[layers[0]].float()[0, -1].norm())

    def common_prefix(a_, b_):
        i = 0
        while i < min(len(a_), len(b_)) and a_[i] == b_[i]:
            i += 1
        return a_[:i], a_[i] if i < len(a_) else None, b_[i] if i < len(b_) else None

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

    def gate(dirs, test, f, L, rng):
        T = test[f]; d = T["pos"] - T["neg"]
        transfer = float(np.mean([dirs[f] @ x > 0 for x in d]))
        same = []
        for i in range(len(d)):
            a_ = T["pos"][i] - (T["pos"][i] @ dirs[f]) * dirs[f]
            b_ = T["neg"][i] - (T["neg"][i] @ dirs[f]) * dirs[f]
            same.append(float(a_ @ b_ / (np.linalg.norm(a_) * np.linalg.norm(b_) + 1e-30)))
        content = float(np.mean(same))
        r = dirs[f].copy()
        for g in FRAMES:
            if g != f:
                r = r - (r @ dirs[g]) * dirs[g]
        r = unit(r)
        cross_r = max(float(np.mean([r @ x > 0 for x in (test[g]["pos"] - test[g]["neg"])])) for g in FRAMES if g != f)
        prompts = []
        for p, q in T["pairs"]:
            pre, pt, nt = common_prefix(tok(p)["input_ids"], tok(q)["input_ids"])
            if pt is not None and nt is not None and pre:
                prompts.append((pre, pt, nt))
        if prompts:
            base = [gap(pre, pt, nt, None, 0.0, L, mean_norm) for pre, pt, nt in prompts]
            shifts, ok = [], []
            for al in alphas:
                for (pre, pt, nt), g0 in zip(prompts, base):
                    gp = gap(pre, pt, nt, dirs[f], +al, L, mean_norm) - g0
                    gm = gap(pre, pt, nt, dirs[f], -al, L, mean_norm) - g0
                    shifts.append((gp - gm) / 2); ok.append(gp > 0 and gm < 0)
            cs, cn = float(np.mean(shifts)), float(np.mean(ok))
            nulls = []
            for _ in range(a.nulls):
                nv = unit(rng.standard_normal(dirs[f].shape[0]))
                ns, _ = None, None
                nsh = []
                for (pre, pt, nt), g0 in zip(prompts, base):
                    gp = gap(pre, pt, nt, nv, +alphas[0], L, mean_norm) - g0
                    gm = gap(pre, pt, nt, nv, -alphas[0], L, mean_norm) - g0
                    nsh.append((gp - gm) / 2)
                nulls.append(float(np.mean(nsh)))
            nm = float(np.mean(nulls))
            pass_null = abs(nm) <= 0.5 * max(abs(cs), 1e-6)
        else:
            cs = cn = nm = None; pass_null = False
        verdict = (transfer >= 0.9 and content >= 0.9 and cross_r <= 0.6
                   and cn is not None and cn >= 0.9 and pass_null)
        return {"transfer": transfer, "content": content, "orth_cross": cross_r,
                "causal_shift": cs, "causal_sign": cn, "null_shift": nm, "verdict": bool(verdict)}

    rng = np.random.default_rng(0)
    result = {"model": a.model, "layers": layers, "sets": {}}
    for setname, pairset in (("original", original), ("matched", matched)):
        result["sets"][setname] = {}
        for L in layers:
            dirs, test = build(pairset, L)
            mm = float(model(probe, output_hidden_states=True).hidden_states[L].float()[0, -1].norm())
            result["sets"][setname][str(L)] = {f: gate(dirs, test, f, L, rng) for f in FRAMES}
    (out / f"syn_gate_{a.model.split('/')[-1]}.json").write_text(json.dumps(result, indent=2))

    for setname in ("original", "matched"):
        for L in layers:
            print(f"\n== {setname} L{L} ==")
            for f in FRAMES:
                r = result["sets"][setname][str(L)][f]
                print(f"  {f:10s} trans {r['transfer']:.2f} cont {r['content']:.2f} "
                      f"orthx {r['orth_cross']:.2f} caus {r['causal_sign']} null {r['null_shift']} -> {r['verdict']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
