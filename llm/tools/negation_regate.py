#!/usr/bin/env python3
"""Re-gate negation specificity with an expanded pair set.

The two-site gate refused at orth cross 0.67 (bar 0.60), but the binding frame
(number) had only 3 held-out pairs, so 0.67 was 2/3 examples. This re-runs the
gate with 40 nouns (10 held-out pairs for tense/number) and compares three
specificity constructions that differ only in which other-frame means are
removed from the negation mean direction:

  resid_all          : remove certainty, tense, number
  remove_cert_only   : remove certainty only
  remove_tense_number: remove tense and number only

No threshold moves: transfer/content >= 0.90, orth cross <= 0.60, causal >= 0.90,
null |shift| <= 0.5 * |causal shift|.

    python llm/tools/negation_regate.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
NOUNS = ["cat", "dog", "book", "car", "tree", "bird", "door", "cup", "chair", "lamp",
         "pen", "phone", "table", "window", "bottle", "key", "hat", "coat", "shoe", "bag",
         "map", "clock", "plate", "bowl", "fork", "spoon", "towel", "shirt", "sock", "ring",
         "stick", "stone", "cloud", "river", "road", "wall", "field", "bridge", "garden", "ladder"]
ADJ = ["open", "quiet", "ready", "clean", "warm", "bright"]
SYNTAX = ("certainty", "tense", "number", "negation")
OTHERS = tuple(f for f in SYNTAX if f != "negation")


def unit(v):
    return v / (np.linalg.norm(v) + 1e-30)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--layers", default="14,16,18,22")
    ap.add_argument("--alphas", default="0.25,0.5")
    ap.add_argument("--nulls", type=int, default=5)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(REPO / "target" / "negation-regate"))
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

    def embed(texts, L, mode):
        H = np.zeros((len(texts), model.config.hidden_size), dtype=np.float64)
        with torch.no_grad():
            for i in range(0, len(texts), 16):
                enc = tok(texts[i:i + 16], return_tensors="pt", padding=True, truncation=True,
                          max_length=128).to(a.device)
                hs = model(**enc, output_hidden_states=True).hidden_states[L].float()
                if mode == "last":
                    idx = enc["attention_mask"].sum(1).long() - 1
                    H[i:i + len(enc["input_ids"])] = hs[torch.arange(len(enc["input_ids"])), idx].cpu().numpy()
                else:
                    m = enc["attention_mask"].float(); m[:, 0] = 0.0; m[:, -1] = 0.0
                    H[i:i + len(enc["input_ids"])] = ((hs * m.unsqueeze(-1)).sum(1) /
                                                      m.sum(1, keepdim=True).clamp(min=1)).cpu().numpy()
        return H

    pairs = {
        "tense": [(f"The {n} walks.", f"The {n} walked.") for n in NOUNS],
        "number": [(f"The {n} is here.", f"The {n}s are here.") for n in NOUNS],
        "negation": [(f"The {n} is {ad}.", f"The {n} is not {ad}.") for n in NOUNS for ad in ADJ],
        "certainty": [(f"It is certain that the {n} is {ad}.", f"It is possible that the {n} is {ad}.")
                      for n in NOUNS for ad in ADJ],
    }
    ntr = {f: max(1, int(round(0.75 * len(pairs[f])))) for f in pairs}
    test_sizes = {f: len(pairs[f]) - ntr[f] for f in pairs}

    data = {}
    for L in layers:
        d = {}
        for f in SYNTAX:
            ps = pairs[f]
            Htr = embed([t for p in ps[:ntr[f]] for t in p], L, "mean")
            Dtr = Htr[0::2] - Htr[1::2]
            Hte = embed([t for p in ps[ntr[f]:] for t in p], L, "mean")
            d[f] = {"Dtr": Dtr, "Dte": Hte[0::2] - Hte[1::2],
                    "pos": Hte[0::2], "neg": Hte[1::2], "mean": unit(Dtr.mean(0))}
        data[L] = d

    last_dir = {}
    for L in layers:
        ps = pairs["negation"]
        Hl = embed([t for p in ps[:ntr["negation"]] for t in p], L, "last")
        last_dir[L] = unit((Hl[0::2] - Hl[1::2]).mean(0))

    def causal(vec, L):
        ps = pairs["negation"]; prompts = []
        for p, q in ps[ntr["negation"]:]:
            n, ad = p[4:-1].split(" is ", 1)
            prompts.append((tok(f"The {n} is")["input_ids"],
                            tok(" " + ad, add_special_tokens=False)["input_ids"][0],
                            tok(" not", add_special_tokens=False)["input_ids"][0]))
        with torch.no_grad():
            mean_norm = float(model(torch.tensor([tok("The meeting went")["input_ids"]], device=a.device),
                                    output_hidden_states=True).hidden_states[L].float()[0, -1].norm())

        def gap(prefix, pt, nt, v, alpha):
            ids = torch.tensor([prefix], device=a.device); handle = None
            if v is not None and alpha != 0.0:
                tv = torch.tensor(v, dtype=torch.bfloat16, device=a.device)

                def hook(module, inp, output):
                    def add(h):
                        h = h.clone(); dd = (alpha * mean_norm) * tv
                        h[:, -1, :] = h[:, -1, :] + dd[None, :] if h.ndim == 3 else h[-1, :] + dd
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

        # subsample prompts for speed while keeping the sign estimate robust
        prompts = prompts[:24]
        base = [gap(pre, pt, nt, None, 0.0) for pre, pt, nt in prompts]
        shifts, ok = [], []
        for al in alphas:
            for (pre, pt, nt), g0 in zip(prompts, base):
                gp = gap(pre, pt, nt, vec, +al) - g0
                gm = gap(pre, pt, nt, vec, -al) - g0
                shifts.append((gp - gm) / 2); ok.append(gp > 0 and gm < 0)
        return float(np.mean(shifts)), float(np.mean(ok))

    causal_cache = {}
    for Lc in layers:
        cs, cn = causal(last_dir[Lc], Lc)
        rng = np.random.default_rng(1)
        nulls = [causal(unit(rng.standard_normal(last_dir[Lc].shape[0])), Lc)[0] for _ in range(a.nulls)]
        causal_cache[Lc] = (cs, cn, float(np.mean(nulls)))

    def direction(remove, L):
        v = data[L]["negation"]["mean"].copy()
        for g in remove:
            m = data[L][g]["mean"]; v = v - (v @ m) * m
        return unit(v)

    def gate(name, remove, Ls, Lc):
        d = data[Ls]; v = direction(remove, Ls)
        transfer = float(np.mean([v @ x > 0 for x in d["negation"]["Dte"]]))
        cross_frames = {g: float(np.mean([v @ x > 0 for x in d[g]["Dte"]])) for g in OTHERS}
        cross = max(cross_frames.values())
        same = []
        for i in range(len(d["negation"]["pos"])):
            aa = d["negation"]["pos"][i] - (d["negation"]["pos"][i] @ v) * v
            bb = d["negation"]["neg"][i] - (d["negation"]["neg"][i] @ v) * v
            same.append(float(aa @ bb / (np.linalg.norm(aa) * np.linalg.norm(bb) + 1e-30)))
        content = float(np.mean(same))
        cs, cn, nm = causal_cache[Lc]
        pass_null = abs(nm) <= 0.5 * max(abs(cs), 1e-6)
        verdict = (transfer >= 0.9 and content >= 0.9 and cross <= 0.6 and (cn or 0) >= 0.9 and pass_null)
        return {"name": name, "Ls": Ls, "Lc": Lc, "transfer": transfer, "content": content,
                "orth_cross": cross, "cross_frames": cross_frames,
                "causal_shift": cs, "causal_sign": cn, "null_shift": nm, "verdict": bool(verdict)}

    methods = {
        "resid_all": OTHERS,
        "remove_cert_only": ("certainty",),
        "remove_tense_number": ("tense", "number"),
    }
    grid = {}
    for name, remove in methods.items():
        for Ls in layers:
            for Lc in layers:
                grid[f"{name}|{Ls}/{Lc}"] = gate(name, remove, Ls, Lc)
    best = max(grid, key=lambda k: (grid[k]["verdict"], -grid[k]["orth_cross"],
                                    grid[k]["causal_sign"] or 0, grid[k]["content"]))
    result = {"model": a.model, "layers": layers, "nouns": len(NOUNS), "test_sizes": test_sizes,
              "grid": grid, "best": best, "best_result": grid[best],
              "note": "expanded-pair re-gate of negation specificity; thresholds unchanged"}
    (out / f"neg_regate_{a.model.split('/')[-1]}.json").write_text(json.dumps(result, indent=2))

    print("test sizes:", test_sizes)
    print(f"{'method':>20} {'Ls/Lc':>8} {'trans':>5} {'cont':>5} {'orth':>5} {'caus':>5} {'verdict':>7}")
    for k in grid:
        r = grid[k]; m, l = k.split("|")
        print(f"{m:>20} {l:>8} {r['transfer']:>5.2f} {r['content']:>5.2f} {r['orth_cross']:>5.2f} "
              f"{str(r['causal_sign']):>5} {str(r['verdict']):>7}")
    print(f"\nbest {best}: {grid[best]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
