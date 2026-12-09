#!/usr/bin/env python3
"""Two-site composition: certify negation as (specific mean, causal last-token).

  v_spec (mean)  -> transfer, content, specificity on the negation pairs
  v_ctrl (last)  -> causal, null on the negation prompts

Sweep layers for each site; cross controls (wrong spec direction, wrong control
direction) must fail.

    python llm/tools/two_site_compose.py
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
NOUNS = ["cat", "dog", "book", "car", "tree", "bird", "door", "cup", "chair", "lamp", "pen", "phone"]
ADJ = ["open", "quiet", "ready", "clean", "warm", "bright"]
SYNTAX = ("certainty", "tense", "number", "negation")


def unit(v):
    return v / (np.linalg.norm(v) + 1e-30)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--layers", default="14,16,18,22")
    ap.add_argument("--alphas", default="0.25,0.5")
    ap.add_argument("--nulls", type=int, default=5)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(REPO / "target" / "two-site"))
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

    pairs = {
        "tense": [(f"The {n} walks.", f"The {n} walked.") for n in NOUNS],
        "number": [(f"The {n} is here.", f"The {n}s are here.") for n in NOUNS],
        "negation": [(f"The {n} is {ad}.", f"The {n} is not {ad}.") for n in NOUNS for ad in ADJ],
        "certainty": [(f"It is certain that the {n} is {ad}.", f"It is possible that the {n} is {ad}.")
                      for n in NOUNS for ad in ADJ],
    }
    ntr = {f: max(1, int(round(0.75 * len(pairs[f])))) for f in pairs}

    mean_dirs, mean_tests, last_dirs = {}, {}, {}
    for L in layers:
        mean_dirs[L], mean_tests[L], last_dirs[L] = {}, {}, {}
        for f in SYNTAX:
            ps = pairs[f]
            Htr = embed([t for p in ps[:ntr[f]] for t in p], L, "mean")
            mean_dirs[L][f] = unit((Htr[0::2] - Htr[1::2]).mean(0))
            Hte = embed([t for p in ps[ntr[f]:] for t in p], L, "mean")
            mean_tests[L][f] = Hte[0::2] - Hte[1::2]
            Hl = embed([t for p in ps[:ntr[f]] for t in p], L, "last")
            last_dirs[L][f] = unit((Hl[0::2] - Hl[1::2]).mean(0))

    def causal(vec, L, f):
        ps = pairs[f]
        prompts = []
        for p, q in ps[ntr[f]:]:
            if f == "negation":
                n, ad = p[4:-1].split(" is ", 1)
                prompts.append((tok(f"The {n} is")["input_ids"],
                                tok(" " + ad, add_special_tokens=False)["input_ids"][0],
                                tok(" not", add_special_tokens=False)["input_ids"][0]))
            else:
                pids, qids = tok(p)["input_ids"], tok(q)["input_ids"]
                i = 0
                while i < min(len(pids), len(qids)) and pids[i] == qids[i]:
                    i += 1
                if i < len(pids) and i < len(qids):
                    prompts.append((pids[:i], pids[i], qids[i]))
        if not prompts:
            return None, None
        with torch.no_grad():
            mean_norm = float(model(torch.tensor([tok("The meeting went")["input_ids"]], device=a.device),
                                    output_hidden_states=True).hidden_states[L].float()[0, -1].norm())

        def gap(prefix, pt, nt, v, alpha):
            ids = torch.tensor([prefix], device=a.device)
            handle = None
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

        base = [gap(pre, pt, nt, None, 0.0) for pre, pt, nt in prompts]
        shifts, ok = [], []
        for al in alphas:
            for (pre, pt, nt), g0 in zip(prompts, base):
                gp = gap(pre, pt, nt, vec, +al) - g0
                gm = gap(pre, pt, nt, vec, -al) - g0
                shifts.append((gp - gm) / 2); ok.append(gp > 0 and gm < 0)
        return float(np.mean(shifts)), float(np.mean(ok))

    def spec_with(v, f, L):
        ps = pairs[f]
        Hte = embed([t for p in ps[ntr[f]:] for t in p], L, "mean")
        pos, neg = Hte[0::2], Hte[1::2]
        transfer = float(np.mean([v @ (pos[i] - neg[i]) > 0 for i in range(len(pos))]))
        same = []
        for i in range(len(pos)):
            a_ = pos[i] - (pos[i] @ v) * v
            b_ = neg[i] - (neg[i] @ v) * v
            same.append(float(a_ @ b_ / (np.linalg.norm(a_) * np.linalg.norm(b_) + 1e-30)))
        content = float(np.mean(same))
        r = v.copy()
        for g in SYNTAX:
            if g != f:
                r = r - (r @ mean_dirs[L][g]) * mean_dirs[L][g]
        r = unit(r)
        cross = max(float(np.mean([r @ x > 0 for x in mean_tests[L][g]])) for g in SYNTAX if g != f)
        return {"transfer": transfer, "content": content, "orth_cross": cross}

    def composed(Ls, Lc, spec_frame="negation", ctrl_frame="negation"):
        s = spec_with(mean_dirs[Ls][spec_frame], "negation", Ls)
        cs, cn = causal(last_dirs[Lc][ctrl_frame], Lc, "negation")
        rng = np.random.default_rng(1); nulls = []
        for _ in range(a.nulls):
            nv = unit(rng.standard_normal(last_dirs[Lc][ctrl_frame].shape[0]))
            ns, _ = causal(nv, Lc, "negation")
            if ns is not None:
                nulls.append(ns)
        nm = float(np.mean(nulls)) if nulls else None
        pass_null = nm is None or abs(nm) <= 0.5 * max(abs(cs or 0), 1e-6)
        verdict = (s["transfer"] >= 0.9 and s["content"] >= 0.9 and s["orth_cross"] <= 0.6
                   and cn is not None and cn >= 0.9 and pass_null)
        return {"transfer": s["transfer"], "content": s["content"], "orth_cross": s["orth_cross"],
                "causal_shift": cs, "causal_sign": cn, "null_shift": nm, "verdict": bool(verdict)}

    grid = {f"{Ls}/{Lc}": composed(Ls, Lc) for Ls in layers for Lc in layers}
    passed = [k for k, r in grid.items() if r["verdict"]]
    best = max(grid, key=lambda k: (grid[k]["verdict"], grid[k]["causal_sign"] or 0, -grid[k]["orth_cross"]))
    Ls_b, Lc_b = [int(x) for x in best.split("/")]
    controls = {
        "wrong_spec (certainty direction on negation pairs)": composed(Ls_b, Lc_b, "certainty", "negation"),
        "wrong_ctrl (certainty direction on negation prompts)": composed(Ls_b, Lc_b, "negation", "certainty"),
    }
    result = {"model": a.model, "layers": layers, "grid": grid, "passed": passed, "best": best,
              "best_result": grid[best], "controls": controls,
              "note": "two-site negation: mean specificity + last-token control; cross controls must fail"}
    (out / f"two_site_{a.model.split('/')[-1]}.json").write_text(json.dumps(result, indent=2))
    for k, r in grid.items():
        print(f"{k:>7} trans {r['transfer']:.2f} cont {r['content']:.2f} orth {r['orth_cross']:.2f} "
              f"caus {str(r['causal_sign']):>4s} -> {r['verdict']}")
    print(f"\nbest {best}: {grid[best]}")
    for name, r in controls.items():
        print(f"control {name}: {r['verdict']}  (orth {r['orth_cross']:.2f}, caus {r['causal_sign']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
