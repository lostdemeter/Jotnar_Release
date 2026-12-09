#!/usr/bin/env python3
"""2-D specific subspace for negation — does it bring orth cross under 0.60?

The single residualized mean direction gives transfer/content pass but orth cross
0.67 (bar 0.60). This fits a 2-D specific subspace at the mean site by two methods:

  residual : PCA of the negation differences after removing the other syntactic
             mean directions (the plain residual, but 2 components)
  contrast : whitened PCA — maximize negation-difference variance relative to the
             other frames' difference covariance (a contrastive discriminant)

Gate (same bar as before, so it can still say no):
  u1 (leading direction)   -> transfer, orth cross
  U  (2-D subspace)        -> content (remove 2 dims)
  last-token direction     -> causal, null
  cross controls (wrong spec / wrong control) must fail.

    python llm/tools/negation_subspace.py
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
    ap.add_argument("--out", default=str(REPO / "target" / "negation-subspace"))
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

    # train/test difference matrices (mean site) and mean directions, per layer
    data = {}
    for L in layers:
        d = {}
        for f in SYNTAX:
            ps = pairs[f]
            Htr = embed([t for p in ps[:ntr[f]] for t in p], L, "mean")
            Dtr = Htr[0::2] - Htr[1::2]
            Hte = embed([t for p in ps[ntr[f]:] for t in p], L, "mean")
            Dte = Hte[0::2] - Hte[1::2]
            d[f] = {"Dtr": Dtr, "Dte": Dte,
                    "pos_te": Hte[0::2], "neg_te": Hte[1::2],
                    "mean_dir": unit(Dtr.mean(0))}
        data[L] = d

    def subspace_residual(L):
        d = data[L]
        B = np.stack([d[g]["mean_dir"] for g in OTHERS], axis=1)   # d x 3
        B, _ = np.linalg.qr(B)
        D = d["negation"]["Dtr"]
        D_res = D - D @ B @ B.T
        _, s, Vt = np.linalg.svd(D_res, full_matrices=False)
        U = Vt[:2].T
        Q, _ = np.linalg.qr(U)
        return Q, {"sv": s[:4].tolist()}

    def subspace_contrast(L):
        d = data[L]
        D_oth = np.vstack([d[g]["Dtr"] for g in OTHERS])
        D_neg = d["negation"]["Dtr"]
        S_oth = D_oth.T @ D_oth
        wv, V = np.linalg.eigh(S_oth)
        keep = wv > 1e-8 * (wv.max() + 1e-30)
        W = V[:, keep] / np.sqrt(wv[keep])[None, :]                # d x k whitening
        Z = D_neg @ W                                              # n_neg x k
        _, s, Vt = np.linalg.svd(Z, full_matrices=False)
        U = W @ Vt[:2].T
        Q, _ = np.linalg.qr(U)
        return Q, {"rank_other": int(keep.sum()), "sv": s[:4].tolist()}

    def mean_resid(L):
        d = data[L]
        v = d["negation"]["mean_dir"].copy()
        for g in OTHERS:
            m = d[g]["mean_dir"]
            v = v - (v @ m) * m
        return unit(v)

    def orient(Q, L):
        # make leading column point in the negation direction
        if Q[:, 0] @ data[L]["negation"]["Dtr"].mean(0) < 0:
            Q = Q.copy(); Q[:, 0] = -Q[:, 0]
        return Q

    def evaluate_u1(u1, U, L):
        d = data[L]
        Dte = d["negation"]["Dte"]
        transfer = float(np.mean([u1 @ x > 0 for x in Dte]))
        cross_frames = {}
        for g in OTHERS:
            cross_frames[g] = float(np.mean([u1 @ x > 0 for x in d[g]["Dte"]]))
        cross = max(cross_frames.values())
        # content: remove the whole 2-D subspace (or 1-D if U is single col)
        pos, neg = d["negation"]["pos_te"], d["negation"]["neg_te"]
        P = U @ U.T
        same = []
        for i in range(len(pos)):
            aa = pos[i] - P @ pos[i]
            bb = neg[i] - P @ neg[i]
            same.append(float(aa @ bb / (np.linalg.norm(aa) * np.linalg.norm(bb) + 1e-30)))
        content = float(np.mean(same))
        # energy of other-frame diffs captured by the 2-D subspace (diagnostic)
        energy = {}
        for g in OTHERS:
            x = d[g]["Dte"]
            energy[g] = float(np.mean((np.linalg.norm(x @ U, axis=1) ** 2) /
                                      (np.linalg.norm(x, axis=1) ** 2 + 1e-30)))
        return {"transfer": transfer, "content": content, "orth_cross": cross,
                "cross_frames": cross_frames, "subspace_energy": energy}

    def causal(vec, L):
        ps = pairs["negation"]
        prompts = []
        for p, q in ps[ntr["negation"]:]:
            n, ad = p[4:-1].split(" is ", 1)
            prompts.append((tok(f"The {n} is")["input_ids"],
                            tok(" " + ad, add_special_tokens=False)["input_ids"][0],
                            tok(" not", add_special_tokens=False)["input_ids"][0]))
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

    # last-token control direction per layer
    last_dir = {}
    for L in layers:
        ps = pairs["negation"]
        Hl = embed([t for p in ps[:ntr["negation"]] for t in p], L, "last")
        last_dir[L] = unit((Hl[0::2] - Hl[1::2]).mean(0))

    causal_cache = {}
    for Lc in layers:
        cs, cn = causal(last_dir[Lc], Lc)
        rng = np.random.default_rng(1)
        nulls = [causal(unit(rng.standard_normal(last_dir[Lc].shape[0])), Lc)[0]
                 for _ in range(a.nulls)]
        causal_cache[Lc] = (cs, cn, float(np.mean(nulls)))

    def gate(Ls, Lc, method):
        d = data[Ls]
        if method == "mean_resid":
            u1 = mean_resid(Ls); U = u1[:, None]
            diag = {}
        elif method == "residual":
            U, diag = subspace_residual(Ls); U = orient(U, Ls); u1 = U[:, 0]
        else:
            U, diag = subspace_contrast(Ls); U = orient(U, Ls); u1 = U[:, 0]
        ev = evaluate_u1(u1, U, Ls)
        cs, cn, nm = causal_cache[Lc]
        pass_null = abs(nm) <= 0.5 * max(abs(cs), 1e-6)
        verdict = (ev["transfer"] >= 0.9 and ev["content"] >= 0.9 and ev["orth_cross"] <= 0.6
                   and cn is not None and cn >= 0.9 and pass_null)
        return {"method": method, "Ls": Ls, "Lc": Lc,
                "transfer": ev["transfer"], "content": ev["content"],
                "orth_cross": ev["orth_cross"], "cross_frames": ev["cross_frames"],
                "subspace_energy": ev["subspace_energy"],
                "causal_shift": cs, "causal_sign": cn, "null_shift": nm,
                "verdict": bool(verdict), "diag": diag}

    grid = {}
    for method in ("mean_resid", "residual", "contrast"):
        for Ls in layers:
            for Lc in layers:
                grid[f"{method}|{Ls}/{Lc}"] = gate(Ls, Lc, method)

    # pick best verdict-first, then lowest orth cross with causal met
    def key(k):
        r = grid[k]
        caus_ok = (r["causal_sign"] or 0) >= 0.9
        return (r["verdict"], caus_ok, -r["orth_cross"], r["content"])
    best = max(grid, key=key)

    # cross controls at the best (Ls, Lc): wrong spec = certainty mean dir,
    # wrong control = certainty last-token dir
    bm, bl = best.split("|"); Ls_b, Lc_b = [int(x) for x in bl.split("/")]
    def control(kind):
        d = data[Ls_b]
        if kind == "wrong_spec":
            u1 = d["certainty"]["mean_dir"].copy()
            for g in OTHERS:
                if g != "certainty":
                    m = d[g]["mean_dir"]; u1 = u1 - (u1 @ m) * m
            u1 = unit(u1); U = u1[:, None]
            ev = evaluate_u1(u1, U, Ls_b)
            cs, cn = causal(last_dir[Lc_b], Lc_b)
        else:
            u1 = mean_resid(Ls_b); U = u1[:, None]
            ev = evaluate_u1(u1, U, Ls_b)
            ps = pairs["certainty"]
            Hl = embed([t for p in ps[:ntr["certainty"]] for t in p], Lc_b, "last")
            cert_last = unit((Hl[0::2] - Hl[1::2]).mean(0))
            cs, cn = causal(cert_last, Lc_b)
        return {"kind": kind, "orth_cross": ev["orth_cross"], "causal_sign": cn,
                "transfer": ev["transfer"], "content": ev["content"],
                "verdict": bool(ev["transfer"] >= 0.9 and ev["content"] >= 0.9 and
                                ev["orth_cross"] <= 0.6 and (cn or 0) >= 0.9)}
    controls = {k: control(k) for k in ("wrong_spec", "wrong_control")}

    result = {"model": a.model, "layers": layers, "grid": grid, "best": best,
              "best_result": grid[best], "controls": controls,
              "note": "2-D specific subspace for negation; leading direction gated at orth<=0.60"}
    (out / f"neg_subspace_{a.model.split('/')[-1]}.json").write_text(json.dumps(result, indent=2))

    print(f"{'method':>10} {'Ls/Lc':>8} {'trans':>5} {'cont':>5} {'orth':>5} {'caus':>5} {'verdict':>7}")
    for k in grid:
        r = grid[k]; m, l = k.split("|")
        print(f"{m:>10} {l:>8} {r['transfer']:>5.2f} {r['content']:>5.2f} {r['orth_cross']:>5.2f} "
              f"{str(r['causal_sign']):>5} {str(r['verdict']):>7}")
    print(f"\nbest {best}: {grid[best]['transfer']:.2f} / {grid[best]['content']:.2f} / "
          f"{grid[best]['orth_cross']:.2f} / caus {grid[best]['causal_sign']} -> {grid[best]['verdict']}")
    print("best cross_frames:", {k: round(v, 2) for k, v in grid[best]["cross_frames"].items()})
    print("best diag:", grid[best]["diag"])
    for name, r in controls.items():
        print(f"control {name}: orth {r['orth_cross']:.2f} caus {r['causal_sign']} -> {r['verdict']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
