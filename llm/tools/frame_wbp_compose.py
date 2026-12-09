#!/usr/bin/env python3
"""WBP slice for the composition wall: is it a basis problem?

The additive composition (v_f + v_s) is a linear scorer on two features; the goal
"formal AND positive" is a conjunction (min of the margins) — a product interaction. The
Wall-Breaking Protocol asks: is the residual structured, and does a *product basis* break the
wall? Two parts:

  1. residual as signal: AR(1)/AR(2) R^2 on the additive interaction residual (per prompt);
     high -> structured (a feature may capture it), low -> ergodic.
  2. held-out selection (the real test): candidate features
       additive        v_f + v_s
       product         unit(v_f ⊙ v_s)
       addprod(mu)     v_f + v_s + mu · unit(v_f ⊙ v_s)
     plus a DECOY       v_f + v_s + mu · unit(v_f ⊙ shuffle(v_s))
     select by TRAIN conjunction = min(formality margin, sentiment margin); report TEST.

Gate: on the held-out prompts, the selected feature must move BOTH markers (> 0.5) and beat
the decoy. WBP proposes; this gate judges.

    python llm/tools/frame_wbp_compose.py --model mistral-7b-v02 \
        --goal1 formal --goal2 positive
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


def want_of(goal):
    return 1 if goal in ("formal", "positive", "up", "more") else -1


def fwht(x):
    """Fast Walsh-Hadamard transform (orthonormal); a cheap structured basis rotation."""
    x = np.array(x, dtype=np.float64)
    n = len(x)
    h = 1
    while h < n:
        for i in range(0, n, h * 2):
            a = x[i:i + h].copy()
            b = x[i + h:i + 2 * h].copy()
            x[i:i + h] = a + b
            x[i + h:i + 2 * h] = a - b
        h *= 2
    return x / np.sqrt(n)


def ar_r2(seq, order):
    x = np.asarray(seq, dtype=np.float64)
    n = len(x)
    if n < order + 5:
        return None
    y = x[order:]
    cols = [np.ones(len(y))]
    for k in range(1, order + 1):
        cols.append(x[order - k:n - k])
    X = np.stack(cols, axis=1)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    pred = X @ beta
    ss_res = float(((y - pred) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return (1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="mistral-7b-v02")
    ap.add_argument("--layer", type=int, default=16)
    ap.add_argument("--goal1", default="formal")
    ap.add_argument("--goal2", default="positive")
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--train", type=int, default=4)
    ap.add_argument("--samples", type=int, default=6)
    ap.add_argument("--mus", default="0.5,1.0,2.0")
    ap.add_argument("--rotations", type=int, default=0,
                    help="automated basis family: K Hadamard-rotated products (+ decoys)")
    ap.add_argument("--max-new", type=int, default=16)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(REPO / "target" / "wbp-compose"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    name = fsd.REGISTRY.get(a.model, a.model)
    w1, w2 = want_of(a.goal1), want_of(a.goal2)
    mus = [float(x) for x in a.mus.split(",")]

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    style = json.loads((REPO / "demos/geometric-downcast/frames/minimal_pairs.json").read_text())
    cfg_f = fsd.portfolio("formality", style)
    cfg_s = fsd.portfolio("sentiment", style)
    m_f, m_s = fsd.formality, fsd.polarity
    prompts = cfg_f["gen_prompts"]
    trP, teP = prompts[:a.train], prompts[a.train:]

    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).to(a.device).eval()
    Ls = fsd.get_layers(model)
    L = a.layer
    with torch.no_grad():
        probe = torch.tensor([tok("Write a short message.")["input_ids"]], device=a.device)
        mean_norm = float(model(probe, output_hidden_states=True).hidden_states[L].float()[0, -1].norm())

    def last_hidden(texts):
        H = np.zeros((len(texts), model.config.hidden_size), dtype=np.float64)
        with torch.no_grad():
            for i in range(0, len(texts), 8):
                enc = tok(texts[i:i + 8], return_tensors="pt", padding=True, truncation=True,
                          max_length=220).to(a.device)
                hs = model(**enc, output_hidden_states=True).hidden_states[L].float()
                ix = enc["attention_mask"].sum(1).long() - 1
                H[i:i + len(enc["input_ids"])] = hs[torch.arange(len(enc["input_ids"])), ix].cpu().numpy()
        return H

    def direction(pairs):
        H = last_hidden([t for p in pairs for t in p])
        return fsd.unit((H[0::2] - H[1::2]).mean(0))

    v_f = direction(cfg_f["realizations"]["design_register"])
    v_s = direction(cfg_s["content_pairs"])
    prod = fsd.unit(v_f * v_s)
    v_s_shuf = np.random.default_rng(0).permutation(v_s)
    prod_decoy = fsd.unit(v_f * v_s_shuf)
    noise = fsd.unit(np.random.default_rng(7).standard_normal(v_f.shape[0]))

    def gen(prompt, vec, samples, seed):
        ids = tok(prompt, return_tensors="pt").input_ids.to(a.device)
        handle = None
        if vec is not None:
            tv = torch.tensor(vec, dtype=torch.bfloat16, device=a.device)

            def hook(module, inp, output):
                def add(h):
                    h = h.clone(); d = (a.alpha * mean_norm) * tv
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
                o = model.generate(ids, max_new_tokens=a.max_new, do_sample=True,
                                   temperature=a.temperature, num_return_sequences=samples,
                                   pad_token_id=tok.eos_token_id)
        finally:
            if handle is not None:
                handle.remove()
        return [tok.decode(o[i, ids.shape[1]:], skip_special_tokens=True).strip() for i in range(o.shape[0])]

    def measure(vec, prompts_, seed):
        F, S = [], []
        texts = []
        for i, p in enumerate(prompts_):
            ts = gen(p, vec, a.samples, seed + i)
            F += [m_f(t) for t in ts]; S += [m_s(t) for t in ts]; texts += ts
        return float(np.mean(F)), float(np.mean(S)), texts

    conditions = {
        "baseline": None,
        "solo_formality": w1 * v_f,
        "solo_sentiment": w2 * v_s,
        "additive": w1 * v_f + w2 * v_s,
        "product": prod,
    }
    for mu in mus:
        conditions[f"addprod_{mu}"] = w1 * v_f + w2 * v_s + mu * prod
    for mu in mus:
        conditions[f"decoy_{mu}"] = w1 * v_f + w2 * v_s + mu * prod_decoy
    conditions["noise"] = noise

    # automated basis family: products in K Hadamard-rotated bases (+ shuffled decoys).
    # This is the "select the product" step done by search, not hand-picking.
    if a.rotations > 0:
        d = v_f.shape[0]
        for k in range(a.rotations):
            rng = np.random.default_rng(100 + k)
            s = rng.choice([-1.0, 1.0], size=d)
            u = fwht(s * v_f)
            z = fwht(s * v_s)
            zsh = fwht(s * v_s_shuf)
            cand = fsd.unit(u * z)
            dec = fsd.unit(u * zsh)
            for mu in mus:
                conditions[f"rot_{k}_{mu}"] = w1 * v_f + w2 * v_s + mu * cand
                conditions[f"rdecoy_{k}_{mu}"] = w1 * v_f + w2 * v_s + mu * dec

    res = {"model": name, "layer": L, "goal1": a.goal1, "goal2": a.goal2,
           "alpha": a.alpha, "train": len(trP), "test": len(teP), "mus": mus,
           "conditions": {}}
    base_tr = measure(None, trP, 10)
    base_te = measure(None, teP, 100)
    for cname, vec in conditions.items():
        if cname == "baseline":
            trF, trS, _ = base_tr; teF, teS, _ = base_te
        else:
            trF, trS, _ = measure(vec, trP, 10)
            teF, teS, _ = measure(vec, teP, 100)
        trm = {"formality": (trF - base_tr[0]) * w1, "sentiment": (trS - base_tr[1]) * w2}
        tem = {"formality": (teF - base_te[0]) * w1, "sentiment": (teS - base_te[1]) * w2}
        conj_tr = min(trm["formality"], trm["sentiment"])
        conj_te = min(tem["formality"], tem["sentiment"])
        res["conditions"][cname] = {"train": {"F": trF, "S": trS, "margin": trm, "conj": conj_tr},
                                    "test": {"F": teF, "S": teS, "margin": tem, "conj": conj_te}}
        print(f"   {cname:16s} train conj {conj_tr:+.2f} (F {trm['formality']:+.2f} S {trm['sentiment']:+.2f})"
              f"   test conj {conj_te:+.2f} (F {tem['formality']:+.2f} S {tem['sentiment']:+.2f})", flush=True)

    # WBP residual peel: additive interaction residual per prompt
    def per_prompt_F(vec, seed):
        vals = []
        for i, p in enumerate(prompts):
            ts = gen(p, vec, a.samples, seed + i)
            vals.append(float(np.mean([m_f(t) for t in ts])))
        return vals
    bF = per_prompt_F(None, 200)
    sFF = per_prompt_F(w1 * v_f, 300)
    sSF = per_prompt_F(w2 * v_s, 400)
    aF = per_prompt_F(w1 * v_f + w2 * v_s, 500)
    resid = [aF[i] - (sFF[i] + sSF[i] - bF[i]) for i in range(len(prompts))]
    peel = {"residual_F": resid, "ar1_r2": ar_r2(resid, 1), "ar2_r2": ar_r2(resid, 2), "n": len(resid)}
    res["peel"] = peel
    tag = "structured" if (peel["ar2_r2"] is not None and peel["ar2_r2"] > 0.3) else "ergodic/underpowered"
    print(f"\n   peel: n={len(resid)} ar1_r2={peel['ar1_r2']} ar2_r2={peel['ar2_r2']} -> {tag}", flush=True)

    # selection on TRAIN over real (non-decoy, non-noise, non-solo) features
    cand = {k: v for k, v in res["conditions"].items()
            if k.startswith(("additive", "product", "addprod", "rot_"))}
    best = max(cand, key=lambda k: cand[k]["train"]["conj"])
    te = cand[best]["test"]
    decoy_best = max((k for k in res["conditions"] if k.startswith(("decoy", "rdecoy"))),
                     key=lambda k: res["conditions"][k]["test"]["conj"])
    dte = res["conditions"][decoy_best]["test"]
    gate = te["conj"] > 0.5
    beats_decoy = te["conj"] > dte["conj"]
    verdict = "wall-broken" if (gate and beats_decoy) else "genuine-wall"
    res["selection"] = {"best_train": best, "test": te, "decoy": decoy_best,
                        "decoy_test": dte, "beats_decoy": beats_decoy, "verdict": verdict}
    print(f"\n   selected on train: {best} -> test conj {min(te['margin']['formality'], te['margin']['sentiment']):+.2f}",
          flush=True)
    print(f"   decoy test conj {min(dte['margin']['formality'], dte['margin']['sentiment']):+.2f}  "
          f"beats={beats_decoy}  -> {verdict}", flush=True)

    (out / f"wbp_{a.model}_{a.goal1}_{a.goal2}.json").write_text(json.dumps(res, indent=2))
    print("\nwrote", out / f"wbp_{a.model}_{a.goal1}_{a.goal2}.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
