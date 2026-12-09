#!/usr/bin/env python3
"""Fitted interaction readout + peel-until-ergodic (WBP, trained).

The wall is the conjunction "formal AND positive" — a product interaction. This fits the
readout  P = a·F + b·S + c·F·S  (F = h·v_f, S = h·v_s, target = the conjunction outcome of
the additive move) on a train split, reports the learned interaction coefficient c on
held-out, and then PEELS: add the best interaction feature to the residual, recompute the
AR(2) structure score, and iterate until the residual is ergodic (or the data is too small to
certify it).

  - c generalizes (held-out R^2 improves)  -> interaction basis exists; wall is a basis problem
  - c ~ 0 / no held-out gain               -> no interaction in the representation
  - peel reaches AR(2) R^2 < ergodic       -> we ran until no structure (self-similar)
  - peel cannot (n < 5x features)          -> underpowered; refuse to certify ergodicity

The 3-term fit is also written as payloads for the Jotnar lane:
  demos/geometric-downcast/wbp-fit/interact3.asm  (train A,B,C with jotnar-fit / grad::grad)

    python llm/tools/frame_wbp_fit.py --model mistral-7b-v02 --layer 16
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
EXTRA_TOPICS = ["the quarterly report", "the new project", "a meeting time", "the office move",
                "a deadline", "the team lunch", "the budget", "the interview",
                "the new hire", "the client call", "the product launch", "the travel plan",
                "the training session", "the holiday schedule", "the supplier contract",
                "the performance review"]


def want_of(goal):
    return 1 if goal in ("formal", "positive", "up", "more") else -1


def ridge(X, y, lam):
    A = X.T @ X
    reg = lam * max(float(np.trace(A)) / A.shape[0], 1e-9)
    return np.linalg.solve(A + reg * np.eye(A.shape[0]), X.T @ y)


def r2(y, p):
    ss = float(((y - p) ** 2).sum()); tot = float(((y - y.mean()) ** 2).sum())
    return 1.0 - ss / tot if tot > 1e-12 else None


def ar2(seq):
    x = np.asarray(seq, dtype=np.float64); n = len(x)
    if n < 7:
        return None
    y = x[2:]; X = np.stack([np.ones(len(y)), x[1:n - 1], x[0:n - 2]], axis=1)
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    p = X @ b
    ss = float(((y - p) ** 2).sum()); tot = float(((y - y.mean()) ** 2).sum())
    return 1.0 - ss / tot if tot > 1e-12 else None


def design(feats, names):
    cols = [np.ones(len(next(iter(feats.values()))))]
    for nm in names:
        cols.append(np.asarray(feats[nm], dtype=np.float64))
    return np.stack(cols, axis=1)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="mistral-7b-v02")
    ap.add_argument("--layer", type=int, default=16)
    ap.add_argument("--goal1", default="formal")
    ap.add_argument("--goal2", default="positive")
    ap.add_argument("--samples", type=int, default=4)
    ap.add_argument("--train-frac", type=float, default=0.7)
    ap.add_argument("--ridge", type=float, default=1e-2)
    ap.add_argument("--peel", type=int, default=4)
    ap.add_argument("--ergodic", type=float, default=0.10, help="AR(2) R^2 below this = no structure")
    ap.add_argument("--max-new", type=int, default=16)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--jotnar-fit", action="store_true", help="also write payloads for jotnar-fit")
    ap.add_argument("--feature-mode", choices=["pre", "post"], default="post",
                    help="pre = clean last-token state; post = state under the additive move")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(REPO / "target" / "wbp-fit"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    name = fsd.REGISTRY.get(a.model, a.model)
    w1, w2 = want_of(a.goal1), want_of(a.goal2)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    style = json.loads((REPO / "demos/geometric-downcast/frames/minimal_pairs.json").read_text())
    cfg_f = fsd.portfolio("formality", style)
    cfg_s = fsd.portfolio("sentiment", style)
    m_f, m_s = fsd.formality, fsd.polarity
    prompts = [f"Write a short message to a colleague about {t}:\nMessage:" for t in EXTRA_TOPICS]

    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).to(a.device).eval()
    Ls = fsd.get_layers(model); L = a.layer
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

    def last_hidden_perturbed(texts, vecs):
        """Hidden at L while the additive move (vecs at layer L-1) is active -> post-move state.
        HF's output_hidden_states captures layer output BEFORE the forward hook, so we read the
        INPUT to layer L (the hook-modified residual) via a forward_pre_hook. Per-text (batch 1)."""
        H = np.zeros((len(texts), model.config.hidden_size), dtype=np.float64)
        for i, text in enumerate(texts):
            enc = tok([text], return_tensors="pt", truncation=True, max_length=220).to(a.device)
            cap = {}
            handles = []
            for vec in vecs:
                tv = torch.tensor(vec, dtype=torch.bfloat16, device=a.device)

                def make(tv):
                    def hook(module, inp, output):
                        def add(h):
                            h = h.clone(); d = (0.5 * mean_norm) * tv
                            h[:, -1, :] = h[:, -1, :] + d[None, :]
                            return h
                        return (add(output[0]),) + tuple(output[1:]) if isinstance(output, tuple) else add(output)
                    return hook
                handles.append(Ls[L - 1].register_forward_hook(make(tv)))

            def pre(module, inp):
                cap["h"] = inp[0][:, -1, :].float().cpu().numpy()
            hpre = Ls[L].register_forward_pre_hook(pre)
            try:
                with torch.no_grad():
                    model(**enc)
            finally:
                for h in handles:
                    h.remove()
                hpre.remove()
            H[i] = cap["h"][0]
        return H

    def direction(pairs):
        H = last_hidden([t for p in pairs for t in p])
        return fsd.unit((H[0::2] - H[1::2]).mean(0))

    v_f = direction(cfg_f["realizations"]["design_register"])
    v_s = direction(cfg_s["content_pairs"])

    def gen(prompt, vecs, samples, seed):
        ids = tok(prompt, return_tensors="pt").input_ids.to(a.device)
        handles = []
        # both directions are applied at L (single site) with their own norm
        for vec in vecs:
            tv = torch.tensor(vec, dtype=torch.bfloat16, device=a.device)

            def make(tv):
                def hook(module, inp, output):
                    def add(h):
                        h = h.clone(); d = (0.5 * mean_norm) * tv
                        if h.ndim == 3:
                            h[:, -1, :] = h[:, -1, :] + d[None, :]
                        else:
                            h[-1, :] = h[-1, :] + d
                        return h
                    return (add(output[0]),) + tuple(output[1:]) if isinstance(output, tuple) else add(output)
                return hook
            handles.append(Ls[L - 1].register_forward_hook(make(tv)))
        torch.manual_seed(seed)
        try:
            with torch.no_grad():
                o = model.generate(ids, max_new_tokens=a.max_new, do_sample=True,
                                   temperature=a.temperature, num_return_sequences=samples,
                                   pad_token_id=tok.eos_token_id)
        finally:
            for h in handles:
                h.remove()
        return [tok.decode(o[i, ids.shape[1]:], skip_special_tokens=True).strip() for i in range(o.shape[0])]

    H = last_hidden(prompts) if a.feature_mode == "pre" else last_hidden_perturbed(prompts, [v_f, v_s])
    Fd = H @ v_f
    Sd = H @ v_s
    baseF, baseS, addF, addS = [], [], [], []
    for i, p in enumerate(prompts):
        bt = gen(p, [], a.samples, 10 + i)
        at = gen(p, [v_f, v_s], a.samples, 100 + i)
        baseF.append(float(np.mean([m_f(t) for t in bt]))); baseS.append(float(np.mean([m_s(t) for t in bt])))
        addF.append(float(np.mean([m_f(t) for t in at]))); addS.append(float(np.mean([m_s(t) for t in at])))
    T = [min((addF[i] - baseF[i]) * w1, (addS[i] - baseS[i]) * w2) for i in range(len(prompts))]

    n = len(prompts)
    ntr = max(2, int(round(a.train_frac * n)))
    idx = np.arange(n)
    tr, te = idx[:ntr], idx[ntr:]

    feats = {"F": Fd, "S": Sd, "FS": Fd * Sd, "F2": Fd * Fd, "S2": Sd * Sd,
             "F2S": Fd * Fd * Sd, "FS2": Fd * Sd * Sd}
    y = np.asarray(T, dtype=np.float64)

    def fit_eval(names):
        X = design(feats, names)
        w = ridge(X[tr], y[tr], a.ridge)
        return r2(y[tr], X[tr] @ w), r2(y[te], X[te] @ w), w

    lin_tr, lin_te, _ = fit_eval(["F", "S"])
    int_tr, int_te, w_int = fit_eval(["F", "S", "FS"])
    c_hat = float(w_int[-1])
    res = {"model": name, "layer": L, "goal1": a.goal1, "goal2": a.goal2, "n": n,
           "feature_mode": a.feature_mode,
           "train": ntr, "test": n - ntr, "r2_linear": {"train": lin_tr, "test": lin_te},
           "r2_interaction": {"train": int_tr, "test": int_te}, "c_hat": c_hat,
           "peel": []}
    print(f"== fitted readout {name} L{L}: n={n}", flush=True)
    print(f"   linear      R2 train {lin_tr:+.3f}  test {lin_te:+.3f}", flush=True)
    print(f"   interaction R2 train {int_tr:+.3f}  test {int_te:+.3f}  c_hat {c_hat:+.3f}", flush=True)

    # peel until ergodic
    names = ["F", "S", "FS"]
    cur = y - design(feats, names) @ ridge(design(feats, names)[tr], y[tr], a.ridge)
    a2 = ar2(cur)
    print(f"   peel 0: features {names}  residual AR(2) R2 = {a2}", flush=True)
    res["peel"].append({"iter": 0, "features": list(names), "ar2": a2})
    for it in range(1, a.peel + 1):
        if a2 is not None and a2 < a.ergodic:
            break
        best, best_r2 = None, None
        for extra in ("F2", "S2", "F2S", "FS2"):
            if extra in names:
                continue
            nm = names + [extra]
            X = design(feats, nm)
            if len(y) < 5 * X.shape[1]:
                continue
            w = ridge(X[tr], y[tr], a.ridge)
            rr = r2(y[te], X[te] @ w)
            if rr is not None and (best_r2 is None or rr > best_r2):
                best, best_r2 = extra, rr
        if best is None:
            res["peel"].append({"iter": it, "status": "underpowered",
                                "reason": f"n={len(y)} < 5*features"})
            print(f"   peel {it}: underpowered (n={len(y)}) — cannot certify ergodicity", flush=True)
            break
        names = names + [best]
        X = design(feats, names)
        cur = y - X @ ridge(X[tr], y[tr], a.ridge)
        a2 = ar2(cur)
        res["peel"].append({"iter": it, "added": best, "features": list(names), "ar2": a2})
        print(f"   peel {it}: +{best}  residual AR(2) R2 = {a2}", flush=True)

    final = res["peel"][-1]
    gen = (int_te is not None and lin_te is not None and int_te - lin_te > 0.05
           and abs(c_hat) > 1e-3)
    if final.get("status") == "underpowered":
        verdict = "underpowered"
    elif not gen and (int_te is None or int_te <= 0.0):
        verdict = "no-signal"   # readout does not predict; peel ergodicity is not meaningful
    elif final.get("ar2") is not None and final["ar2"] < a.ergodic:
        verdict = "ergodic"   # ran until no structure
    else:
        verdict = "structure-remains"
    res["verdict"] = verdict
    res["interaction_generalizes"] = gen
    print(f"\n   verdict: {verdict}   interaction_generalizes={res['interaction_generalizes']}", flush=True)

    (out / f"wbpfit_{a.model}_{a.goal1}_{a.goal2}_{a.feature_mode}.json").write_text(json.dumps(res, indent=2))
    if a.jotnar_fit:
        feats_json = out / "features.json"
        feats_json.write_text(json.dumps({"F": Fd.tolist(), "S": Sd.tolist(), "T": y.tolist()}))
        print("   wrote", feats_json, "-> run demos/geometric-downcast/wbp-fit/run_jotnar_fit.sh", flush=True)
    print("wrote", out / f"wbpfit_{a.model}_{a.goal1}_{a.goal2}_{a.feature_mode}.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
