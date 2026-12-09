#!/usr/bin/env python3
"""Certify functional frame specificity against a random-direction null.

Claim (declared before the run): the negation causal (last-token) direction's
pushforward on the decision margin g = logit(adj) - logit(not) is positive and
strictly exceeds every one of K Gaussian-random unit directions' effects.

Protocol (held-out):
  - v_ctrl, v_spec estimated on the train split (75%);
  - effects measured on held-out prompts (25%), at the decision site (last token,
    layer 0.6n), by finite differences: dg/dv = [g(+a v) - g(-a v)] / (2 a ||h||).

Gate: eff_real > 0 AND eff_real > max_k |eff_null_k|. Also reported: z-score,
empirical p = (#|null| >= eff_real)/(K+1), and the specific (mean) direction and a
wrong-frame (certainty) direction as diagnostics. This gate can say no.

    python llm/tools/negation_certify_functional.py --models qwen25-1.5b-instruct
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]

NOUNS = ["cat", "dog", "book", "car", "tree", "bird", "door", "cup", "chair", "lamp",
         "pen", "phone", "table", "window", "bottle", "key", "hat", "coat", "shoe", "bag",
         "map", "clock", "plate", "bowl", "fork", "spoon", "towel", "shirt", "sock", "ring",
         "stick", "stone", "cloud", "river", "road", "wall", "field", "bridge", "garden", "ladder"]
ADJ = ["open", "quiet", "ready", "clean", "warm", "bright"]

MODELS = {
    "qwen25-1.5b-instruct": "Qwen/Qwen2.5-1.5B-Instruct",
    "qwen25-1.5b-base": "Qwen/Qwen2.5-1.5B",
    "qwen25-coder-1.5b": "Qwen/Qwen2.5-Coder-1.5B-Instruct",
    "tinyllama-1.1b": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    "mistral-7b": "mistralai/Mistral-7B-Instruct-v0.3",
    "pythia-1.4b": "EleutherAI/pythia-1.4b",
}


def unit(v):
    v = np.asarray(v, dtype=np.float64)
    return v / (np.linalg.norm(v) + 1e-30)


def get_layers(m):
    for path in ("model.layers", "gpt_neox.layers", "transformer.h", "model.decoder.layers"):
        cur, ok = m, True
        for p in path.split("."):
            if hasattr(cur, p):
                cur = getattr(cur, p)
            else:
                ok = False
                break
        if ok and hasattr(cur, "__len__"):
            return list(cur)
    raise SystemExit(f"no decoder layer list in {type(m).__name__}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", default="qwen25-1.5b-instruct")
    ap.add_argument("--ctrl-frac", type=float, default=0.6)
    ap.add_argument("--alphas", default="0.1,0.2,0.3")
    ap.add_argument("--nulls", type=int, default=100)
    ap.add_argument("--test-prompts", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(REPO / "target" / "negation-certify-functional"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    alphas = [float(x) for x in a.alphas.split(",")]

    import gc
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    pairs = [(f"The {n} is {ad}.", f"The {n} is not {ad}.") for n in NOUNS for ad in ADJ]
    cert = [(f"It is certain that the {n} is {ad}.", f"It is possible that the {n} is {ad}.")
            for n in NOUNS for ad in ADJ]
    n = len(pairs)
    rng = np.random.default_rng(a.seed)
    idx = rng.permutation(n)
    ntr = int(round(0.75 * n))
    tr, te = np.sort(idx[:ntr]), np.sort(idx[ntr:])

    results = {}
    for key in [k.strip() for k in a.models.split(",") if k.strip()]:
        name = MODELS.get(key, key)
        print(f"\n########## {key} :: {name} ##########", flush=True)
        tok = AutoTokenizer.from_pretrained(name)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).to(a.device).eval()
        layers = get_layers(model)
        nl = len(layers)
        Lc = max(1, min(nl, int(round(a.ctrl_frac * nl))))
        print(f"n_layers {nl}  layer L{Lc}", flush=True)

        def last_states(texts):
            H = np.zeros((len(texts), model.config.hidden_size), dtype=np.float64)
            with torch.no_grad():
                for i in range(0, len(texts), 16):
                    enc = tok(texts[i:i + 16], return_tensors="pt", padding=True, truncation=True,
                              max_length=128).to(a.device)
                    hs = model(**enc, output_hidden_states=True).hidden_states[Lc].float()
                    ix = enc["attention_mask"].sum(1).long() - 1
                    H[i:i + len(enc["input_ids"])] = hs[torch.arange(len(enc["input_ids"])), ix].cpu().numpy()
            return H

        def mean_states(texts):
            H = np.zeros((len(texts), model.config.hidden_size), dtype=np.float64)
            with torch.no_grad():
                for i in range(0, len(texts), 16):
                    enc = tok(texts[i:i + 16], return_tensors="pt", padding=True, truncation=True,
                              max_length=128).to(a.device)
                    hs = model(**enc, output_hidden_states=True).hidden_states[Lc].float()
                    m = enc["attention_mask"].float(); m[:, 0] = 0.0; m[:, -1] = 0.0
                    H[i:i + len(enc["input_ids"])] = ((hs * m.unsqueeze(-1)).sum(1) /
                                                      m.sum(1, keepdim=True).clamp(min=1)).cpu().numpy()
            return H

        Htr = last_states([t for i in tr for t in pairs[i]])
        v_ctrl = unit((Htr[0::2] - Htr[1::2]).mean(0))
        Mtr = mean_states([t for i in tr for t in pairs[i]])
        mean_neg = unit((Mtr[0::2] - Mtr[1::2]).mean(0))
        Ctr = mean_states([t for i in tr for t in cert[i]])
        mean_cert = unit((Ctr[0::2] - Ctr[1::2]).mean(0))
        v_spec = unit(mean_neg - (mean_neg @ mean_cert) * mean_cert)
        Ctr_l = last_states([t for i in tr for t in cert[i]])
        v_cert_last = unit((Ctr_l[0::2] - Ctr_l[1::2]).mean(0))
        with torch.no_grad():
            mean_norm = float(model(torch.tensor([tok("The meeting went")["input_ids"]], device=a.device),
                                    output_hidden_states=True).hidden_states[Lc].float()[0, -1].norm())

        test_ids = list(te)[: a.test_prompts]
        prompts = []
        for i in test_ids:
            p = pairs[i][0]
            nn, ad = p[4:-1].split(" is ", 1)
            prompts.append((tok(f"The {nn} is", return_tensors="pt").input_ids.to(a.device),
                            tok(" " + ad, add_special_tokens=False)["input_ids"][0],
                            tok(" not", add_special_tokens=False)["input_ids"][0]))

        def g_at(ids, ai, ni, vec, alpha):
            handle = None
            if vec is not None and alpha != 0.0:
                tv = torch.tensor(vec, dtype=torch.bfloat16, device=a.device)

                def hook(m, i, o):
                    def add(h):
                        h = h.clone(); h[:, -1, :] = h[:, -1, :] + (alpha * mean_norm) * tv[None, :]
                        return h
                    return (add(o[0]),) + tuple(o[1:]) if isinstance(o, tuple) else add(o)
                handle = layers[Lc - 1].register_forward_hook(hook)
            try:
                with torch.no_grad():
                    lg = model(ids).logits[0, -1].float()
            finally:
                if handle is not None:
                    handle.remove()
            return float(lg[ai] - lg[ni])

        def effect(vec):
            vals = []
            for al in alphas:
                ds = [(g_at(ids, ai, ni, vec, +al) - g_at(ids, ai, ni, vec, -al)) / (2 * al * mean_norm)
                      for ids, ai, ni in prompts]
                vals.append(float(np.mean(ds)))
            return float(np.mean(vals))

        eff_real = effect(v_ctrl)
        eff_spec = effect(v_spec)
        eff_cert = effect(v_cert_last)
        nrng = np.random.default_rng(7)
        null = np.array([effect(unit(nrng.standard_normal(v_ctrl.shape[0]))) for _ in range(a.nulls)])
        mu, sd = float(null.mean()), float(null.std() + 1e-30)
        max_abs = float(np.max(np.abs(null)))
        z = (eff_real - mu) / sd
        p = float((np.sum(np.abs(null) >= abs(eff_real)) + 1) / (a.nulls + 1))
        passed = bool(eff_real > 0 and eff_real > max_abs)

        results[key] = {"model": name, "n_layers": nl, "layer": Lc,
                        "eff_real": eff_real, "eff_spec": eff_spec, "eff_cert_last": eff_cert,
                        "null_mean": mu, "null_std": sd, "null_max_abs": max_abs,
                        "z": z, "p": p, "passed": passed,
                        "alphas": alphas, "n_nulls": a.nulls, "n_test_prompts": len(prompts),
                        "gate": "eff_real>0 and eff_real>max_k|null_k|"}
        (out / f"neg_certf_{key}.json").write_text(json.dumps(results[key], indent=2))
        print(f"  eff_real {eff_real*1e3:+.3f}  null mu {mu*1e3:+.3f} sd {sd*1e3:.3f} "
              f"max|.| {max_abs*1e3:.3f}  z {z:+.1f}  p {p:.4f}  -> {'PASS' if passed else 'FAIL'}")
        print(f"  eff_spec {eff_spec*1e3:+.3f}  eff_cert(last) {eff_cert*1e3:+.3f}", flush=True)
        del model
        gc.collect()
        if "cuda" in a.device:
            torch.cuda.empty_cache()

    (out / "neg_certf_all.json").write_text(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
