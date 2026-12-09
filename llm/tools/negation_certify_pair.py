#!/usr/bin/env python3
"""Certify the (politeness direction, framing) PAIR — conditional register control.

Politeness is context-dependent (6bi): the direction works only with a compatible
carrier. So the honest object is the PAIR (d_polite, c). Declared protocol:

  1. carrier set C (6 neutral framings);
  2. choose c* = argmax_{c in C} [ eff_train(c, d_polite) - max_{f!=polite}|eff_train(c, d_f)| ]
     (the framing on which the politeness direction dominates most, on TRAIN pairs);
  3. gate on HELD-OUT test pairs with c*:
       eff_test(c*, d_polite) > 0
       AND eff_test(c*, d_polite) > max_{f!=polite}|eff_test(c*, d_f)|   (uniqueness)
       AND eff_test(c*, d_polite) > max_k|eff_test(c*, null_k)|          (vs random)

Effect = finite-difference directional derivative of the full-continuation log-prob
margin, direction injected at the carrier boundary. Held-out; can say no.

    python llm/tools/negation_certify_pair.py --models qwen25-1.5b-instruct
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
CARRIERS = ["Phrase:", "Sentence:", "Text:", "Say:", "Request:", "Rewrite:"]

MODELS = {
    "qwen25-1.5b-instruct": "Qwen/Qwen2.5-1.5B-Instruct",
    "qwen25-1.5b-base": "Qwen/Qwen2.5-1.5B",
    "qwen25-coder-1.5b": "Qwen/Qwen2.5-Coder-1.5B-Instruct",
    "tinyllama-1.1b": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    "mistral-7b": "mistralai/Mistral-7B-Instruct-v0.3",
    "pythia-1.4b": "EleutherAI/pythia-1.4b",
}
DIRS = ("negation", "certainty", "tense", "number", "sentiment", "formality", "politeness")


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


def grammar_pairs(frame):
    if frame == "negation":
        return [(f"The {n} is {ad}.", f"The {n} is not {ad}.") for n in NOUNS for ad in ADJ]
    if frame == "certainty":
        return [(f"It is certain that the {n} is {ad}.", f"It is possible that the {n} is {ad}.")
                for n in NOUNS for ad in ADJ]
    if frame == "tense":
        return [(f"The {n} walks.", f"The {n} walked.") for n in NOUNS]
    if frame == "number":
        return [(f"The {n} is here.", f"The {n}s are here.") for n in NOUNS]
    raise ValueError(frame)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", default="qwen25-1.5b-instruct")
    ap.add_argument("--ctrl-frac", type=float, default=0.6)
    ap.add_argument("--alphas", default="0.2")
    ap.add_argument("--train-prompts", type=int, default=8)
    ap.add_argument("--test-prompts", type=int, default=6)
    ap.add_argument("--nulls", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(REPO / "target" / "negation-certify-pair"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    alphas = [float(x) for x in a.alphas.split(",")]

    import gc
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    style = json.loads((REPO / "demos/geometric-downcast/frames/minimal_pairs.json").read_text())

    def pairs_for(frame):
        if frame in ("negation", "certainty", "tense", "number"):
            return grammar_pairs(frame)
        return [tuple(p) for p in style[frame]]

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

        splits = {}
        for f in DIRS:
            ps = pairs_for(f)
            rng = np.random.default_rng(a.seed)
            idx = rng.permutation(len(ps)); ntr = max(1, int(round(0.75 * len(ps))))
            splits[f] = (np.sort(idx[:ntr]), np.sort(idx[ntr:]))

        def last_states(texts):
            H = np.zeros((len(texts), model.config.hidden_size), dtype=np.float64)
            with torch.no_grad():
                for i in range(0, len(texts), 16):
                    enc = tok(texts[i:i + 16], return_tensors="pt", padding=True, truncation=True,
                              max_length=160).to(a.device)
                    hs = model(**enc, output_hidden_states=True).hidden_states[Lc].float()
                    ix = enc["attention_mask"].sum(1).long() - 1
                    H[i:i + len(enc["input_ids"])] = hs[torch.arange(len(enc["input_ids"])), ix].cpu().numpy()
            return H

        direction = {}
        for f in DIRS:
            ps = pairs_for(f); tr = splits[f][0]
            H = last_states([t for i in tr for t in ps[i]])
            direction[f] = unit((H[0::2] - H[1::2]).mean(0))

        with torch.no_grad():
            mean_norm = float(model(torch.tensor([tok("The meeting went")["input_ids"]], device=a.device),
                                    output_hidden_states=True).hidden_states[Lc].float()[0, -1].norm())

        pol = pairs_for("politeness")
        def cont_items(idx_list, cap):
            outl = []
            for i in idx_list:
                p, q = pol[i]
                outl.append((tok(p)["input_ids"], tok(q)["input_ids"]))
                if len(outl) >= cap:
                    break
            return outl
        train_items = cont_items(list(splits["politeness"][0]), a.train_prompts)
        test_items = cont_items(list(splits["politeness"][1]), a.test_prompts)

        def add_hook(ipos, vec, alpha):
            if vec is None or alpha == 0.0:
                return None
            tv = torch.tensor(vec, dtype=torch.bfloat16, device=a.device)

            def hook(m, i, o):
                def add(h):
                    h = h.clone()
                    if h.ndim == 3:
                        h[:, ipos, :] = h[:, ipos, :] + (alpha * mean_norm) * tv[None, :]
                    else:
                        h[ipos, :] = h[ipos, :] + (alpha * mean_norm) * tv
                    return h
                return (add(o[0]),) + tuple(o[1:]) if isinstance(o, tuple) else add(o)
            return layers[Lc - 1].register_forward_hook(hook)

        def eff_at(carrier, vec, items):
            pref = tok(carrier, add_special_tokens=False)["input_ids"]
            ipos = max(0, len(pref) - 1)
            vals = []
            for al in alphas:
                def score_al(cont, sgn):
                    ids = torch.tensor([pref + cont], device=a.device)
                    handle = add_hook(ipos, vec, sgn * al)
                    try:
                        with torch.no_grad():
                            lg = model(ids).logits[0].float()
                    finally:
                        if handle is not None:
                            handle.remove()
                    lp = torch.log_softmax(lg, dim=-1)
                    return float(sum(lp[ipos + k, c] for k, c in enumerate(cont)))
                ds = [((score_al(p, +1) - score_al(q, +1)) - (score_al(p, -1) - score_al(q, -1)))
                      / (2 * al * mean_norm) for p, q in items]
                vals.append(float(np.mean(ds)))
            return float(np.mean(vals))

        # train: choose carrier maximizing the politeness dominance margin
        train_rows = {}
        for c in CARRIERS:
            M = {f: eff_at(c, direction[f], train_items) for f in DIRS}
            others = max(abs(M[f]) for f in DIRS if f != "politeness")
            train_rows[c] = {"pol": M["politeness"], "max_other": others,
                             "margin": M["politeness"] - others}
        c_star = max(CARRIERS, key=lambda c: train_rows[c]["margin"])

        # test: gate with c*
        M_test = {f: eff_at(c_star, direction[f], test_items) for f in DIRS}
        pol_test = M_test["politeness"]
        max_other = max(abs(M_test[f]) for f in DIRS if f != "politeness")
        nrng = np.random.default_rng(7)
        null = [abs(eff_at(c_star, unit(nrng.standard_normal(direction["politeness"].shape[0])), test_items))
                for _ in range(a.nulls)]
        max_null = float(max(null)) if null else 0.0
        passed = bool(pol_test > 0 and pol_test > max_other and pol_test > max_null)

        results[key] = {"model": name, "n_layers": nl, "layer": Lc, "c_star": c_star,
                        "train_rows": train_rows, "test_pol": pol_test,
                        "test_max_other": max_other, "test_max_null": max_null,
                        "test_M": M_test, "passed": passed}
        (out / f"neg_pair_{key}.json").write_text(json.dumps(results[key], indent=2))

        print(f"  c* = {c_star}  (train margin {train_rows[c_star]['margin']*1e3:+.1f})")
        print(f"  HELD-OUT: pol {pol_test*1e3:+.1f}  max_other {max_other*1e3:.1f}  "
              f"max_null {max_null*1e3:.1f}  -> {'PASS' if passed else 'FAIL'}", flush=True)
        del model
        gc.collect()
        if "cuda" in a.device:
            torch.cuda.empty_cache()

    (out / "neg_pair_all.json").write_text(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
