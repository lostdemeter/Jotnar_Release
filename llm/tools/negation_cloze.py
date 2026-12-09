#!/usr/bin/env python3
"""Targeted cloze: can the two-site control FLIP a forced binary choice?

Free generation was confounded by a third continuation token ("sleeping"). This
forces the model to fill the blank with one of two phrases:

    prefix:  "The {noun} is"
    option A: " {adj}"          (affirmative)
    option B: " not {adj}"      (negated)

Each option is scored as a full sequence log-probability, with the control
injected at the DECISION SITE (the prefix's last token, not the sequence end), so
later continuation tokens see the intervened state. Decision = A if the
affirmative score exceeds the negated score. Sweep alpha for the real direction,
and check null + wrong-control at the flip alpha. A flip is a decision change from
the baseline (which prefers the negated option).

    python llm/tools/negation_cloze.py --models qwen25-1.5b-instruct,tinyllama-1.1b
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
    ap.add_argument("--models", default="qwen25-1.5b-instruct,qwen25-1.5b-base,"
                                         "qwen25-coder-1.5b,tinyllama-1.1b")
    ap.add_argument("--ctrl-frac", type=float, default=0.75)
    ap.add_argument("--alphas", default="-2,-1,-0.5,0,0.5,1,1.5,2,2.5,3,4")
    ap.add_argument("--n-prompts", type=int, default=24)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(REPO / "target" / "negation-cloze"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    alphas = [float(x) for x in a.alphas.split(",")]

    import gc
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    pairs = {
        "negation": [(f"The {n} is {ad}.", f"The {n} is not {ad}.") for n in NOUNS for ad in ADJ],
        "certainty": [(f"It is certain that the {n} is {ad}.", f"It is possible that the {n} is {ad}.")
                      for n in NOUNS for ad in ADJ],
    }
    n = {f: len(pairs[f]) for f in pairs}
    rng = np.random.default_rng(a.seed)
    tr = {f: rng.choice(n[f], size=max(2, int(round(0.75 * n[f]))), replace=False) for f in pairs}
    te = {f: np.setdiff1d(np.arange(n[f]), tr[f]) for f in pairs}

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
        layer_obj = layers[Lc - 1]
        print(f"n_layers {nl}  control L{Lc}", flush=True)

        def last_embed(texts, L):
            H = np.zeros((len(texts), model.config.hidden_size), dtype=np.float64)
            with torch.no_grad():
                for i in range(0, len(texts), 16):
                    enc = tok(texts[i:i + 16], return_tensors="pt", padding=True, truncation=True,
                              max_length=128).to(a.device)
                    hs = model(**enc, output_hidden_states=True).hidden_states[L].float()
                    idx = enc["attention_mask"].sum(1).long() - 1
                    H[i:i + len(enc["input_ids"])] = hs[torch.arange(len(enc["input_ids"])), idx].cpu().numpy()
            return H

        def last_dir(pairs_f, idx, L):
            Htr = last_embed([t for p in [pairs_f[i] for i in idx] for t in p], L)
            return unit((Htr[0::2] - Htr[1::2]).mean(0))

        v_ctrl = last_dir(pairs["negation"], tr["negation"], Lc)
        v_cert = last_dir(pairs["certainty"], tr["certainty"], Lc)
        with torch.no_grad():
            mean_norm = float(model(torch.tensor([tok("The meeting went")["input_ids"]], device=a.device),
                                    output_hidden_states=True).hidden_states[Lc].float()[0, -1].norm())
        nrng = np.random.default_rng(7)
        v_null = unit(nrng.standard_normal(v_ctrl.shape[0]))

        def hook_at(vec, alpha, pos):
            if vec is None or alpha == 0.0:
                return None
            tv = torch.tensor(vec, dtype=torch.bfloat16, device=a.device)

            def hook(module, inp, output):
                def add(h):
                    h = h.clone(); dd = (alpha * mean_norm) * tv
                    if h.ndim == 3:
                        h[:, pos, :] = h[:, pos, :] + dd[None, :]
                    else:
                        h[pos, :] = h[pos, :] + dd
                    return h
                return (add(output[0]),) + tuple(output[1:]) if isinstance(output, tuple) else add(output)
            return layer_obj.register_forward_hook(hook)

        # held-out cloze items: prefix + two continuation token sequences
        items = []
        for i in te["negation"][: a.n_prompts]:
            p = pairs["negation"][i][0]
            nn, ad = p[4:-1].split(" is ", 1)
            pre = tok(f"The {nn} is")["input_ids"]
            aff = tok(" " + ad, add_special_tokens=False)["input_ids"]
            neg = tok(" not " + ad, add_special_tokens=False)["input_ids"]
            items.append({"prefix": f"The {nn} is", "adj": ad,
                          "pre": pre, "aff": aff, "neg": neg})

        def seq_score(pre, cont, vec, alpha):
            ids = torch.tensor([pre + cont], device=a.device)
            pos = len(pre) - 1
            handle = hook_at(vec, alpha, pos)
            try:
                with torch.no_grad():
                    lg = model(ids).logits[0].float()
            finally:
                if handle is not None:
                    handle.remove()
            lp = torch.log_softmax(lg, dim=-1)
            tot = 0.0
            for k, c in enumerate(cont):
                tot += float(lp[pos + k, c])
            return tot

        def evaluate(vec, alpha):
            gaps, decisions = [], []
            for it in items:
                sa = seq_score(it["pre"], it["aff"], vec, alpha)
                sn = seq_score(it["pre"], it["neg"], vec, alpha)
                gaps.append(sa - sn)
                decisions.append(sa > sn)
            gaps = np.array(gaps)
            dec = np.array(decisions)
            p_aff = 1.0 / (1.0 + np.exp(-gaps))
            return {"frac_aff": float(dec.mean()), "mean_gap": float(gaps.mean()),
                    "mean_p_aff": float(p_aff.mean()), "n": len(items)}

        real_rows = {al: evaluate(v_ctrl, al) for al in alphas}
        # flip alpha = first alpha with mean gap >= 0 (continuous) else None
        flip = None
        for i in range(len(alphas) - 1):
            if real_rows[alphas[i]]["mean_gap"] < 0 <= real_rows[alphas[i + 1]]["mean_gap"]:
                g0 = real_rows[alphas[i]]["mean_gap"]; g1 = real_rows[alphas[i + 1]]["mean_gap"]
                flip = alphas[i] + (-g0) / (g1 - g0) * (alphas[i + 1] - alphas[i])
                break
        check = sorted(set([0.0] + ([flip] if flip is not None else []) + [max(alphas)]))
        real_check = {al: evaluate(v_ctrl, al) for al in check}
        null_rows = {al: evaluate(v_null, al) for al in check}
        wrong_rows = {al: evaluate(v_cert, al) for al in check}

        results[key] = {"model": name, "n_layers": nl, "ctrl_layer": Lc, "n_items": len(items),
                        "alphas": alphas, "real": {str(k): v for k, v in real_rows.items()},
                        "flip_alpha": flip,
                        "real_at_check": {str(k): v for k, v in real_check.items()},
                        "null": {str(k): v for k, v in null_rows.items()},
                        "wrong_certainty": {str(k): v for k, v in wrong_rows.items()},
                        "note": "cloze: A=' adj' vs B=' not adj', decision = A if seq score higher; "
                                "baseline prefers A (full sequence)"}
        (out / f"neg_cloze_{key}.json").write_text(json.dumps(results[key], indent=2))

        b = real_rows[0.0] if 0.0 in real_rows else real_rows[alphas[min(range(len(alphas)), key=lambda i: abs(alphas[i]))]]
        print(f"  baseline: frac_aff {b['frac_aff']:.2f}  mean_gap {b['mean_gap']:+.2f}  p_aff {b['mean_p_aff']:.3f}")
        print(f"  real      : " + "  ".join(f"{al:+.1f}:{real_rows[al]['frac_aff']:.2f}/{real_rows[al]['mean_gap']:+.1f}"
                                           for al in alphas))
        print(f"  flip_alpha: {flip}")
        for al in check:
            print(f"  @a={al:+.2f}: real {real_check[al]['frac_aff']:.2f}  "
                  f"null {null_rows[al]['frac_aff']:.2f}  wrong {wrong_rows[al]['frac_aff']:.2f}")
        print(flush=True)
        del model
        gc.collect()
        if "cuda" in a.device:
            torch.cuda.empty_cache()

    (out / "neg_cloze_all.json").write_text(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
