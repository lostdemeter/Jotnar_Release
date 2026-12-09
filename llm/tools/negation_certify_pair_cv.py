#!/usr/bin/env python3
"""K-fold, wide-carrier certificate for the (politeness direction, framing) pair.

6bj certified 5/6 with 6 carriers on one split. Two weak points: Mistral fails, and
TinyLlama was selected with a negative train margin (fragile). This widens the carrier
set and cross-validates the framing selection:

  - carriers: 12 neutral framings;
  - K folds over the politeness pairs;
  - per fold: re-estimate the politeness direction on the train folds; choose
    c* = argmax_c train dominance margin (politeness effect - max other-frame effect);
    gate on the held-out fold: politeness effect > 0 AND > other frames AND > random.

Aggregate: out-of-fold pass rate; selected carriers. Mistral certifies only if some
framing transfers across folds; TinyLlama's fragility shows as a low / unstable rate.

    python llm/tools/negation_certify_pair_cv.py --models qwen25-1.5b-instruct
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
CARRIERS = ["Phrase:", "Sentence:", "Text:", "Say:", "Request:", "Rewrite:",
            "Say this:", "Write:", "Utterance:", "Line:", "Statement:", "Example:"]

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


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", default="qwen25-1.5b-instruct")
    ap.add_argument("--ctrl-frac", type=float, default=0.6)
    ap.add_argument("--alphas", default="0.2")
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--train-prompts", type=int, default=5)
    ap.add_argument("--test-prompts", type=int, default=4)
    ap.add_argument("--nulls", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(REPO / "target" / "negation-certify-pair-cv"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    alphas = [float(x) for x in a.alphas.split(",")]

    import gc
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    style = json.loads((REPO / "demos/geometric-downcast/frames/minimal_pairs.json").read_text())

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

        # fixed reference directions for non-politeness frames (from a global 75% train)
        ref = {}
        for f in DIRS:
            if f == "politeness":
                continue
            ps = pairs_for(f)
            rng = np.random.default_rng(a.seed)
            idx = rng.permutation(len(ps)); ntr = max(1, int(round(0.75 * len(ps))))
            tr = np.sort(idx[:ntr])
            H = last_states([t for i in tr for t in ps[i]])
            ref[f] = unit((H[0::2] - H[1::2]).mean(0))

        with torch.no_grad():
            mean_norm = float(model(torch.tensor([tok("The meeting went")["input_ids"]], device=a.device),
                                    output_hidden_states=True).hidden_states[Lc].float()[0, -1].norm())

        pol = pairs_for("politeness")
        rng = np.random.default_rng(a.seed + 1)
        perm = rng.permutation(len(pol))
        folds = np.array_split(perm, a.folds)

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

        def eff(carrier, vec, idx_list, cap):
            pref = tok(carrier, add_special_tokens=False)["input_ids"]
            ipos = max(0, len(pref) - 1)
            items = [(tok(pol[i][0])["input_ids"], tok(pol[i][1])["input_ids"]) for i in idx_list[:cap]]
            vals = []
            for al in alphas:
                def sc(cont, sgn):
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
                ds = [((sc(p, +1) - sc(q, +1)) - (sc(p, -1) - sc(q, -1))) / (2 * al * mean_norm)
                      for p, q in items]
                vals.append(float(np.mean(ds)))
            return float(np.mean(vals))

        fold_res = []
        for fi in range(a.folds):
            test_idx = list(folds[fi])
            train_idx = list(np.concatenate([folds[j] for j in range(a.folds) if j != fi]))
            Htr = last_states([t for i in train_idx for t in pol[i]])
            pol_dir = unit((Htr[0::2] - Htr[1::2]).mean(0))
            dirs = dict(ref); dirs["politeness"] = pol_dir
            train_rows = {}
            for c in CARRIERS:
                pol_e = eff(c, pol_dir, train_idx, a.train_prompts)
                others = max(abs(eff(c, dirs[f], train_idx, a.train_prompts)) for f in DIRS if f != "politeness")
                train_rows[c] = pol_e - others
            c_star = max(CARRIERS, key=lambda c: train_rows[c])
            pol_test = eff(c_star, pol_dir, test_idx, a.test_prompts)
            max_other = max(abs(eff(c_star, dirs[f], test_idx, a.test_prompts)) for f in DIRS if f != "politeness")
            nrng = np.random.default_rng(100 + fi)
            max_null = max(abs(eff(c_star, unit(nrng.standard_normal(pol_dir.shape[0])), test_idx, a.test_prompts))
                           for _ in range(a.nulls))
            passed = bool(pol_test > 0 and pol_test > max_other and pol_test > max_null)
            fold_res.append({"fold": fi, "c_star": c_star, "train_margin": train_rows[c_star],
                             "test_pol": pol_test, "max_other": max_other, "max_null": max_null,
                             "passed": passed})
            print(f"  fold {fi}: c*={c_star:>12} trainMargin {train_rows[c_star]*1e3:+6.1f} "
                  f"test pol {pol_test*1e3:+6.1f} other {max_other*1e3:5.1f} null {max_null*1e3:5.1f} "
                  f"-> {'PASS' if passed else 'FAIL'}", flush=True)
        rate = float(np.mean([r["passed"] for r in fold_res]))
        results[key] = {"model": name, "n_layers": nl, "layer": Lc, "folds": fold_res,
                        "pass_rate": rate, "n_folds": a.folds,
                        "carriers_used": sorted(set(r["c_star"] for r in fold_res))}
        (out / f"neg_cv_{key}.json").write_text(json.dumps(results[key], indent=2))
        print(f"  OOF pass rate {rate:.2f}  carriers used {results[key]['carriers_used']}", flush=True)
        del model
        gc.collect()
        if "cuda" in a.device:
            torch.cuda.empty_cache()

    (out / "neg_cv_all.json").write_text(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
