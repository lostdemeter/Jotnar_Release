#!/usr/bin/env python3
"""Position-axis transport: is the mean-vs-last split a pooling artifact?

The two-site split is mean-pooled (centroid of token states) vs last-token (one
point). Both are differences between an affirmative and negated sentence. Since the
prefix "The {noun} is" is shared, all per-position differences live in the shared
SUFFIX after the inserted "not". Build pairs with a multi-token shared suffix:

  aff: "The {noun} is {adj} here today ."
  neg: "The {noun} is not {adj} here today ."
  shared suffix tokens (aligned from the end): {adj}, here, today, .

At layer L, define the per-position frame difference d_j = mean_pairs(h_aff[j] -
h_neg[j]) along the suffix. Then:

  - cos_raw(d_j, d_{j+1})        : does the frame direction change along positions?
  - cos_transport(Q_j^T d_j, d_{j+1}) : after removing the local cloud rotation
  - v_mean = unit(sum_j d_j), v_last = unit(d_{L-1}): the two-site directions
  - raw cos(v_mean, v_last) vs cos after transporting every d_j to the last frame

If transport makes mean and last agree (cos -> 1), the split is a coordinate/pooling
artifact of the representation rotating along the sequence. If not, it is intrinsic.
Nulls: a shuffled cloud-difference direction and a random direction.

    python llm/tools/negation_position_transport.py --models qwen25-1.5b-instruct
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
SUFFIX = " here today ."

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


def procrustes(A, B):
    M = A.T @ B
    U, S, Vt = np.linalg.svd(M, full_matrices=False)
    return U @ Vt


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", default="qwen25-1.5b-instruct")
    ap.add_argument("--fracs", default="0.5,0.6,0.8")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(REPO / "target" / "negation-position"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    fracs = [float(x) for x in a.fracs.split(",")]

    import gc
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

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
        print(f"n_layers {nl}", flush=True)

        # build aligned pairs with a common suffix; determine common suffix length
        built = []
        for n in NOUNS:
            for ad in ADJ:
                pre = tok(f"The {n} is")["input_ids"]
                aff = tok(" " + ad + SUFFIX, add_special_tokens=False)["input_ids"]
                neg = tok(" not " + ad + SUFFIX, add_special_tokens=False)["input_ids"]
                L = min(len(aff), len(neg))
                while L > 0 and aff[len(aff) - L:] != neg[len(neg) - L:]:
                    L -= 1
                if L >= 2:
                    built.append((pre, aff, neg, L))
        Lmin = min(b[3] for b in built)
        built = [b for b in built if b[3] == Lmin]
        if Lmin < 2:
            raise SystemExit("could not align a shared suffix of length >= 2")
        print(f"pairs {len(built)}  suffix length {Lmin}", flush=True)

        def states_at(L_layer):
            # per pair: suffix states for aff and neg, indexed by j=0..Lmin-1
            A = np.zeros((len(built), Lmin, model.config.hidden_size), dtype=np.float64)
            N = np.zeros((len(built), Lmin, model.config.hidden_size), dtype=np.float64)
            with torch.no_grad():
                for bi, (pre, aff, neg, L) in enumerate(built):
                    for tag, toks, arr in (("a", aff, A), ("n", neg, N)):
                        ids = pre + toks
                        idt = torch.tensor([ids], device=a.device)
                        hs = model(idt, output_hidden_states=True).hidden_states[L_layer].float()[0]
                        base = len(pre) + len(toks) - Lmin
                        for j in range(Lmin):
                            arr[bi, j] = hs[base + j].cpu().numpy()
            return A, N

        Ls = sorted(set(max(1, min(nl, int(round(f * nl)))) for f in fracs))
        per_layer = {}
        for L in Ls:
            A, N = states_at(L)
            d = [A[:, j, :].mean(0) - N[:, j, :].mean(0) for j in range(Lmin)]  # per-position frame diff
            # clouds at each suffix position (aff and neg states stacked)
            clouds = [np.vstack([A[:, j, :], N[:, j, :]]) for j in range(Lmin)]
            Qs = []
            for j in range(Lmin - 1):
                Ac = clouds[j] - clouds[j].mean(0); Bc = clouds[j + 1] - clouds[j + 1].mean(0)
                Qs.append(procrustes(Ac, Bc))
            # raw / transport consecutive
            raw = [float(unit(d[j]) @ unit(d[j + 1])) for j in range(Lmin - 1)]
            tr = [float(unit(Qs[j].T @ unit(d[j])) @ unit(d[j + 1])) for j in range(Lmin - 1)]
            # transport every d_j to the last frame, average, compare to last
            transported = []
            for j in range(Lmin):
                v = d[j].copy()
                for k in range(j, Lmin - 1):
                    v = Qs[k].T @ v
                transported.append(unit(v))
            v_mean_tr = unit(np.sum(transported, axis=0))
            v_last = unit(d[Lmin - 1])
            v_mean_raw = unit(np.sum([unit(x) for x in d], axis=0))
            cos_mean_last_raw = float(v_mean_raw @ v_last)
            cos_mean_last_transport = float(v_mean_tr @ v_last)
            # nulls at the last frame
            rng = np.random.default_rng(7)
            nc = clouds[0].shape[0]
            pi = rng.integers(0, nc, 100); pj = rng.integers(0, nc, 100)
            dshuf = [unit(np.mean([clouds[j][pi[k]] - clouds[j][pj[k]] for k in range(100)], axis=0))
                     for j in range(Lmin)]
            tr_shuf = []
            for j in range(Lmin):
                v = dshuf[j].copy()
                for k in range(j, Lmin - 1):
                    v = Qs[k].T @ v
                tr_shuf.append(unit(v))
            cos_shuf = float(unit(np.sum(tr_shuf, axis=0)) @ v_last)
            vrand = unit(rng.standard_normal(d[0].shape[0]))
            tr_rand = vrand.copy()
            for k in range(Lmin - 1):
                tr_rand = Qs[k].T @ tr_rand
            cos_rand = float(unit(tr_rand) @ v_last)

            per_layer[f"L{L}"] = {"frac": L / nl,
                                  "raw_consecutive": raw, "transport_consecutive": tr,
                                  "cos_mean_last_raw": cos_mean_last_raw,
                                  "cos_mean_last_transport": cos_mean_last_transport,
                                  "cos_shuf_transport": cos_shuf, "cos_rand_transport": cos_rand}
            print(f"  L{L:<3} raw_j {np.mean(raw):+.2f}  trans_j {np.mean(tr):+.2f}  "
                  f"mean-last raw {cos_mean_last_raw:+.2f} -> transport {cos_mean_last_transport:+.2f}  "
                  f"shuf {cos_shuf:+.2f} rand {cos_rand:+.2f}", flush=True)

        results[key] = {"model": name, "n_layers": nl, "suffix_len": int(Lmin), "per_layer": per_layer}
        (out / f"neg_pos_{key}.json").write_text(json.dumps(results[key], indent=2))
        del model
        gc.collect()
        if "cuda" in a.device:
            torch.cuda.empty_cache()

    (out / "neg_pos_all.json").write_text(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
