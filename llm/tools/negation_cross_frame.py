#!/usr/bin/env python3
"""Cross-frame null for the position-axis transport.

Position-axis transport unified the negation mean-vs-last split (raw ~0.6 ->
transport ~1.0, random ~0.0). Is that frame-specific, or a generic property of the
representation cloud? Run the same probe for several contrasts:

  negation : "The {n} is {ad} ..."      / "The {n} is not {ad} ..."
  certainty: "It is certain that ..."   / "It is possible that ..."
  tense    : "The {n} walks ..."        / "The {n} walked ..."
  number   : "The {n} is {ad} ..."      / "The {n}s are {ad} ..."
  content  : "The {n} is {ad} ..."      / "The {n2} is {ad} ..."   (noun swap, NOT a frame)
  random   : two unrelated affirmative sentences                     (label-shuffled null)

For each: per-position frame difference along the shared suffix, Procrustes
(position-axis) transport, mean-vs-last raw and transported cosine, random null.

If every contrast (including content/random) unifies to ~1.0, the section is a
cloud property, not frame-specific. If only the frames unify, it is frame-specific.

    python llm/tools/negation_cross_frame.py --models qwen25-1.5b-instruct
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
SUF = " right here today ."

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


PROC_MODE = "thin"


def procrustes(A, B):
    if PROC_MODE == "full":
        M = A.T @ B
        U, S, Vt = np.linalg.svd(M, full_matrices=False)
        return U @ Vt
    # thin: orthogonal R minimising ||B - A R||_F via thin SVDs (data-subspace)
    Ua, Sa, Vta = np.linalg.svd(A, full_matrices=False)
    Ub, Sb, Vtb = np.linalg.svd(B, full_matrices=False)
    N = (Sa[:, None] * (Ua.T @ Ub)) * Sb[None, :]
    Un, Sn, Vn = np.linalg.svd(N, full_matrices=False)
    return Vta.T @ (Un @ Vn.T) @ Vtb


def frame_pairs(frame):
    rng = np.random.default_rng(11)
    p = []
    if frame == "negation":
        p = [(f"The {n} is {ad}{SUF}", f"The {n} is not {ad}{SUF}") for n in NOUNS for ad in ADJ]
    elif frame == "certainty":
        p = [(f"It is certain that the {n} is {ad}{SUF}", f"It is possible that the {n} is {ad}{SUF}")
             for n in NOUNS for ad in ADJ]
    elif frame == "tense":
        p = [(f"The {n} walks{SUF}", f"The {n} walked{SUF}") for n in NOUNS]
    elif frame == "number":
        p = [(f"The {n} is {ad}{SUF}", f"The {n}s are {ad}{SUF}") for n in NOUNS for ad in ADJ]
    elif frame == "content":
        others = rng.permutation(len(NOUNS))
        for i, n in enumerate(NOUNS):
            n2 = NOUNS[others[i]] if NOUNS[others[i]] != n else NOUNS[(others[i] + 1) % len(NOUNS)]
            for ad in ADJ:
                p.append((f"The {n} is {ad}{SUF}", f"The {n2} is {ad}{SUF}"))
    elif frame == "random":
        base = [(f"The {n} is {ad}{SUF}", None) for n in NOUNS for ad in ADJ]
        perm = rng.permutation(len(base))
        p = [(base[i][0], base[(perm[i] + 1) % len(base)][0]) for i in range(len(base))]
    return p


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", default="qwen25-1.5b-instruct")
    ap.add_argument("--frames", default="negation,certainty,tense,number,content,random")
    ap.add_argument("--fracs", default="0.6,0.8")
    ap.add_argument("--pairs", type=int, default=50)
    ap.add_argument("--procrustes", choices=["thin", "full"], default="thin")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(REPO / "target" / "negation-cross-frame"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    fracs = [float(x) for x in a.fracs.split(",")]
    frames = [x.strip() for x in a.frames.split(",") if x.strip()]
    global PROC_MODE
    PROC_MODE = a.procrustes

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
        Ls = sorted(set(max(1, min(nl, int(round(f * nl)))) for f in fracs))

        def align(pairs):
            built, used = [], 0
            for aff_t, neg_t in pairs:
                if used >= a.pairs:
                    break
                # tokenize the full sequences and align by common suffix
                aff = tok(aff_t, add_special_tokens=False)["input_ids"]
                neg = tok(neg_t, add_special_tokens=False)["input_ids"]
                L = min(len(aff), len(neg))
                while L > 0 and aff[len(aff) - L:] != neg[len(neg) - L:]:
                    L -= 1
                if L >= 2:
                    built.append((aff, neg, L)); used += 1
            return built

        def metrics(built, L_layer):
            Lmin = min(b[2] for b in built)
            built = [b for b in built if b[2] == Lmin]
            Nb = len(built)
            A = np.zeros((Nb, Lmin, model.config.hidden_size)); N = np.zeros((Nb, Lmin, model.config.hidden_size))
            with torch.no_grad():
                for bi, (aff, neg, _) in enumerate(built):
                    for toks, arr in ((aff, A), (neg, N)):
                        idt = torch.tensor([toks], device=a.device)
                        hs = model(idt, output_hidden_states=True).hidden_states[L_layer].float()[0]
                        base = len(toks) - Lmin
                        for j in range(Lmin):
                            arr[bi, j] = hs[base + j].cpu().numpy()
            finite = np.isfinite(A).all(axis=(1, 2)) & np.isfinite(N).all(axis=(1, 2))
            A, N = A[finite], N[finite]
            if A.shape[0] < 5:
                return None
            d = [A[:, j, :].mean(0) - N[:, j, :].mean(0) for j in range(Lmin)]
            clouds = [np.vstack([A[:, j, :], N[:, j, :]]) for j in range(Lmin)]
            Qs = [procrustes(clouds[j] - clouds[j].mean(0), clouds[j + 1] - clouds[j + 1].mean(0))
                  for j in range(Lmin - 1)]
            raw = [float(unit(d[j]) @ unit(d[j + 1])) for j in range(Lmin - 1)]
            tr = [float(unit(Qs[j].T @ unit(d[j])) @ unit(d[j + 1])) for j in range(Lmin - 1)]
            transported = []
            for j in range(Lmin):
                v = d[j].copy()
                for k in range(j, Lmin - 1):
                    v = Qs[k].T @ v
                transported.append(unit(v))
            v_mean_tr = unit(np.sum(transported, axis=0))
            v_last = unit(d[Lmin - 1])
            v_mean_raw = unit(np.sum([unit(x) for x in d], axis=0))
            rng = np.random.default_rng(7)
            vrand = unit(rng.standard_normal(d[0].shape[0]))
            tr_rand = vrand.copy()
            for k in range(Lmin - 1):
                tr_rand = Qs[k].T @ tr_rand
            cos_rand = float(unit(tr_rand) @ v_last)
            return {"Lmin": Lmin, "nb": int(A.shape[0]),
                    "raw_j": float(np.mean(raw)), "trans_j": float(np.mean(tr)),
                    "ml_raw": float(v_mean_raw @ v_last),
                    "ml_transport": float(v_mean_tr @ v_last), "rand": cos_rand}

        per = {}
        for frame in frames:
            built = align(frame_pairs(frame))
            if len(built) < 5:
                per[frame] = None; continue
            row = {}
            for L in Ls:
                m = metrics(built, L)
                if m is not None:
                    row[f"L{L}"] = m
            per[frame] = row
            if not row:
                print(f"  {frame:>10}: skipped (non-finite)", flush=True); continue
            ms = list(row.values())
            print(f"  {frame:>10}: ml_raw {np.mean([x['ml_raw'] for x in ms]):+.2f}  "
                  f"ml_transport {np.mean([x['ml_transport'] for x in ms]):+.2f}  "
                  f"raw_j {np.mean([x['raw_j'] for x in ms]):+.2f}  trans_j {np.mean([x['trans_j'] for x in ms]):+.2f}  "
                  f"rand {np.mean([x['rand'] for x in ms]):+.2f}", flush=True)

        results[key] = {"model": name, "n_layers": nl, "frames": per}
        (out / f"neg_xframe_{key}.json").write_text(json.dumps(results[key], indent=2))
        del model
        gc.collect()
        if "cuda" in a.device:
            torch.cuda.empty_cache()

    (out / "neg_xframe_all.json").write_text(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
