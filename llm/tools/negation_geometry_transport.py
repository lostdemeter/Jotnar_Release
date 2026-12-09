#!/usr/bin/env python3
"""Geometric transport probe: is the frame a transported SECTION or a statistical drift?

Every prior metric was statistical (mean-pooled difference, cosine, thresholded
fractions). Geometry asks a different question: treat the frame direction at layer
L as a tangent vector v_L; estimate the network's layer-to-layer connection Q_L as
the orthogonal (Procrustes) map of the centred state cloud H_L -> H_{L+1}; then
parallel-transport v_L and compare it to v_{L+1}.

  cos_raw(L)       = <v_L, v_{L+1}>            (statistics: the drift)
  cos_transport(L) = <Q_L v_L, v_{L+1}>        (geometry: after transport)
  holonomy(L)      = angle(Q_L v_L, v_{L+1})   (the genuine change)

If cos_transport >> cos_raw, the frame is one geometric section that the network
rotates — the "drift" was the coordinate change, and statistics misled us. If both
stay low, the frame genuinely changes layer to layer (the split is intrinsic).
Also reports the cumulative transport from the first to the last layer.

    python llm/tools/negation_geometry_transport.py --models qwen25-1.5b-instruct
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


def procrustes(A, B):
    """Orthogonal Q minimising ||B - A Q||_F for centred A, B (N x d)."""
    M = A.T @ B
    U, S, Vt = np.linalg.svd(M, full_matrices=False)
    return U @ Vt


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", default="qwen25-1.5b-instruct")
    ap.add_argument("--fracs", default="0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(REPO / "target" / "negation-geometry"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    fracs = [float(x) for x in a.fracs.split(",")]

    import gc
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    pairs = [(f"The {n} is {ad}.", f"The {n} is not {ad}.") for n in NOUNS for ad in ADJ]
    rng = np.random.default_rng(a.seed)
    idx = rng.permutation(len(pairs))
    ntr = int(round(0.75 * len(pairs)))
    tr = idx[:ntr]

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

        texts = [t for p in pairs for t in p]  # pos,neg interleaved
        def last_states(L):
            H = np.zeros((len(texts), model.config.hidden_size), dtype=np.float64)
            with torch.no_grad():
                for i in range(0, len(texts), 16):
                    enc = tok(texts[i:i + 16], return_tensors="pt", padding=True, truncation=True,
                              max_length=128).to(a.device)
                    hs = model(**enc, output_hidden_states=True).hidden_states[L].float()
                    pos = enc["attention_mask"].sum(1).long() - 1
                    H[i:i + len(enc["input_ids"])] = hs[torch.arange(len(enc["input_ids"])), pos].cpu().numpy()
            return H

        Ls = sorted(set(max(1, min(nl, int(round(f * nl)))) for f in fracs))
        st = {L: last_states(L) for L in Ls}
        # frame direction at each layer (last-token, train)
        v = {}
        for L in Ls:
            H = st[L]
            D = H[0::2] - H[1::2]
            v[L] = unit(D[tr].mean(0))
        # nulls: a generic cloud-difference direction and a global random direction
        ncloud = st[Ls[0]].shape[0]
        rng2 = np.random.default_rng(123)
        pi = rng2.integers(0, ncloud, size=100); pj = rng2.integers(0, ncloud, size=100)
        v_shuf = {L: unit(np.mean([st[L][pi[k]] - st[L][pj[k]] for k in range(100)], axis=0)) for L in Ls}
        v_rand = unit(rng2.standard_normal(st[Ls[0]].shape[1]))

        # Procrustes connection between consecutive sampled layers, on centred clouds
        rows = []
        Qs = {}
        for i in range(len(Ls) - 1):
            La, Lb = Ls[i], Ls[i + 1]
            A = st[La] - st[La].mean(0); B = st[Lb] - st[Lb].mean(0)
            Q = procrustes(A, B)
            Qs[(La, Lb)] = Q
            cos_raw = float(v[La] @ v[Lb])
            vhat = unit(Q.T @ v[La])          # column difference transports as Q^T d
            cos_tr = float(vhat @ v[Lb])
            cos_shuf = float(unit(Q.T @ v_shuf[La]) @ v_shuf[Lb])
            cos_rand = float(unit(Q.T @ v_rand) @ v_rand)
            rows.append({"from": La, "to": Lb, "cos_raw": cos_raw, "cos_transport": cos_tr,
                         "cos_transport_shuf": cos_shuf, "cos_transport_rand": cos_rand})

        # cumulative transport from first to last
        vhat = v[Ls[0]].copy()
        for i in range(len(Ls) - 1):
            vhat = Qs[(Ls[i], Ls[i + 1])].T @ vhat
            vhat = unit(vhat)
        cum_cos = float(vhat @ v[Ls[-1]])

        mean_raw = float(np.mean([r["cos_raw"] for r in rows]))
        mean_tr = float(np.mean([r["cos_transport"] for r in rows]))
        mean_shuf = float(np.mean([r["cos_transport_shuf"] for r in rows]))
        mean_rand = float(np.mean([r["cos_transport_rand"] for r in rows]))
        results[key] = {"model": name, "n_layers": nl, "layers": Ls, "rows": rows,
                        "mean_cos_raw": mean_raw, "mean_cos_transport": mean_tr,
                        "mean_cos_transport_shuf": mean_shuf, "mean_cos_transport_rand": mean_rand,
                        "cumulative_cos": cum_cos}
        (out / f"neg_geo_{key}.json").write_text(json.dumps(results[key], indent=2))

        print(f"  {'pair':>10} {'cos_raw':>8} {'transport':>10} {'shuf':>7} {'rand':>7}")
        for r in rows:
            print(f"  {r['from']:>4}->{r['to']:<4} {r['cos_raw']:>+8.2f} {r['cos_transport']:>+10.2f} "
                  f"{r['cos_transport_shuf']:>+7.2f} {r['cos_transport_rand']:>+7.2f}")
        print(f"  MEAN  raw {mean_raw:+.2f}  transport {mean_tr:+.2f}  shuf {mean_shuf:+.2f}  "
              f"rand {mean_rand:+.2f}   cumulative {cum_cos:+.2f}", flush=True)
        del model, st
        gc.collect()
        if "cuda" in a.device:
            torch.cuda.empty_cache()

    (out / "neg_geo_all.json").write_text(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
