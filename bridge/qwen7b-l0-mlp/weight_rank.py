#!/usr/bin/env python3
"""Singular-value spectra of the layer-0 weight matrices.

The activation rank is not the weight rank: a truncated SVD of W at rank r is
accurate only if W itself has that rank (or the activation subspace aligns with
it).  This measures the Frobenius-energy ranks of the actual matrices.
"""
import json
import os

import numpy as np
import torch
from safetensors import safe_open

SNAP = os.path.expanduser(
    "~/.cache/huggingface/hub/models--Qwen--Qwen2-7B-Instruct/snapshots/"
    "f2826a00ceef68f0f2b946d945ecc0477ce4450c"
)
WMAP = json.load(open("/tmp/opencode/qwen_full/weight_map.json"))
dev = "cuda" if torch.cuda.is_available() else "cpu"
P = "model.layers.0."
NAMES = {
    "q_proj": "q",
    "k_proj": "k",
    "v_proj": "v",
    "o_proj": "o",
    "gate_proj": "gate",
    "up_proj": "up",
    "down_proj": "down",
}


def spec(W):
    # W is [out, in]; use the smaller Gram
    if W.shape[0] <= W.shape[1]:
        G = W @ W.T
    else:
        G = W.T @ W
    lam = torch.linalg.eigvalsh(G).flip(0).clamp_min(0).cpu().numpy()
    return lam


def erank(lam):
    return float(lam.sum() ** 2 / (lam ** 2).sum())


def ec(lam, f):
    return int(np.searchsorted(np.cumsum(lam) / lam.sum(), f) + 1)


def frac(lam, k):
    return float(lam[:k].sum() / lam.sum())


shards = {}
rows = []
for suffix, short in NAMES.items():
    name = P + "self_attn." + suffix + ".weight" if suffix in ("q_proj", "k_proj", "v_proj", "o_proj") else P + "mlp." + suffix + ".weight"
    sh = WMAP[name]
    if sh not in shards:
        shards[sh] = safe_open(os.path.join(SNAP, sh), framework="pt")
    W = shards[sh].get_tensor(name).float().to(dev)
    lam = spec(W)
    r = dict(name=short, shape=list(W.shape), pr=erank(lam),
             r50=ec(lam, .5), r90=ec(lam, .9), r95=ec(lam, .95), r99=ec(lam, .99),
             t256=frac(lam, 256), t512=frac(lam, 512), t1024=frac(lam, 1024),
             t2048=frac(lam, 2048))
    rows.append(r)
    print(f"{short:>5} {str(tuple(W.shape)):>14} PR={r['pr']:>7.1f} r50={r['r50']:>5d} "
          f"r90={r['r90']:>5d} r95={r['r95']:>5d} r99={r['r99']:>5d} "
          f"t256={r['t256']:.3f} t512={r['t512']:.3f} t1024={r['t1024']:.3f}", flush=True)
    del W
    torch.cuda.empty_cache()

json.dump(rows, open("/tmp/opencode/weight_rank.json", "w"), indent=1)
print("\nsummary (Frobenius energy ranks):")
for r in rows:
    print(f"  {r['name']:>5}: 90% at {r['r90']:>5d}, 95% at {r['r95']:>5d}")
