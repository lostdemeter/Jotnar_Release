#!/usr/bin/env python3
"""Section-restricted factorization error on the corpus activations.

For each matrix, factor W on the visited input/output subspaces:
    U_in  = top-r right singular vectors of the actual input
    U_out = top-r right singular vectors of the actual output
    C     = U_out^T W U_in
    Y_hat = (X_in U_in) C^T U_out^T
and compare with the naive rank-r SVD of W.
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
S = "/tmp/opencode/section0"
dev = "cuda" if torch.cuda.is_available() else "cpu"
P = "model.layers.0."
MATS = [
    ("q", "self_attn.q_proj.weight", "n1", "q"),
    ("k", "self_attn.k_proj.weight", "n1", "k"),
    ("v", "self_attn.v_proj.weight", "n1", "v"),
    ("o", "self_attn.o_proj.weight", "attn_in", "o_out"),
    ("gate", "mlp.gate_proj.weight", "n2", "gate"),
    ("up", "mlp.up_proj.weight", "n2", "up"),
    ("down", "mlp.down_proj.weight", "act", "down_out"),
]
RANKS = [256, 512, 1024, 2048]
shards = {}
rows = []


def load(name):
    sh = WMAP[name]
    if sh not in shards:
        shards[sh] = safe_open(os.path.join(SNAP, sh), framework="pt")
    return shards[sh].get_tensor(name).float().to(dev)


def err(Y, Yh):
    return float((Y - Yh).norm() / (Y.norm() + 1e-30))


for short, wname, xin_name, y_name in MATS:
    W = load(P + wname)                       # [d_out, d_in]
    X = torch.tensor(np.load(f"{S}/{xin_name}.npy").astype(np.float32), device=dev)
    Y = torch.tensor(np.load(f"{S}/{y_name}.npy").astype(np.float32), device=dev)
    # q/k/v have biases; the factorization covers the linear part, the bias is kept exactly
    bias_name = P + wname.replace(".weight", ".bias")
    if bias_name in WMAP:
        Y = Y - load(bias_name).to(dev)
    d_in, d_out = W.shape[1], W.shape[0]
    qmax = min(max(RANKS) + 8, min(X.shape[0], d_in) - 1)
    _u, _s, Vx = torch.svd_lowrank(X, q=qmax, niter=4)
    qo = min(max(RANKS) + 8, min(Y.shape[0], d_out) - 1)
    _u, _s, Vo = torch.svd_lowrank(Y, q=qo, niter=4)
    qw = min(max(RANKS) + 8, min(W.shape) - 1)
    Uw, Sw, Vw = torch.svd_lowrank(W, q=qw, niter=4)
    for r in RANKS:
        r_in = min(r, Vx.shape[1])
        r_out = min(r, Vo.shape[1], d_out)
        Uin = Vx[:, :r_in]
        Uout = Vo[:, :r_out]
        C = Uout.T @ W @ Uin
        Yh = (X @ Uin) @ C.T @ Uout.T
        e_sec = err(Y, Yh)
        # naive global SVD at r (from the max-rank SVD)
        Wr = (Uw[:, :r] * Sw[:r]) @ Vw[:, :r].T
        e_svd = err(Y, X @ Wr.T)
        rows.append(dict(mat=short, r=r, r_in=r_in, r_out=r_out,
                         section=e_sec, svd=e_svd,
                         ratio=r_in * (d_in + d_out) / (d_in * d_out)))
        print(f"{short:>5} r={r:>4} in={r_in:>4} out={r_out:>4} "
              f"section={e_sec:.4f} global_svd={e_svd:.4f} "
              f"storage={rows[-1]['ratio']:.1%}", flush=True)
    del W, X, Y
    torch.cuda.empty_cache()

json.dump(rows, open(f"{S}/factor_profile.json", "w"), indent=1)
print("\nbest per matrix at r=512 / 1024:")
for m in ("q", "k", "v", "o", "gate", "up", "down"):
    for r in (512, 1024):
        c = [x for x in rows if x["mat"] == m and x["r"] == r]
        if c:
            c = c[0]
            print(f"  {m:>5} r={r:>4}: section {c['section']:.3f}  svd {c['svd']:.3f}  storage {c['ratio']:.1%}")
