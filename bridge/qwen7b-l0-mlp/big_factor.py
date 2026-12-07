#!/usr/bin/env python3
"""Build section factors for all 28 layers (scenario B ranks)."""
import argparse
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
SEC = "/tmp/opencode/bigsec"
OUT = "/tmp/opencode/bigfactors"
os.makedirs(OUT, exist_ok=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"
nl = 28
MAX = 3000
R = {"q": 2500, "o": 2500, "gate": 2500, "up": 2500, "down": 2500}
MATS = {
    "q": ("self_attn.q_proj.weight", "n1", "q"),
    "o": ("self_attn.o_proj.weight", "attn_in", "o_out"),
    "gate": ("mlp.gate_proj.weight", "n2", "gate"),
    "up": ("mlp.up_proj.weight", "n2", "up"),
    "down": ("mlp.down_proj.weight", "act", "down_out"),
}
shards = {}


def load(name):
    sh = WMAP[name]
    if sh not in shards:
        shards[sh] = safe_open(os.path.join(SNAP, sh), framework="pt")
    return shards[sh].get_tensor(name).float().to(dev)


def top_right(X, r):
    G = X @ X.T
    lam, U = torch.linalg.eigh(G)
    lam = lam.flip(0).clamp_min(0)
    U = U.flip(1)
    keep = int((lam > lam[0] * 1e-10).sum())
    r_eff = max(1, min(r, keep))
    U = U[:, :r_eff]
    V = torch.linalg.qr(X.T @ U).Q
    return V, r_eff


_ap = argparse.ArgumentParser()
_ap.add_argument("--layers", default="all")
_ap.add_argument("--mats", default="")
_a = _ap.parse_args()
only = set(_a.mats.split(",")) if _a.mats else None
layers = list(range(nl)) if _a.layers == "all" else [int(x) for x in _a.layers.split(",")]
old = {}
if os.path.exists(f"{OUT}/factor_errors.json"):
    old = {(r["layer"], r["mat"]): r for r in json.load(open(f"{OUT}/factor_errors.json"))}
rows = []
for l in layers:
    P = f"model.layers.{l}."
    for short, (wname, xin, yout) in MATS.items():
        if only is not None and short not in only:
            continue
        r = R[short]
        W = load(P + wname)
        X = torch.tensor(np.load(f"{SEC}/l{l}_{xin}.npy").astype(np.float32), device=dev)
        Y = torch.tensor(np.load(f"{SEC}/l{l}_{yout}.npy").astype(np.float32), device=dev)
        if X.shape[0] > MAX:
            idx = np.random.default_rng(0).choice(X.shape[0], MAX, replace=False)
            X = X[idx]; Y = Y[idx]
        bias_name = P + wname.replace(".weight", ".bias")
        if bias_name in WMAP:
            Y = Y - load(bias_name).to(dev)
        Uin, r_in = top_right(X, r)
        Uout, r_out = top_right(Y, r)
        C = Uout.T @ W @ Uin
        A = Uout @ C
        B = Uin.T
        Yh = (X @ Uin) @ C.T @ Uout.T
        e = float((Y - Yh).norm() / (Y.norm() + 1e-30))
        np.save(f"{OUT}/l{l}_{short}_A.npy", A.to(torch.float16).cpu().numpy())
        np.save(f"{OUT}/l{l}_{short}_B.npy", B.to(torch.float16).cpu().numpy())
        rows.append(dict(layer=l, mat=short, r=r, r_in=r_in, r_out=r_out, err=e,
                         a=list(A.shape), b=list(B.shape)))
        print(f"l{l:>2} {short:>5} r={r:>4} err={e:.4f} A{A.shape} B{B.shape}", flush=True)
        del W, X, Y, Uin, Uout, C, A, B, Yh
        torch.cuda.empty_cache()

for r in rows:
    old[(r["layer"], r["mat"])] = r
json.dump(list(old.values()), open(f"{OUT}/factor_errors.json", "w"), indent=1)
print("done", flush=True)
