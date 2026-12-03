#!/usr/bin/env python3
"""Solve for the dynamical eigen-strand of each decoder layer.

We restrict to the top-k input subspace V (the leading PCs of the layer
input).  For each basis vector v_j we compute the local directional
derivative J v_j at the last token of a representative sequence (batched
+/- finite difference).  Then M = V^T J V, and the eigenvectors of M give
directions u = V a whose response stays in the subspace.  For each real
eigenvector we report the true leak

    leak(u) = || J u - (J u . u) u || / || J u ||

and the response gain ||J u||.  The top-PC leak is included for comparison.
"""
import argparse
import json
import os

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

SNAP = os.path.expanduser(
    "~/.cache/huggingface/hub/models--Qwen--Qwen2-7B-Instruct/snapshots/"
    "f2826a00ceef68f0f2b946d945ecc0477ce4450c"
)
OUT = "/tmp/opencode/shape_atlas_fp16"
H = np.load(f"{OUT}/H.npy", mmap_mode="r")
X0 = np.load(f"{OUT}/X0.npy")
U_TOP = np.load(f"{OUT}/strands.npy")
nl, N, d = H.shape
LEAK = {r["layer"]: r for r in json.load(open(f"{OUT}/leak.json"))}
dev = "cuda" if torch.cuda.is_available() else "cpu"


def top_basis(X, k, mode="uncentered"):
    Xt = torch.tensor(np.asarray(X), device=dev, dtype=torch.float32)
    if mode == "uncentered":
        _U, _S, V = torch.svd_lowrank(Xt, q=min(k + 8, Xt.shape[0]), niter=4)
        return V[:, :k].contiguous()
    if mode == "centered":
        Xc = Xt - Xt.mean(0, keepdim=True)
        _U, _S, V = torch.svd_lowrank(Xc, q=min(k + 8, Xt.shape[0]), niter=4)
        return V[:, :k].contiguous()
    if mode == "mixed":
        # one common strand (uncentred top PC) + k-1 section PCs, orthogonalised
        u0 = top_basis(X, 1, "uncentered")[:, 0]
        Xc = Xt - Xt.mean(0, keepdim=True)
        _U, _S, Vc = torch.svd_lowrank(Xc, q=min(k + 7, Xt.shape[0]), niter=4)
        Vc = Vc[:, : k - 1]
        Vc = Vc - u0[:, None] * (u0[None, :] @ Vc)
        Vc = Vc / (Vc.norm(dim=0, keepdim=True) + 1e-30)
        return torch.cat([u0[:, None], Vc], dim=1).contiguous()
    raise ValueError(mode)


def bases(k, mode):
    path = f"{OUT}/V{k}_{mode}.npy"
    if os.path.exists(path):
        return np.load(path)
    out = np.empty((nl, d, k), dtype=np.float32)
    for l in range(nl):
        inp = X0 if l == 0 else np.asarray(H[l - 1])
        out[l] = top_basis(inp, k, mode).cpu().numpy()
        print(f"basis {l}", flush=True)
    np.save(path, out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", default="all")
    ap.add_argument("--k", type=int, default=24)
    ap.add_argument("--eps", type=float, default=0.05)
    ap.add_argument("--basis", default="uncentered",
                    choices=["uncentered", "centered", "mixed"])
    a = ap.parse_args()
    layers = list(range(nl)) if a.layers == "all" else [int(x) for x in a.layers.split(",")]
    K = a.k
    V = bases(K, a.basis)

    tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)
    ids = tok("The quick brown fox jumps over the lazy dog.", return_tensors="pt")["input_ids"].to(dev)
    T = ids.shape[1]
    t0 = T - 1
    model = AutoModelForCausalLM.from_pretrained(
        SNAP, dtype=torch.float16, device_map="cuda", local_files_only=True
    )
    model.eval()
    B = 2 * K
    ii = ids.repeat(B, 1)
    am = torch.ones_like(ii)

    rows = []
    for l in layers:
        Vt = torch.tensor(V[l], device=dev, dtype=torch.float32)  # d x k
        delta = torch.zeros(B, d, device=dev, dtype=torch.float16)
        for j in range(K):
            delta[2 * j] = a.eps * Vt[:, j].to(torch.float16)
            delta[2 * j + 1] = -a.eps * Vt[:, j].to(torch.float16)

        cap = {}

        def pre(_m, args):
            hs = args[0].clone()
            h0 = hs[0, t0, :]
            scale = h0.norm()
            hs[:, t0, :] = hs[:, t0, :] + scale * delta
            return (hs,) + args[1:]

        def fwd(_m, _args, out):
            o = out if torch.is_tensor(out) else out[0]
            cap["o"] = o[:, t0, :].detach()

        h1 = model.model.layers[l].register_forward_pre_hook(pre)
        h2 = model.model.layers[l].register_forward_hook(fwd)
        with torch.no_grad():
            model(input_ids=ii, attention_mask=am, use_cache=False)
        h1.remove(); h2.remove()

        o = cap["o"].float()                       # B x d
        # recover the scale used: identical inputs, so use the first row's input norm
        h0n = None
        D = torch.stack([(o[2 * j] - o[2 * j + 1]) / (2 * a.eps) for j in range(K)], dim=1)
        # D columns are J v_j up to the (shared) h0 norm factor; the norm cancels
        # in leak, and gain is reported in normalised units.
        M = (Vt.T @ D).cpu().numpy()               # k x k
        # fair baseline: the top corpus strand projected into the same subspace,
        # measured with the same local (last-token) operator
        ut = torch.tensor(U_TOP[l], device=dev, dtype=torch.float32)
        at = torch.linalg.lstsq(Vt, ut[:, None]).solution[:, 0]
        u_t = Vt @ at
        u_t = u_t / (u_t.norm() + 1e-30)
        Ju_t = D @ at
        par_t = (Ju_t @ u_t) * u_t
        leak_top_local = float((Ju_t - par_t).norm() / (Ju_t.norm() + 1e-30))
        evals, evecs = np.linalg.eig(M)
        cand = []
        for idx in range(K):
            aa = evecs[:, idx]
            if np.abs(aa.imag).max() > 1e-6:
                continue
            aa = aa.real
            aa = aa / (np.linalg.norm(aa) + 1e-30)
            at = torch.tensor(aa, device=dev, dtype=torch.float32)
            u = Vt @ at
            u = u / (u.norm() + 1e-30)
            Ju = D @ at
            gain = Ju.norm().item()
            if gain < 1e-9:
                continue
            par = (Ju @ u) * u
            leak = ((Ju - par).norm() / Ju.norm()).item()
            eig = float(Ju @ u)
            resid = float((Ju - eig * u).norm() / Ju.norm())
            align = float(abs(u @ torch.tensor(U_TOP[l], device=dev, dtype=torch.float32)))
            cand.append(dict(leak=leak, gain=gain, eig=eig, resid=resid, align=align))
        cand.sort(key=lambda x: x["leak"])
        top = cand[0]
        rows.append(dict(layer=l, leak_top=LEAK[l]["leak"],
                         leak_top_local=leak_top_local, best=top, cand=cand[:3]))
        print(f"l{l:>2} leak_top={LEAK[l]['leak']:.4f} local_top={leak_top_local:.4f} "
              f"-> leak_eig={top['leak']:.4f} gain={top['gain']:.3f} "
              f"eig={top['eig']:+.3f} resid={top['resid']:.4f} "
              f"align_top={top['align']:.3f}", flush=True)

    json.dump(rows, open(f"{OUT}/eigen.json", "w"), indent=1)


if __name__ == "__main__":
    main()
