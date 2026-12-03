#!/usr/bin/env python3
"""Monodromy / horn probe.

Take a loop h(theta) = h0 + rho (cos theta v1 + sin theta v2) in the layer
input plane.  At each theta compute the local Jacobian projected onto a small
basis V (batched +/- finite differences), take the top-r singular subspace
U(theta) of the projected map, and compute the Wilson loop

    O = prod_theta U(theta)^T U(theta+1) * U(last)^T U(0)

whose eigenvalue phases are the Berry phases.  A nonzero phase is a twisted
frame: no global section.  r=1 detects the sign/Moebius flip, r=2 the
continuous rotation.

Also reports the leak of the top directions (the quotient cascade).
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
nl, N, d = H.shape
dev = "cuda" if torch.cuda.is_available() else "cpu"


def basis(k):
    path = f"{OUT}/V{k}_mixed.npy"
    if os.path.exists(path):
        return np.load(path)
    from eigen_strand import top_basis
    out = np.empty((nl, d, k), dtype=np.float32)
    for l in range(nl):
        inp = X0 if l == 0 else np.asarray(H[l - 1])
        out[l] = top_basis(inp, k, "mixed").cpu().numpy()
        print(f"basis {l}", flush=True)
    np.save(path, out)
    return out


def wilson(frames):
    r = frames[0].shape[1]
    O = np.eye(r)
    for i in range(len(frames) - 1):
        O = O @ (frames[i].T @ frames[i + 1])
    O = O @ (frames[-1].T @ frames[0])
    ev = np.linalg.eigvals(O)
    return float(np.max(np.abs(np.angle(ev)))), ev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", default="2,10,17,26,27")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--rho", type=float, default=0.25)
    ap.add_argument("--eps", type=float, default=0.05)
    a = ap.parse_args()
    layers = list(range(nl)) if a.layers == "all" else [int(x) for x in a.layers.split(",")]
    K, NT = a.k, a.n
    V = basis(K)

    tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)
    ids = tok("The quick brown fox jumps over the lazy dog.", return_tensors="pt")["input_ids"].to(dev)
    T = ids.shape[1]
    t0 = T - 1
    model = AutoModelForCausalLM.from_pretrained(
        SNAP, dtype=torch.float16, device_map="cuda", local_files_only=True
    )
    model.eval()

    rows = []
    theta = np.linspace(0, 2 * np.pi, NT, endpoint=False)
    for l in layers:
        Vt = torch.tensor(V[l], device=dev, dtype=torch.float32)  # d x k
        # capture h0 = layer input at the last token
        h0cap = {}
        hh = model.model.layers[l].register_forward_pre_hook(
            lambda _m, args: h0cap.__setitem__("h", args[0][0, t0, :].detach())
        )
        with torch.no_grad():
            model(input_ids=ids, use_cache=False)
        hh.remove()
        h0 = h0cap["h"].float()
        scale = h0.norm().item()

        # two loops: (sink, section0) and (section0, section1)
        loops = [(0, 1), (1, 2), (2, 3)]
        for (i1, i2) in loops:
            v1 = Vt[:, i1] / Vt[:, i1].norm()
            v2 = Vt[:, i2] / Vt[:, i2].norm()
            B = NT * 2 * K
            base = torch.zeros(B, d, device=dev, dtype=torch.float16)
            delta = torch.zeros(B, d, device=dev, dtype=torch.float16)
            for ti, th in enumerate(theta):
                h = h0 + a.rho * scale * (np.cos(th) * v1 + np.sin(th) * v2)
                for j in range(K):
                    r0 = (ti * K + j) * 2
                    base[r0:r0 + 2] = h.to(torch.float16)
                    delta[r0] = a.eps * scale * Vt[:, j].to(torch.float16)
                    delta[r0 + 1] = -a.eps * scale * Vt[:, j].to(torch.float16)

            cap = {}

            def pre(_m, args):
                hs = args[0].clone()
                hs[:, t0, :] = base + delta
                return (hs,) + args[1:]

            def fwd(_m, _args, out):
                o = out if torch.is_tensor(out) else out[0]
                cap["o"] = o[:, t0, :].detach()

            h1 = model.model.layers[l].register_forward_pre_hook(pre)
            h2 = model.model.layers[l].register_forward_hook(fwd)
            with torch.no_grad():
                model(input_ids=ids.repeat(B, 1), use_cache=False)
            h1.remove(); h2.remove()
            o = cap["o"].float()
            # per-theta projected Jacobian (keep the full D for the leak)
            Ds, Ms = [], []
            for ti in range(NT):
                D = torch.stack(
                    [(o[(ti * K + j) * 2] - o[(ti * K + j) * 2 + 1]) for j in range(K)], dim=1
                )
                Ds.append(D)
                Ms.append((Vt.T @ D).cpu().numpy())
            # top-r singular subspaces, mapped back to d space
            out = {}
            g12 = []; g23 = []
            for ti in range(NT):
                svs = np.linalg.svd(Ms[ti], compute_uv=False)
                g12.append(float(svs[0] - svs[1]))
                g23.append(float(svs[1] - svs[2]))
            for r in (1, 2):
                frames = []
                for ti in range(NT):
                    u, s, vh = np.linalg.svd(Ms[ti])
                    A = vh[:r].T                     # k x r
                    U = (Vt @ torch.tensor(A, device=dev, dtype=torch.float32)).cpu().numpy()
                    frames.append(U)
                phase, ev = wilson(frames)
                out[r] = dict(phase=phase, eig=[[float(x.real), float(x.imag)] for x in ev])
            # cascade: leaks of the top-4 singular directions
            leaks = []
            for ti in (0,):
                u, s, vh = np.linalg.svd(Ms[ti])
                for j in range(min(4, K)):
                    A = torch.tensor(vh[j], device=dev, dtype=torch.float32)
                    U = Vt @ A
                    U = U / (U.norm() + 1e-30)
                    Ju = Ds[ti] @ A
                    Ju = Ju / (Ju.norm() + 1e-30)
                    par = (Ju @ U) * U
                    leaks.append(float((Ju - par).norm()))
            rows.append(dict(layer=l, loop=[i1, i2], r1=out[1], r2=out[2], leaks=leaks,
                             g12_min=float(min(g12)), g23_min=float(min(g23))))
            print(f"l{l:>2} loop({i1},{i2}) r1_phase={out[1]['phase']:.4f} "
                  f"r2_phase={out[2]['phase']:.4f} g12_min={min(g12):.3g} "
                  f"g23_min={min(g23):.3g} leaks={[round(x,3) for x in leaks]}", flush=True)

    json.dump(rows, open(f"{OUT}/monodromy.json", "w"), indent=1)


if __name__ == "__main__":
    main()
