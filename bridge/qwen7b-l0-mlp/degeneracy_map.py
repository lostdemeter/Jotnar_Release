#!/usr/bin/env python3
"""Map local Berry curvature (plaquette phases) for several layer/plane cases.

Each case: grid over h(a,b) = h0 + scale*(a v1 + b v2), local Jacobian on the
mixed basis V at each point (batched +/- finite differences), top-2 singular
frame, Wilson-loop phase of every elementary plaquette.  Phase pi marks an
enclosed degeneracy ("horn").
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


def capture_h0(model, ids, l, t0):
    cap = {}
    hh = model.model.layers[l].register_forward_pre_hook(
        lambda _m, args: cap.__setitem__("h", args[0][0, t0, :].detach())
    )
    with torch.no_grad():
        model(input_ids=ids, use_cache=False)
    hh.remove()
    return cap["h"].float()


def grid_jacobians(model, ids, l, t0, Vt, h0, plane, n, rho, K, eps, chunk):
    i1, i2 = plane
    scale = h0.norm().item()
    v1 = Vt[:, i1] / Vt[:, i1].norm()
    v2 = Vt[:, i2] / Vt[:, i2].norm()
    aa = np.linspace(-rho, rho, n)
    pts = [(x, y) for x in aa for y in aa]
    Us, Ss = [], []
    for st in range(0, len(pts), chunk):
        batch = pts[st:st + chunk]
        B = len(batch) * 2 * K
        base = torch.zeros(B, d, device=dev, dtype=torch.float16)
        delta = torch.zeros(B, d, device=dev, dtype=torch.float16)
        for pi, (x, y) in enumerate(batch):
            h = h0 + scale * (x * v1 + y * v2)
            for j in range(K):
                r = (pi * K + j) * 2
                base[r:r + 2] = h.to(torch.float16)
                delta[r] = eps * scale * Vt[:, j].to(torch.float16)
                delta[r + 1] = -eps * scale * Vt[:, j].to(torch.float16)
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
        for pi in range(len(batch)):
            D = torch.stack(
                [(o[(pi * K + j) * 2] - o[(pi * K + j) * 2 + 1]) for j in range(K)], dim=1
            )
            M = Vt.T @ D
            _u, s, vh = torch.linalg.svd(M)
            A = vh[:2].T
            Us.append((Vt @ A).cpu().numpy())
            Ss.append(s.cpu().numpy())
    return aa, Us, Ss, scale


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default="22:2,3;22:0,1;23:2,3;23:0,1;20:1,2;20:2,3;12:0,1;5:0,1;19:2,3;24:1,2")
    ap.add_argument("--n", type=int, default=15)
    ap.add_argument("--rho", type=float, default=0.35)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--eps", type=float, default=0.05)
    ap.add_argument("--chunk", type=int, default=24)
    a = ap.parse_args()
    K = a.k
    V = np.load(f"{OUT}/V{K}_mixed.npy")

    tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)
    ids = tok("The quick brown fox jumps over the lazy dog.", return_tensors="pt")["input_ids"].to(dev)
    T = ids.shape[1]
    t0 = T - 1
    model = AutoModelForCausalLM.from_pretrained(
        SNAP, dtype=torch.float16, device_map="cuda", local_files_only=True
    )
    model.eval()

    h0_cache = {}
    summary = []
    for case in a.cases.split(";"):
        lay, pl = case.split(":")
        l = int(lay)
        plane = [int(x) for x in pl.split(",")]
        Vt = torch.tensor(V[l], device=dev, dtype=torch.float32)
        if l not in h0_cache:
            h0_cache[l] = capture_h0(model, ids, l, t0)
        h0 = h0_cache[l]
        aa, Us, Ss, scale = grid_jacobians(
            model, ids, l, t0, Vt, h0, plane, a.n, a.rho, K, a.eps, a.chunk
        )
        n = a.n
        phase = np.zeros((n - 1, n - 1))
        for i in range(n - 1):
            for j in range(n - 1):
                U00 = Us[i * n + j]; U10 = Us[(i + 1) * n + j]
                U11 = Us[(i + 1) * n + j + 1]; U01 = Us[i * n + j + 1]
                O = U00.T @ U10 @ U10.T @ U11 @ U11.T @ U01 @ U01.T @ U00
                ev = np.linalg.eigvals(O)
                phase[i, j] = float(np.max(np.abs(np.angle(ev))))
        npis = int((phase > 1.5).sum())
        gaps = np.array([float(s[1] - s[2]) for s in Ss]).reshape(n, n)
        idx = np.unravel_index(np.argmin(gaps), gaps.shape)
        summary.append(dict(layer=l, plane=plane, n=n, pi_plaquettes=npis,
                            g23_min=float(gaps[idx]),
                            degeneracy=[float(aa[idx[0]]), float(aa[idx[1]])]))
        print(f"\n=== layer {l} plane {plane}: pi plaquettes {npis}, "
              f"g23_min {gaps[idx]:.4g} at ({aa[idx[0]]:+.3f},{aa[idx[1]]:+.3f}) ===")
        for i in range(n - 1):
            print("".join("#" if phase[i, j] > 1.5 else "." for j in range(n - 1)))
        json.dump(dict(layer=l, plane=plane, n=n, rho=a.rho, phase=phase.tolist(),
                       g23=gaps.tolist()), open(f"{OUT}/degeneracy_l{l}_p{plane[0]}{plane[1]}.json", "w"), indent=1)
        np.save(f"{OUT}/frames_l{l}_p{plane[0]}{plane[1]}.npy", np.stack(Us))
        print(f"saved frames {OUT}/frames_l{l}_p{plane[0]}{plane[1]}.npy", flush=True)

    json.dump(summary, open(f"{OUT}/degeneracy_summary.json", "w"), indent=1)
    print("\nsummary:")
    for s in summary:
        print(f"  l{s['layer']:>2} plane {tuple(s['plane'])}: {s['pi_plaquettes']} pi, "
              f"g23_min {s['g23_min']:.4g} at {tuple(round(x,3) for x in s['degeneracy'])}")


if __name__ == "__main__":
    main()
