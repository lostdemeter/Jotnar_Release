#!/usr/bin/env python3
"""Measure the dose -> section leak of each decoder layer.

For each layer l, u_l is the top strand of the layer input (from the shape
atlas).  We perturb the layer input by +/- eps*u_l, capture the layer output,
and report

    leak_l = || P_perp (L(u_l)) || / || L(u_l) ||

i.e. how much the common strand drives the section.  Small leak means the
strand is a decoupled scalar channel; large leak means the layer mixes it in.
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


def top_strand(X, iters=10):
    Xt = torch.tensor(np.asarray(X), device=dev, dtype=torch.float32)
    v = Xt.mean(0)
    v = v / (v.norm() + 1e-30)
    for _ in range(iters):
        v = Xt.T @ (Xt @ v)
        v = v / (v.norm() + 1e-30)
    return v


def strands():
    path = f"{OUT}/strands.npy"
    if os.path.exists(path):
        return np.load(path)
    out = np.empty((nl, d), dtype=np.float32)
    for l in range(nl):
        inp = X0 if l == 0 else np.asarray(H[l - 1])
        out[l] = top_strand(inp).cpu().numpy()
        print(f"strand {l}", flush=True)
    np.save(path, out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", default="all")
    ap.add_argument("--eps", type=float, default=1.0)
    a = ap.parse_args()
    layers = list(range(nl)) if a.layers == "all" else [int(x) for x in a.layers.split(",")]

    U = strands()
    tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)
    ids = tok("The quick brown fox jumps over the lazy dog.", return_tensors="pt").to(dev)
    T = ids["input_ids"].shape[1]
    model = AutoModelForCausalLM.from_pretrained(
        SNAP, dtype=torch.float16, device_map="cuda", local_files_only=True
    )
    model.eval()

    rows = []
    for l in layers:
        u = torch.tensor(U[l], device=dev, dtype=torch.float16)
        cap = {}

        def fwd(module, args, out):
            cap["out"] = (out if torch.is_tensor(out) else out[0]).detach()

        def run(sign):
            def pre_s(module, args):
                cap["in"] = args[0].detach()
                return (args[0] + sign * a.eps * u,) + args[1:]
            h1 = model.model.layers[l].register_forward_pre_hook(pre_s)
            h2 = model.model.layers[l].register_forward_hook(fwd)
            with torch.no_grad():
                model(**ids, use_cache=False)
            h1.remove(); h2.remove()
            return cap["in"].float()[0], cap["out"].float()[0]

        inp_p, out_p = run(+1)
        inp_m, out_m = run(-1)
        d_out = out_p - out_m
        d_in = inp_p - inp_m
        # per-position leak on the layer output and on the edit
        def leak(dv, dv_in):
            num = []
            for t in range(1, T):
                x = dv[t]
                par = (x @ u.float()) * u.float()
                perp = x - par
                num.append((perp.norm() / (x.norm() + 1e-12)).item())
            return float(np.mean(num))
        lout = leak(d_out, d_in)
        ledit = leak(d_out - d_in, d_in)
        # dose gain: along-u response per unit input dose
        gain = [float((d_out[t] @ u.float()) / (2 * a.eps)) for t in range(1, T)]
        rows.append(dict(layer=l, leak=round(lout, 6), leak_edit=round(ledit, 6),
                         gain=round(float(np.mean(gain)), 6)))
        print(f"l{l:>2} leak={lout:.4f} leak_edit={ledit:.4f} gain={np.mean(gain):.3f}", flush=True)

    json.dump(rows, open(f"{OUT}/leak.json", "w"), indent=1)


if __name__ == "__main__":
    main()
