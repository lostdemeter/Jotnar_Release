#!/usr/bin/env python3
"""Ordered vs average at fixed rank: SVD (variance-ordered) vs pivoted QR (residual-ordered).

One layer, held-out prompts: logits, argmax, 8-token generation.
"""
import argparse
import json
import os

import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer

SNAP = os.path.expanduser(
    "~/.cache/huggingface/hub/models--Qwen--Qwen2-7B-Instruct/snapshots/"
    "f2826a00ceef68f0f2b946d945ecc0477ce4450c"
)
WMAP = json.load(open("/tmp/opencode/qwen_full/weight_map.json"))
PROMPTS = {
    "p1": "The capital of France is",
    "p2": "The capital of Japan is",
    "p3": "The capital of Italy is",
    "p4": "The opposite of hot is",
}
MATS = {
    "q": ("self_attn.q_proj", "self_attn.q_proj.weight"),
    "o": ("self_attn.o_proj", "self_attn.o_proj.weight"),
    "gate": ("mlp.gate_proj", "mlp.gate_proj.weight"),
    "up": ("mlp.up_proj", "mlp.up_proj.weight"),
    "down": ("mlp.down_proj", "mlp.down_proj.weight"),
}
N = 8
dev = "cuda"
shards = {}


def load(name, dtype=torch.float32):
    sh = WMAP[name]
    if sh not in shards:
        shards[sh] = safe_open(os.path.join(SNAP, sh), framework="pt")
    return shards[sh].get_tensor(name).float()


def qr_rank(W, r):
    A = W.numpy().astype(np.float32)     # [out,in]
    m, n = A.shape
    Q = np.empty((m, r), dtype=np.float32)
    R = np.empty((r, n), dtype=np.float32)
    colnorm = np.einsum("ij,ij->j", A, A)
    for k in range(r):
        p = int(np.argmax(colnorm))
        q = A[:, p] / (np.sqrt(colnorm[p]) + 1e-30)
        Q[:, k] = q
        R[k, :] = q @ A
        A -= np.outer(q, R[k, :])
        colnorm = np.maximum(colnorm - R[k, :] ** 2, 0.0)
        colnorm[p] = -1.0
    return Q @ R


def svd_rank(W, r):
    U, S, V = torch.svd_lowrank(W.to(dev), q=min(r + 8, min(W.shape) - 1), niter=4)
    return ((U[:, :r] * S[:r]) @ V[:, :r].T).cpu()


def install(model, l, criterion, r):
    lay = model.model.layers[l]
    errs = {}
    for short, (modpath, wname) in MATS.items():
        W = load(f"model.layers.{l}." + wname)
        if criterion == "svd":
            Wr = svd_rank(W, r)
        else:
            Wr = torch.tensor(qr_rank(W, r))
        errs[short] = float((W - Wr).norm() / W.norm())
        obj = lay
        for part in modpath.split("."):
            obj = getattr(obj, part)
        obj.weight.data.copy_(Wr.to(torch.float16).to(dev))
    return errs


def restore(model, l):
    lay = model.model.layers[l]
    for short, (modpath, wname) in MATS.items():
        W = load(f"model.layers.{l}." + wname).to(torch.float16).to(dev)
        obj = lay
        for part in modpath.split("."):
            obj = getattr(obj, part)
        obj.weight.data.copy_(W)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, default=12)
    ap.add_argument("--rank", type=int, default=1024)
    a = ap.parse_args()
    l, r = a.layer, a.rank
    tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        SNAP, dtype=torch.float16, device_map="cuda", local_files_only=True
    )
    model.eval()

    def run(text):
        ids = tok(text, return_tensors="pt").to(dev)
        with torch.no_grad():
            o = model(**ids, use_cache=False)
            g = model.generate(**ids, max_new_tokens=N, do_sample=False)
        return o.logits[0, -1].float().cpu().numpy(), g[0, ids["input_ids"].shape[1]:].tolist()

    exact = {p: run(t) for p, t in PROMPTS.items()}
    HF = {p: json.load(open(f"/tmp/opencode/hf_greedy_{p}.json"))["generated"][5:] for p in PROMPTS}
    print("exact matches HF:", {p: exact[p][1] == HF[p] for p in PROMPTS}, flush=True)

    out = {}
    for crit in ("svd", "qr"):
        errs = install(model, l, crit, r)
        res = {}
        for p, t in PROMPTS.items():
            lg, gen = run(t)
            d = lg - exact[p][0]
            rel = float(np.linalg.norm(d) / (np.linalg.norm(exact[p][0]) + 1e-30))
            am = int(lg.argmax()) == int(exact[p][0].argmax())
            fd = next((i for i, (x, y) in enumerate(zip(gen, HF[p])) if x != y), None)
            res[p] = dict(logits_rel=rel, argmax_ok=am, gen_ok=gen == HF[p], first_div=fd)
        out[crit] = dict(weight_err=errs, res=res)
        print(f"{crit} l{l} r{r}: werr={ {k: round(v,3) for k,v in errs.items()} }", flush=True)
        for p in PROMPTS:
            print(f"   {p}: logits_rel={res[p]['logits_rel']:.4e} argmax_ok={res[p]['argmax_ok']} "
                  f"gen_ok={res[p]['gen_ok']} first_div={res[p]['first_div']}", flush=True)
        restore(model, l)

    json.dump(dict(layer=l, rank=r, out=out), open(f"/tmp/opencode/ordered_l{l}_r{r}.json", "w"), indent=1)
    print("wrote", f"/tmp/opencode/ordered_l{l}_r{r}.json", flush=True)


if __name__ == "__main__":
    main()
