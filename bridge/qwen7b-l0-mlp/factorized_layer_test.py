#!/usr/bin/env python3
"""One-layer section-factorization test.

Build W_hat = U_out C U_in^T on the corpus section subspaces for layer 0
(q, o, gate, up, down at rank r; k, v dense), install the reconstruction in the
model, and compare the layer output and logits against the exact model.
Runs fp32 factors and bf16-rounded factors.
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
SEC = "/tmp/opencode/section0"
dev = "cuda" if torch.cuda.is_available() else "cpu"
P = "model.layers.0."
# matrix -> (weight name, input activation, output activation)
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


def subspace(X, r):
    q = min(r + 8, min(X.shape) - 1)
    _u, _s, V = torch.svd_lowrank(X, q=q, niter=4)
    return V[:, :r]


def factors_for(short, r, out_round=None):
    wname, xin, yout = MATS[short]
    W = load(P + wname)
    X = torch.tensor(np.load(f"{SEC}/{xin}.npy").astype(np.float32), device=dev)
    Y = torch.tensor(np.load(f"{SEC}/{yout}.npy").astype(np.float32), device=dev)
    bias_name = P + wname.replace(".weight", ".bias")
    if bias_name in WMAP:
        Y = Y - load(bias_name).to(dev)
    Uin = subspace(X, r)
    Uout = subspace(Y, r)
    C = Uout.T @ W @ Uin
    A = Uout @ C           # d_out x r
    B = Uin.T              # r x d_in
    if out_round == "bf16":
        A = A.to(torch.bfloat16).float()
        B = B.to(torch.bfloat16).float()
    What = A @ B
    return What, float((W - What).norm() / (W.norm() + 1e-30))


def run_model(model, tok, prompt):
    ids = tok(prompt, return_tensors="pt").to(dev)
    with torch.no_grad():
        o = model(**ids, output_hidden_states=True, use_cache=False)
    return (o.hidden_states[1][0].float().cpu().numpy(),
            o.logits[0, -1].float().cpu().numpy())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--r", type=int, default=1024)
    ap.add_argument("--r-high", type=int, default=0,
                    help="if set, use this rank for o/up/down")
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        SNAP, dtype=torch.float16, device_map="cuda", local_files_only=True
    )
    model.eval()

    h0, l0 = run_model(model, tok, "The capital of France is")
    tgt = int(l0.argmax())
    layer = model.model.layers[0]

    results = {}
    for enc in ("fp32", "bf16"):
        errs = {}
        for short in MATS:
            r = a.r
            if a.r_high and short in ("o", "up", "down"):
                r = a.r_high
            What, werr = factors_for(short, r, out_round=enc if enc == "bf16" else None)
            errs[short] = round(werr, 6)
            # install
            if short in ("q", "o"):
                layer.self_attn.q_proj.weight.data.copy_(What.to(torch.float16)) if short == "q" else layer.self_attn.o_proj.weight.data.copy_(What.to(torch.float16))
            elif short == "gate":
                layer.mlp.gate_proj.weight.data.copy_(What.to(torch.float16))
            elif short == "up":
                layer.mlp.up_proj.weight.data.copy_(What.to(torch.float16))
            elif short == "down":
                layer.mlp.down_proj.weight.data.copy_(What.to(torch.float16))
        hf, lf = run_model(model, tok, "The capital of France is")
        rel_h = float(np.linalg.norm(hf - h0) / (np.linalg.norm(h0) + 1e-30))
        rel_l = float(np.linalg.norm(lf - l0) / (np.linalg.norm(l0) + 1e-30))
        am = int(lf.argmax())
        top = torch.topk(torch.tensor(lf), 5)
        results[enc] = dict(r=a.r, r_high=a.r_high, weight_err=errs,
                            layer_rel=rel_h, logits_rel=rel_l,
                            argmax=am, argmax_ok=am == tgt,
                            top5=[(tok.decode([int(i)]), round(float(v), 3))
                                  for i, v in zip(top.indices, top.values)])
        print(f"{enc}: weight_err={errs} layer_rel={rel_h:.4e} "
              f"logits_rel={rel_l:.4e} argmax={tok.decode([am])!r} "
              f"ok={am==tgt}", flush=True)
        # reload exact weights for the next encoding
        for short, (wname, _, _) in MATS.items():
            W = load(P + wname).to(torch.float16)
            if short == "q":
                layer.self_attn.q_proj.weight.data.copy_(W)
            elif short == "o":
                layer.self_attn.o_proj.weight.data.copy_(W)
            elif short == "gate":
                layer.mlp.gate_proj.weight.data.copy_(W)
            elif short == "up":
                layer.mlp.up_proj.weight.data.copy_(W)
            elif short == "down":
                layer.mlp.down_proj.weight.data.copy_(W)
    json.dump(results, open("/tmp/opencode/factorized_layer_test.json", "w"), indent=1)
    print("wrote /tmp/opencode/factorized_layer_test.json", flush=True)


if __name__ == "__main__":
    main()
