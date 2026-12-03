#!/usr/bin/env python3
"""Install the 28-layer section factors and compare against the exact model."""
import json
import os

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

SNAP = os.path.expanduser(
    "~/.cache/huggingface/hub/models--Qwen--Qwen2-7B-Instruct/snapshots/"
    "f2826a00ceef68f0f2b946d945ecc0477ce4450c"
)
FAC = "/tmp/opencode/factors"
dev = "cuda" if torch.cuda.is_available() else "cpu"
nl = 28
MATS = {
    "q": ("self_attn.q_proj", "q"),
    "o": ("self_attn.o_proj", "o"),
    "gate": ("mlp.gate_proj", "gate"),
    "up": ("mlp.up_proj", "up"),
    "down": ("mlp.down_proj", "down"),
}

tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(
    SNAP, dtype=torch.float16, device_map="cuda", local_files_only=True
)
model.eval()
pre = {}
model.model.norm.register_forward_pre_hook(
    lambda _m, args: pre.__setitem__("x", args[0].detach())
)


def run(prompt):
    ids = tok(prompt, return_tensors="pt").to(dev)
    with torch.no_grad():
        o = model(**ids, use_cache=False)
    return pre["x"][0, -1].float().cpu().numpy(), o.logits[0, -1].float().cpu().numpy()


def rel(a, b):
    return float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-30))


prompts = {"p1": "The capital of France is", "p2": "The capital of Japan is"}
exact = {k: run(v) for k, v in prompts.items()}
print("exact baseline captured", flush=True)

out = {}
for enc in ("fp32", "bf16"):
    for l in range(nl):
        lay = model.model.layers[l]
        for short, (modpath, tag) in MATS.items():
            A = torch.tensor(np.load(f"{FAC}/l{l}_{tag}_A.npy").astype(np.float32), device=dev)
            B = torch.tensor(np.load(f"{FAC}/l{l}_{tag}_B.npy").astype(np.float32), device=dev)
            if enc == "bf16":
                A = A.to(torch.bfloat16).float()
                B = B.to(torch.bfloat16).float()
            W = (A @ B).to(torch.float16)
            obj = lay
            for part in modpath.split("."):
                obj = getattr(obj, part)
            obj.weight.data.copy_(W)
        if l % 7 == 0:
            print(f"{enc} installed layer {l}", flush=True)
    res = {}
    for k, v in prompts.items():
        h, lg = run(v)
        res[k] = dict(pre_norm_rel=rel(h, exact[k][0]),
                      logits_rel=rel(lg, exact[k][1]),
                      logits_maxabs=float(np.abs(lg - exact[k][1]).max()),
                      argmax_exact=tok.decode([int(exact[k][1].argmax())]),
                      argmax_fact=tok.decode([int(lg.argmax())]),
                      argmax_ok=int(lg.argmax()) == int(exact[k][1].argmax()),
                      top5_fact=[(tok.decode([int(i)]), round(float(x), 3))
                                 for i, x in zip(torch.topk(torch.tensor(lg), 5).indices,
                                                 torch.topk(torch.tensor(lg), 5).values)])
        print(f"{enc} {k}: pre_norm_rel={res[k]['pre_norm_rel']:.4e} "
              f"logits_rel={res[k]['logits_rel']:.4e} maxabs={res[k]['logits_maxabs']:.3f} "
              f"argmax {res[k]['argmax_exact']!r}->{res[k]['argmax_fact']!r} "
              f"ok={res[k]['argmax_ok']}", flush=True)
    out[enc] = res

json.dump(out, open("/tmp/opencode/factorized_model_test.json", "w"), indent=1)
print("wrote /tmp/opencode/factorized_model_test.json", flush=True)
