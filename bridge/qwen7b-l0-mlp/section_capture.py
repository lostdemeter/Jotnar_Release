#!/usr/bin/env python3
"""Capture layer-0 internal activations for the section-restricted factorization.

For each matrix we need its actual input and output on the corpus, so the
factorization can be built on the visited subspaces (the section) rather than
on the matrix's global singular vectors.
"""
import json
import os

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

SNAP = os.path.expanduser(
    "~/.cache/huggingface/hub/models--Qwen--Qwen2-7B-Instruct/snapshots/"
    "f2826a00ceef68f0f2b946d945ecc0477ce4450c"
)
ATLAS = "/tmp/opencode/shape_atlas_fp16"
OUT = "/tmp/opencode/section0"
os.makedirs(OUT, exist_ok=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"

meta = json.load(open(f"{ATLAS}/meta.json"))
groups = {}
for m in meta:
    groups.setdefault((m["source"], m["seq_id"], m["side"]), []).append((m["pos"], m["tok"]))
seqs = [dict(ids=[t for _, t in sorted(v)]) for k, v in sorted(groups.items())]
print(f"sequences {len(seqs)}, tokens {sum(len(s['ids']) for s in seqs)}", flush=True)

tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(
    SNAP, dtype=torch.float16, device_map="cuda", local_files_only=True
)
model.eval()
L0 = model.model.layers[0]
caps = {}
hooks = []


def pre(name):
    def h(_m, args):
        caps[name] = args[0].detach()
    return h


def post(name):
    def h(_m, _args, out):
        caps[name] = (out if torch.is_tensor(out) else out[0]).detach()
    return h


hooks.append(L0.register_forward_pre_hook(pre("h0")))
hooks.append(L0.input_layernorm.register_forward_hook(post("n1")))
hooks.append(L0.self_attn.q_proj.register_forward_hook(post("q")))
hooks.append(L0.self_attn.k_proj.register_forward_hook(post("k")))
hooks.append(L0.self_attn.v_proj.register_forward_hook(post("v")))
hooks.append(L0.self_attn.o_proj.register_forward_pre_hook(pre("attn_in")))
hooks.append(L0.self_attn.o_proj.register_forward_hook(post("o_out")))
hooks.append(L0.post_attention_layernorm.register_forward_pre_hook(pre("res1")))
hooks.append(L0.post_attention_layernorm.register_forward_hook(post("n2")))
hooks.append(L0.mlp.gate_proj.register_forward_hook(post("gate")))
hooks.append(L0.mlp.up_proj.register_forward_hook(post("up")))
hooks.append(L0.mlp.down_proj.register_forward_pre_hook(pre("act")))
hooks.append(L0.mlp.down_proj.register_forward_hook(post("down_out")))
hooks.append(L0.register_forward_hook(post("layer_out")))

names = ["h0", "n1", "q", "k", "v", "attn_in", "o_out", "res1", "n2",
         "gate", "up", "act", "down_out", "layer_out"]
buf = {n: [] for n in names}
B = 8
with torch.no_grad():
    for st in range(0, len(seqs), B):
        batch = seqs[st:st + B]
        L = max(len(s["ids"]) for s in batch)
        ii = torch.zeros((len(batch), L), dtype=torch.long)
        am = torch.zeros((len(batch), L), dtype=torch.long)
        for r, s in enumerate(batch):
            ii[r, :len(s["ids"])] = torch.tensor(s["ids"])
            am[r, :len(s["ids"])] = 1
        model(input_ids=ii.to(dev), attention_mask=am.to(dev), use_cache=False)
        for r, s in enumerate(batch):
            n = len(s["ids"])
            for name in names:
                buf[name].append(caps[name][r, :n].float().cpu().numpy().astype(np.float16))
        if (st // B) % 4 == 0:
            print(f"batch {st//B+1}/{(len(seqs)+B-1)//B}", flush=True)

for h in hooks:
    h.remove()
for name in names:
    arr = np.concatenate(buf[name], 0)
    np.save(f"{OUT}/{name}.npy", arr)
    print(f"{name:>10}: {arr.shape}", flush=True)
print(f"wrote {OUT}", flush=True)
