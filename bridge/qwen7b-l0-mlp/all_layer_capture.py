#!/usr/bin/env python3
"""Capture per-layer internal activations for all 28 layers (section factors)."""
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
OUT = "/tmp/opencode/allsec"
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
nl = len(model.model.layers)
NAMES = ["n1", "q", "attn_in", "o_out", "n2", "gate", "up", "act", "down_out"]
buf = {(l, n): [] for l in range(nl) for n in NAMES}
caps = {}
hooks = []


def pre(l, name):
    def h(_m, args):
        caps[(l, name)] = args[0].detach()
    return h


def post(l, name):
    def h(_m, _args, out):
        caps[(l, name)] = (out if torch.is_tensor(out) else out[0]).detach()
    return h


for l, lay in enumerate(model.model.layers):
    hooks.append(lay.input_layernorm.register_forward_hook(post(l, "n1")))
    hooks.append(lay.self_attn.q_proj.register_forward_hook(post(l, "q")))
    hooks.append(lay.self_attn.o_proj.register_forward_pre_hook(pre(l, "attn_in")))
    hooks.append(lay.self_attn.o_proj.register_forward_hook(post(l, "o_out")))
    hooks.append(lay.post_attention_layernorm.register_forward_hook(post(l, "n2")))
    hooks.append(lay.mlp.gate_proj.register_forward_hook(post(l, "gate")))
    hooks.append(lay.mlp.up_proj.register_forward_hook(post(l, "up")))
    hooks.append(lay.mlp.down_proj.register_forward_pre_hook(pre(l, "act")))
    hooks.append(lay.mlp.down_proj.register_forward_hook(post(l, "down_out")))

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
            for l in range(nl):
                for name in NAMES:
                    buf[(l, name)].append(caps[(l, name)][r, :n].float().cpu().numpy().astype(np.float16))
        if (st // B) % 4 == 0:
            print(f"batch {st//B+1}/{(len(seqs)+B-1)//B}", flush=True)

for h in hooks:
    h.remove()
for l in range(nl):
    for name in NAMES:
        arr = np.concatenate(buf[(l, name)], 0)
        np.save(f"{OUT}/l{l}_{name}.npy", arr)
    print(f"layer {l} saved", flush=True)
print(f"wrote {OUT}", flush=True)
