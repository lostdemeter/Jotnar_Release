#!/usr/bin/env python3
"""Capture the 18944-dim MLP intermediate (input to down_proj) for the corpus.

Reuses the exact token sequences from the shape atlas meta, runs the fp16 model,
and writes one fp16 array per layer to /tmp/opencode/mlp_act/l{l}.npy.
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
OUT = "/tmp/opencode/mlp_act"
os.makedirs(OUT, exist_ok=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"

meta = json.load(open(f"{ATLAS}/meta.json"))
# group tokens back into sequences
groups = {}
for m in meta:
    key = (m["source"], m["seq_id"], m["side"])
    groups.setdefault(key, []).append((m["pos"], m["tok"]))
seqs = []
for k in sorted(groups):
    items = sorted(groups[k])
    seqs.append(dict(ids=[t for _, t in items], key=k))
print(f"sequences {len(seqs)}, tokens {sum(len(s['ids']) for s in seqs)}", flush=True)

tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(
    SNAP, dtype=torch.float16, device_map="cuda", local_files_only=True
)
model.eval()

nl = len(model.model.layers)
acts = [None] * nl
hooks = []
for i, lay in enumerate(model.model.layers):
    def mk(i):
        def pre(_m, args):
            acts[i] = args[0].detach()
        return pre
    hooks.append(lay.mlp.down_proj.register_forward_pre_hook(mk(i)))

feats = [[] for _ in range(nl)]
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
            for i in range(nl):
                feats[i].append(acts[i][r, :n].float().cpu().numpy().astype(np.float16))
        if (st // B) % 4 == 0:
            print(f"batch {st//B+1}/{(len(seqs)+B-1)//B}", flush=True)

for h in hooks:
    h.remove()

for i in range(nl):
    arr = np.concatenate(feats[i], 0)
    np.save(f"{OUT}/l{i}.npy", arr)
    print(f"layer {i}: {arr.shape}", flush=True)
print(f"wrote {OUT}", flush=True)
