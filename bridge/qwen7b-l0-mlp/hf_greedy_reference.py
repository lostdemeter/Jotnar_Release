#!/usr/bin/env python3
"""Hugging Face greedy reference for the stability horizon (f32, the gold lane)."""
import json
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

SNAP = os.path.expanduser(
    "~/.cache/huggingface/hub/models--Qwen--Qwen2-7B-Instruct/snapshots/"
    "f2826a00ceef68f0f2b946d945ecc0477ce4450c"
)
N = 8
tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)
ids = tok("The capital of France is", return_tensors="pt")
model = AutoModelForCausalLM.from_pretrained(
    SNAP, dtype=torch.float32, local_files_only=True
)
model.eval()
with torch.no_grad():
    out = model.generate(**ids, max_new_tokens=N, do_sample=False)
res = dict(prompt=ids["input_ids"][0].tolist(),
           generated=out[0].tolist(),
           text=tok.decode(out[0], skip_special_tokens=False),
           n_new=int(out.shape[1] - ids["input_ids"].shape[1]))
json.dump(res, open("/tmp/opencode/hf_greedy_p1.json", "w"), indent=1)
print(json.dumps(res, indent=1))
