#!/usr/bin/env python3
"""HF f32 greedy references for the broader stability set."""
import json
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

SNAP = os.path.expanduser(
    "~/.cache/huggingface/hub/models--Qwen--Qwen2-7B-Instruct/snapshots/"
    "f2826a00ceef68f0f2b946d945ecc0477ce4450c"
)
PROMPTS = {
    "p1": "The capital of France is",
    "p2": "The capital of Japan is",
    "p3": "The capital of Italy is",
    "p4": "The opposite of hot is",
}
N = 8
tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(
    SNAP, dtype=torch.float32, local_files_only=True
)
model.eval()
for pid, text in PROMPTS.items():
    ids = tok(text, return_tensors="pt")
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=N, do_sample=False)
    res = dict(prompt=ids["input_ids"][0].tolist(),
               generated=out[0].tolist(),
               text=tok.decode(out[0], skip_special_tokens=False),
               n_new=int(out.shape[1] - ids["input_ids"].shape[1]))
    json.dump(res, open(f"/tmp/opencode/hf_greedy_{pid}.json", "w"), indent=1)
    print(pid, res["generated"], repr(res["text"]), flush=True)
print("done")
