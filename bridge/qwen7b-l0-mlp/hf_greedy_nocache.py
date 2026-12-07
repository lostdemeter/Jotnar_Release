#!/usr/bin/env python3
"""HF f32 full-forward greedy references (no KV cache).

The exact lane's step-by-step argmax is compared against the full-sequence
forward. HF `generate` uses the KV-cache path, which can differ on near-ties;
p5 is such a case. This script saves the cache-free protocol separately.
"""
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
    "p5": "The capital of Norway is",
    "p6": "The capital of Peru is",
    "p7": "The capital of Kenya is",
    "p8": "The capital of Egypt is",
}
N = 8
tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(
    SNAP, dtype=torch.float32, local_files_only=True
)
model.eval()
for pid, text in PROMPTS.items():
    prompt = tok(text, add_special_tokens=False)["input_ids"]
    ids = list(prompt)
    new = []
    with torch.no_grad():
        for _ in range(N):
            lg = model(torch.tensor([ids]), use_cache=False).logits[0, -1]
            nxt = int(lg.argmax())
            new.append(nxt)
            ids.append(nxt)
    res = dict(prompt=prompt, generated=prompt + new,
               text=tok.decode(prompt + new, skip_special_tokens=False),
               n_new=N, protocol="hf_f32_full_forward_no_cache")
    json.dump(res, open(f"/tmp/opencode/hf_greedy_full_{pid}.json", "w"), indent=1)
    print(pid, new, repr(res["text"]), flush=True)
print("done", flush=True)
