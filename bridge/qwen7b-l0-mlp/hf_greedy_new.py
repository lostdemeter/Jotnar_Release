#!/usr/bin/env python3
"""HF f32 greedy references for the four diversity prompts (p5-p8)."""
import json
import os
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

SNAP = os.path.expanduser(
    "~/.cache/huggingface/hub/models--Qwen--Qwen2-7B-Instruct/snapshots/"
    "f2826a00ceef68f0f2b946d945ecc0477ce4450c"
)
PROMPTS = {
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
    ids = tok(text, return_tensors="pt")
    t0 = time.time()
    with torch.no_grad():
        # force exactly N new tokens, matching the exact lane's fixed horizon
        out = model.generate(**ids, max_new_tokens=N, min_new_tokens=N,
                             do_sample=False)
    res = dict(prompt=ids["input_ids"][0].tolist(),
               generated=out[0].tolist(),
               text=tok.decode(out[0], skip_special_tokens=False),
               n_new=int(out.shape[1] - ids["input_ids"].shape[1]))
    json.dump(res, open(f"/tmp/opencode/hf_greedy_{pid}.json", "w"), indent=1)
    print(pid, res["generated"], repr(res["text"]),
          f"{time.time()-t0:.1f}s", flush=True)
print("done", flush=True)
