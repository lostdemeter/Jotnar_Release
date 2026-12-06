#!/usr/bin/env python3
"""Generate a long greedy HF fp16 reference for the KV decode comparison.

Host tooling only. Writes the reference tokens and HF per-step timing to
`$KV_REF_OUT` (default: /tmp/opencode/t2z_direct/hf_long_ref.json).
"""
import json
import os
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

SNAP = ("/home/balrog/.cache/huggingface/hub/models--Qwen--Qwen2-7B-Instruct/"
        "snapshots/f2826a00ceef68f0f2b946d945ecc0477ce4450c")
PROMPT = "The capital of France is"
N = int(os.environ.get('KV_GEN', '128'))
OUT = os.environ.get('KV_REF_OUT', '/tmp/opencode/t2z_direct/hf_long_ref.json')

torch.manual_seed(0)
t0 = time.time()
model = AutoModelForCausalLM.from_pretrained(
    SNAP, dtype=torch.float16, device_map="cuda", local_files_only=True)
model.eval()
tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)
print(f"load {time.time()-t0:.2f}s", flush=True)

ids = tok([PROMPT], return_tensors="pt")["input_ids"].cuda()
n = ids.shape[1]
mask0 = torch.ones_like(ids)
pos0 = torch.arange(n, device="cuda")[None]

with torch.inference_mode():
    out = model.model(ids, attention_mask=mask0, position_ids=pos0, use_cache=True)
    past = out.past_key_values
    pred = ids[:, -1:]
    for k in range(2):
        pos = torch.tensor([[n + k]], device="cuda")
        mask = torch.ones(1, n + k + 1, dtype=torch.long, device="cuda")
        out = model.model(pred, attention_mask=mask, position_ids=pos,
                          past_key_values=past, use_cache=True)
        h = out.last_hidden_state[:, -1]
        lg = h @ model.lm_head.weight.T
        if model.lm_head.bias is not None:
            lg = lg + model.lm_head.bias
        past, pred = out.past_key_values, lg.argmax(dim=-1, keepdim=True)
    torch.cuda.synchronize()

    out = model.model(ids, attention_mask=mask0, position_ids=pos0, use_cache=True)
    past = out.past_key_values
    h = out.last_hidden_state[:, -1]
    lg = h @ model.lm_head.weight.T
    if model.lm_head.bias is not None:
        lg = lg + model.lm_head.bias
    pred = lg.argmax(dim=-1, keepdim=True)
    tokens = [int(pred[0, 0])]
    steps = []
    for k in range(N):
        pos = torch.tensor([[n + k]], device="cuda")
        mask = torch.ones(1, n + k + 1, dtype=torch.long, device="cuda")
        torch.cuda.synchronize()
        ts = time.time()
        out = model.model(pred, attention_mask=mask, position_ids=pos,
                          past_key_values=past, use_cache=True)
        h = out.last_hidden_state[:, -1]
        lg = h @ model.lm_head.weight.T
        if model.lm_head.bias is not None:
            lg = lg + model.lm_head.bias
        pred = lg.argmax(dim=-1, keepdim=True)
        torch.cuda.synchronize()
        steps.append(time.time() - ts)
        tokens.append(int(pred[0, 0]))

rec = {
    "gen": N,
    "tokens": tokens,
    "steady_ms_per_token": round(sum(steps[1:]) / len(steps[1:]) * 1000, 3),
    "first_ms": round(steps[0] * 1000, 3),
}
json.dump(rec, open(OUT, 'w'), indent=1)
print(json.dumps(rec), flush=True)
