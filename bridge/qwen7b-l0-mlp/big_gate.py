#!/usr/bin/env python3
"""B+ factorized generation gate: 8 greedy tokens x 4 prompts vs HF f32."""
import json
import os

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

SNAP = os.path.expanduser(
    "~/.cache/huggingface/hub/models--Qwen--Qwen2-7B-Instruct/snapshots/"
    "f2826a00ceef68f0f2b946d945ecc0477ce4450c"
)
FAC = "/tmp/opencode/bigfactors"
PROMPTS = ["p1", "p2", "p3", "p4"]
PROMPT_TEXT = {
    "p1": "The capital of France is",
    "p2": "The capital of Japan is",
    "p3": "The capital of Italy is",
    "p4": "The opposite of hot is",
}
MATS = {
    "q": "self_attn.q_proj",
    "o": "self_attn.o_proj",
    "gate": "mlp.gate_proj",
    "up": "mlp.up_proj",
    "down": "mlp.down_proj",
}
N = 8
dev = "cuda"
tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(
    SNAP, dtype=torch.float16, device_map="cuda", local_files_only=True
)
model.eval()


def gen(text):
    ids = tok(text, return_tensors="pt").to(dev)
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=N, do_sample=False)
    return out[0, ids["input_ids"].shape[1]:].tolist()


exact = {pid: gen(PROMPT_TEXT[pid]) for pid in PROMPTS}

for l in range(28):
    lay = model.model.layers[l]
    for short, modpath in MATS.items():
        A = torch.tensor(np.load(f"{FAC}/l{l}_{short}_A.npy").astype(np.float32), device=dev)
        B = torch.tensor(np.load(f"{FAC}/l{l}_{short}_B.npy").astype(np.float32), device=dev)
        A = A.to(torch.bfloat16).float()
        B = B.to(torch.bfloat16).float()
        W = (A @ B).to(torch.float16)
        obj = lay
        for part in modpath.split("."):
            obj = getattr(obj, part)
        obj.weight.data.copy_(W)
    if l % 7 == 0:
        print(f"installed layer {l}", flush=True)

# rebuild tokenizer prompts from meta ids to keep the exact text
res = {}
all_ok = True
for pid in PROMPTS:
    fact = gen(PROMPT_TEXT[pid])
    hf = json.load(open(f"/tmp/opencode/hf_greedy_{pid}.json"))["generated"][5:]
    ok = fact == hf
    all_ok = all_ok and ok
    res[pid] = dict(exact_fp16=exact[pid], factorized=fact, hf_f32=hf, match_hf=ok,
                    match_exact_fp16=fact == exact[pid],
                    first_div=next((i for i, (a, b) in enumerate(zip(fact, hf)) if a != b), None))
    print(f"{pid}: fact={fact} hf={hf} match={ok} first_div={res[pid]['first_div']}", flush=True)
    print(f"   exact_fp16={exact[pid]} match_exact={res[pid]['match_exact_fp16']}", flush=True)

man = {"job": "near-full-generation-gate", "state": "done",
       "verdict": "pass" if all_ok else "fail", "all_match_hf": all_ok,
       "horizon": N, "prompts": res,
       "completion_rule": "complete iff state=done and verdict=pass"}
os.makedirs("/tmp/opencode/jobs/nearfull", exist_ok=True)
json.dump(man, open("/tmp/opencode/jobs/nearfull/manifest.json", "w"), indent=1)
json.dump(man, open("/tmp/opencode/jobs/nearfull/status.json", "w"), indent=1)
print("GATE", man["verdict"], flush=True)
