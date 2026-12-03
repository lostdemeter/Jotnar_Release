#!/usr/bin/env python3
"""Layer ablation: factorize one layer at B+ (bf16) and see which layers flip tokens."""
import json
import os

import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer

SNAP = os.path.expanduser(
    "~/.cache/huggingface/hub/models--Qwen--Qwen2-7B-Instruct/snapshots/"
    "f2826a00ceef68f0f2b946d945ecc0477ce4450c"
)
WMAP = json.load(open("/tmp/opencode/qwen_full/weight_map.json"))
FAC = "/tmp/opencode/factors"
PROMPTS = {
    "p1": "The capital of France is",
    "p2": "The capital of Japan is",
    "p3": "The capital of Italy is",
    "p4": "The opposite of hot is",
}
MATS = {
    "q": ("self_attn.q_proj", "self_attn.q_proj.weight"),
    "o": ("self_attn.o_proj", "self_attn.o_proj.weight"),
    "gate": ("mlp.gate_proj", "mlp.gate_proj.weight"),
    "up": ("mlp.up_proj", "mlp.up_proj.weight"),
    "down": ("mlp.down_proj", "mlp.down_proj.weight"),
}
N = 8
dev = "cuda"
tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(
    SNAP, dtype=torch.float16, device_map="cuda", local_files_only=True
)
model.eval()
shards = {}


def orig(name):
    sh = WMAP[name]
    if sh not in shards:
        shards[sh] = safe_open(os.path.join(SNAP, sh), framework="pt")
    return shards[sh].get_tensor(name).float().to(torch.float16).to(dev)


def gen(text):
    ids = tok(text, return_tensors="pt").to(dev)
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=N, do_sample=False)
    return out[0, ids["input_ids"].shape[1]:].tolist()


HF = {p: json.load(open(f"/tmp/opencode/hf_greedy_{p}.json"))["generated"][5:] for p in PROMPTS}
base = {p: gen(t) for p, t in PROMPTS.items()}
print("exact fp16 matches HF:", {p: base[p] == HF[p] for p in PROMPTS}, flush=True)

rows = []
for l in range(28):
    lay = model.model.layers[l]
    # install one layer's B+ factors
    for short, (modpath, wname) in MATS.items():
        A = torch.tensor(np.load(f"{FAC}/l{l}_{short}_A.npy").astype(np.float32), device=dev).to(torch.bfloat16).float()
        B = torch.tensor(np.load(f"{FAC}/l{l}_{short}_B.npy").astype(np.float32), device=dev).to(torch.bfloat16).float()
        W = (A @ B).to(torch.float16)
        obj = lay
        for part in modpath.split("."):
            obj = getattr(obj, part)
        obj.weight.data.copy_(W)
    res = {p: gen(t) for p, t in PROMPTS.items()}
    div = {p: next((i for i, (a, b) in enumerate(zip(res[p], HF[p])) if a != b), None) for p in PROMPTS}
    flipped = [p for p in PROMPTS if res[p] != HF[p]]
    rows.append(dict(layer=l, flipped=flipped, first_div=div))
    print(f"l{l:>2}: flipped={flipped} first_div={div}", flush=True)
    # restore exact
    for short, (modpath, wname) in MATS.items():
        obj = lay
        for part in modpath.split("."):
            obj = getattr(obj, part)
        obj.weight.data.copy_(orig(f"model.layers.{l}." + wname))

json.dump(rows, open("/tmp/opencode/layer_ablation.json", "w"), indent=1)
sens = [r["layer"] for r in rows if r["flipped"]]
print("sensitive layers (single-layer flip):", sens, flush=True)
