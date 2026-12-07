#!/usr/bin/env python3
"""Larger held-out corpus + per-layer internal capture for near-full-rank factors.

Excludes the p1-p4 gate prompts from the factorization corpus so the gate is
out-of-sample.
"""
import ast
import json
import os

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

SNAP = os.path.expanduser(
    "~/.cache/huggingface/hub/models--Qwen--Qwen2-7B-Instruct/snapshots/"
    "f2826a00ceef68f0f2b946d945ecc0477ce4450c"
)
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = "/tmp/opencode/bigsec"
os.makedirs(OUT, exist_ok=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"

# reuse the curated lists from the shape capture
src = open(os.path.join(REPO, "bridge/qwen7b-l0-mlp/shape_corpus_capture.py")).read()
tree = ast.parse(src)
SYNTH, PAIRS = [], []
for node in tree.body:
    if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
        if node.targets[0].id in ("SYNTH", "PAIRS"):
            val = ast.literal_eval(node.value)
            if node.targets[0].id == "SYNTH":
                SYNTH = val
            else:
                PAIRS = val

HELD = {"The capital of France is", "The capital of Japan is",
        "The capital of Italy is", "The opposite of hot is"}
SYNTH = [t for t in SYNTH if t not in HELD]
PAIRS = [(a, b) for (a, b) in PAIRS if a not in HELD and b not in HELD]

tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)
seqs = []


def add(ids):
    seqs.append(dict(ids=ids))


def text_files():
    out = []
    for root in ("manual", "showcase", "certificates"):
        for dp, _, fs in os.walk(os.path.join(REPO, root)):
            for f in fs:
                if f.endswith((".md", ".asm", ".txt")):
                    out.append(os.path.join(dp, f))
    for dp, _, fs in os.walk(os.path.join(REPO, "src")):
        for f in fs:
            if f.endswith(".rs"):
                out.append(os.path.join(dp, f))
    return sorted(out)


T = 16
import random
rng = random.Random(20261203)
wins = 0
for path in text_files():
    try:
        text = open(path, encoding="utf-8", errors="ignore").read()
    except Exception:
        continue
    ids = tok(text, add_special_tokens=False)["input_ids"]
    if len(ids) < T + 1:
        continue
    for s in sorted(rng.sample(range(0, len(ids) - T), min(2, len(ids) - T))):
        add(ids[s:s + T]); wins += 1

for text in SYNTH:
    ids = tok(text, add_special_tokens=False)["input_ids"]
    if 2 <= len(ids) <= 32:
        add(ids)
npair = 0
for a, b in PAIRS:
    ia = tok(a, add_special_tokens=False)["input_ids"]
    ib = tok(b, add_special_tokens=False)["input_ids"]
    if len(ia) == len(ib) and len(ia) >= 2:
        add(ia); add(ib); npair += 1

print(f"sequences {len(seqs)}, tokens {sum(len(s['ids']) for s in seqs)} "
      f"(repo {wins}, synth {len(SYNTH)}, pairs {npair})", flush=True)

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
        if (st // B) % 8 == 0:
            print(f"batch {st//B+1}/{(len(seqs)+B-1)//B}", flush=True)

for h in hooks:
    h.remove()
for l in range(nl):
    for name in NAMES:
        np.save(f"{OUT}/l{l}_{name}.npy", np.concatenate(buf[(l, name)], 0))
    print(f"layer {l} saved", flush=True)
json.dump({"sequences": len(seqs), "tokens": sum(len(s['ids']) for s in seqs),
           "held_out": sorted(HELD), "repo_windows": wins,
           "synth": len(SYNTH), "pairs": npair},
          open(f"{OUT}/summary.json", "w"), indent=1)
print("done", flush=True)
