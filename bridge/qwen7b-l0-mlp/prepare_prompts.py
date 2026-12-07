#!/usr/bin/env python3
"""Precompute X + float32 reference for a small prompt set (same seq length)."""
import json, os
import numpy as np, torch
from transformers import AutoModelForCausalLM, AutoTokenizer

SNAP = os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen2-7B-Instruct/snapshots/f2826a00ceef68f0f2b946d945ecc0477ce4450c")
BASE = "/tmp/opencode/qwen_full"
OUT = "/tmp/opencode/prompts"; os.makedirs(OUT, exist_ok=True)
PROMPTS = [("p1", "The capital of France is"), ("p2", "The capital of Japan is")]

tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(SNAP, dtype=torch.float32, local_files_only=True); model.eval()
cap = {}
def pre(m, i):
    cap["pre"] = i[0].detach().float().cpu().numpy()
model.model.norm.register_forward_pre_hook(pre)

for pid, text in PROMPTS:
    ids = tok(text, return_tensors="pt")
    n = ids["input_ids"].shape[1]
    if n != 5:
        raise SystemExit(f"prompt {pid!r} tokenizes to {n}, need 5: {tok.tokenize(text)}")
    with torch.no_grad():
        out = model(**ids, output_hidden_states=True)
    d = os.path.join(OUT, pid); os.makedirs(d, exist_ok=True)
    hs = out.hidden_states
    np.save(os.path.join(d, "X.npy"), hs[0][0].float().numpy())
    np.save(os.path.join(d, "ref_hidden_f32.npy"), np.stack([h[0].float().numpy() for h in hs]))
    np.save(os.path.join(d, "ref_logits_f32.npy"), out.logits[0].float().numpy())
    np.save(os.path.join(d, "ref_pre_norm_f32.npy"), cap["pre"][0])
    json.dump({"id": pid, "text": text, "seq": int(n), "tokens": tok.convert_ids_to_tokens(ids["input_ids"][0])},
              open(os.path.join(d, "meta.json"), "w"), indent=1)
    print(f"{pid}: {text!r} -> {n} tokens {tok.convert_ids_to_tokens(ids['input_ids'][0])}", flush=True)
