#!/usr/bin/env python3
"""Embedding X + meta for the four diversity prompts (p5-p8)."""
import json
import os

import numpy as np
from safetensors import safe_open
from transformers import AutoTokenizer

SNAP = os.path.expanduser(
    "~/.cache/huggingface/hub/models--Qwen--Qwen2-7B-Instruct/snapshots/"
    "f2826a00ceef68f0f2b946d945ecc0477ce4450c"
)
WMAP = json.load(open("/tmp/opencode/qwen_full/weight_map.json"))
PROMPTS = {
    "p5": "The capital of Norway is",
    "p6": "The capital of Peru is",
    "p7": "The capital of Kenya is",
    "p8": "The capital of Egypt is",
}
tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)
with safe_open(os.path.join(SNAP, WMAP["model.embed_tokens.weight"]), framework="pt") as f:
    EMB = f.get_tensor("model.embed_tokens.weight").float().numpy()
for pid, text in PROMPTS.items():
    ids = tok(text, add_special_tokens=False)["input_ids"]
    if len(ids) != 5:
        raise SystemExit(f"{pid} tokenizes to {len(ids)}: {tok.convert_ids_to_tokens(ids)}")
    d = f"/tmp/opencode/prompts/{pid}"
    os.makedirs(d, exist_ok=True)
    np.save(f"{d}/X.npy", EMB[ids].astype(np.float32))
    json.dump({"id": pid, "text": text, "seq": 5, "ids": ids,
               "tokens": tok.convert_ids_to_tokens(ids)},
              open(f"{d}/meta.json", "w"), indent=1)
    print(pid, text, ids)
print("ready")
