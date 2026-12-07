"""Lightweight model paths.

Kept free of torch/transformers so the Jotnar client can load a tokenizer
without paying the HF import cost on every task process.
"""
import os

SNAP = os.environ.get(
    "JOTNAR_SNAP",
    os.path.expanduser(
        "~/.cache/huggingface/hub/models--Qwen--Qwen2-7B-Instruct/snapshots/"
        "f2826a00ceef68f0f2b946d945ecc0477ce4450c"
    ),
)
