#!/usr/bin/env python3
"""Throughput, no fallback: full-forward (frozen) vs cache, at 32/64/128 tokens.

Measures batched greedy generation from the prompt, including prefill, for
batch 8. Accuracy is reported from the prior gated runs; this script measures
speed only.
"""
import os
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from precision_probe import install, restore  # noqa

SNAP = (
    "/home/balrog/.cache/huggingface/hub/models--Qwen--Qwen2-7B-Instruct/"
    "snapshots/f2826a00ceef68f0f2b946d945ecc0477ce4450c"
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


def pos_ids(mask):
    pos = mask.long().cumsum(-1) - 1
    pos.masked_fill_(mask == 0, 1)
    return pos


def head(h, W32, W16, which, b32, b16):
    if which == "fp32":
        lg = h.float() @ W32.T
        if b32 is not None:
            lg = lg + b32
    else:
        lg = (h.half() @ W16.T).float()
        if b16 is not None:
            lg = lg + b16.float()
    return lg


def run(model, W32, W16, b32, b16, ids0, mask0, n, lane):
    ids, mask = ids0.cuda().clone(), mask0.cuda().clone()
    with torch.inference_mode():
        if lane == "full":
            for k in range(n):
                out = model.model(ids, attention_mask=mask,
                                  position_ids=pos_ids(mask))
                lg = head(out.last_hidden_state[:, -1], W32, W16,
                          "fp32", b32, b16)
                pred = lg.argmax(dim=-1, keepdim=True)
                ids = torch.cat([ids, pred], dim=1)
                mask = torch.cat([mask, torch.ones_like(pred)], dim=1)
            return ids
        which = "fp32" if lane == "cache_fp32" else "fp16"
        out = model.model(ids, attention_mask=mask, position_ids=pos_ids(mask),
                          use_cache=True)
        past, h = out.past_key_values, out.last_hidden_state[:, -1]
        for k in range(n):
            lg = head(h, W32, W16, which, b32, b16)
            pred = lg.argmax(dim=-1, keepdim=True)
            if k == n - 1:
                break
            tok = pred
            pos = torch.tensor([[ids.shape[1]]], device=ids.device).expand(
                ids.shape[0], 1)
            ids = torch.cat([ids, tok], dim=1)
            mask = torch.cat([mask, torch.ones_like(tok)], dim=1)
            out = model.model(tok, attention_mask=mask, position_ids=pos,
                              past_key_values=past, use_cache=True)
            past, h = out.past_key_values, out.last_hidden_state[:, -1]
        return ids


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="baseline",
                    choices=("baseline", "fp32_resid"))
    args = ap.parse_args()
    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)
    tok.padding_side = "left"
    enc = tok(list(PROMPTS.values()), return_tensors="pt", padding=True)
    model = AutoModelForCausalLM.from_pretrained(
        SNAP, dtype=torch.float16, device_map="cuda", local_files_only=True)
    model.eval()
    W32 = model.lm_head.weight.detach().float()
    W16 = model.lm_head.weight.detach()
    b32 = (model.lm_head.bias.detach().float()
           if model.lm_head.bias is not None else None)
    b16 = model.lm_head.bias.detach() if model.lm_head.bias is not None else None
    B = enc["input_ids"].shape[0]
    saved = install(model, args.mode)
    print("mode", args.mode, flush=True)

    # warmup
    for lane in ("full", "cache_fp32", "cache_fp16"):
        run(model, W32, W16, b32, b16, enc["input_ids"], enc["attention_mask"],
            8, lane)
    torch.cuda.synchronize()

    print(f"batch={B}; accuracy from prior gated runs")
    print(f"{'lane':12s} {'n':>4s} {'sec':>7s} {'ms/step':>8s} {'tok/s':>8s}")
    for lane in ("full", "cache_fp32", "cache_fp16"):
        for n in (32, 64, 128):
            torch.cuda.synchronize()
            t0 = time.time()
            run(model, W32, W16, b32, b16, enc["input_ids"],
                enc["attention_mask"], n, lane)
            torch.cuda.synchronize()
            sec = time.time() - t0
            print(f"{lane:12s} {n:4d} {sec:7.3f} {sec/n*1000:8.2f} "
                  f"{B*n/sec:8.0f}")
    restore(saved)
    print("peak VRAM", round(torch.cuda.max_memory_allocated() / 1e9, 2), "GB")


if __name__ == "__main__":
    main()
