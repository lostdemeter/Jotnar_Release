#!/usr/bin/env python3
"""Print sample output from the frozen v2 cache lane, with the f32 gold.

Usage:
  python3 sample_text.py --prompts p1,p7,h05,h12 --n 96
"""
import argparse
import json
import os
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from precision_probe import SNAP, install, pos_ids, restore  # noqa

PROMPTS = {
    "p1": "The capital of France is",
    "p2": "The capital of Japan is",
    "p3": "The capital of Italy is",
    "p4": "The opposite of hot is",
    "p5": "The capital of Norway is",
    "p6": "The capital of Peru is",
    "p7": "The capital of Kenya is",
    "p8": "The capital of Egypt is",
    "h01": "The first president of the United States was",
    "h02": "The chemical symbol for gold is",
    "h03": "The largest planet in our solar system is",
    "h04": "The square root of 144 is",
    "h05": "In Python, a list is defined with",
    "h06": "The author of Romeo and Juliet was",
    "h07": "The speed of light in a vacuum is",
    "h08": "The capital of Australia is",
    "h09": "Water freezes at",
    "h10": "The plural of mouse is",
    "h11": "The 16th US president was",
    "h12": "A group of lions is called a",
    "h13": "def add(a, b):\n    return",
    "h14": "The derivative of sin(x) is",
    "h15": "1, 1, 2, 3, 5, 8, 13,",
    "h16": "The result of 17 multiplied by 3 is",
}

DRIFT = "/tmp/opencode/jobs/drift/drift128.json"
GOLD16 = "/tmp/opencode/jobs/stress/gold_n128_h16.json"


def generate(model, W, bias, text, n):
    enc = tok(text, return_tensors="pt")
    ids = enc["input_ids"].cuda()
    mask = torch.ones_like(ids)
    toks = []
    with torch.inference_mode():
        out = model.model(ids, attention_mask=mask,
                          position_ids=pos_ids(mask), use_cache=True)
        past, h = out.past_key_values, out.last_hidden_state[:, -1]
        for k in range(n):
            lg = h.float() @ W.T
            if bias is not None:
                lg = lg + bias
            nxt = int(lg.argmax(dim=-1)[0])
            toks.append(nxt)
            if k == n - 1:
                break
            t = torch.tensor([[nxt]], device="cuda")
            ids = torch.cat([ids, t], dim=1)
            mask = torch.cat([mask, torch.ones(1, 1, dtype=mask.dtype,
                                              device=mask.device)], dim=1)
            pos = (mask.sum(-1, keepdim=True) - 1)
            out = model.model(t, attention_mask=mask, position_ids=pos,
                              past_key_values=past, use_cache=True)
            past, h = out.past_key_values, out.last_hidden_state[:, -1]
    return toks


def gold_for(key, n):
    if os.path.exists(DRIFT):
        d = json.load(open(DRIFT))
        if key in d.get("results", {}):
            return d["results"][key]["gold"][:n]
    if os.path.exists(GOLD16):
        g = json.load(open(GOLD16))
        if key in g["prompts"]:
            i = g["prompts"].index(key)
            return g["full_ids"][i][-len(g["rows"]):][:n]
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", default="p1,p7,h05,h12")
    ap.add_argument("--n", type=int, default=96)
    ap.add_argument("--mode", default="fp32_resid")
    a = ap.parse_args()
    global tok
    tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        SNAP, dtype=torch.float16, device_map="cuda", local_files_only=True)
    model.eval()
    W = model.lm_head.weight.detach().float()
    bias = (model.lm_head.bias.detach().float()
            if model.lm_head.bias is not None else None)
    saved = install(model, a.mode)
    try:
        for key in [p for p in a.prompts.split(",") if p]:
            text = PROMPTS[key]
            t0 = time.time()
            gen = generate(model, W, bias, text, a.n)
            sec = time.time() - t0
            gold = gold_for(key, a.n)
            print(f"\n=== {key} ({sec:.2f}s, {a.n/sec:.0f} tok/s) ===")
            print("prompt:", text)
            print("--- v2 output ---")
            print(tok.decode(gen))
            if gold is not None:
                print("--- f32 gold ---")
                print(tok.decode(gold))
                print("match:", gen == gold)
    finally:
        restore(saved)
    print("\npeak VRAM", round(torch.cuda.max_memory_allocated() / 1e9, 2), "GB")


if __name__ == "__main__":
    main()
