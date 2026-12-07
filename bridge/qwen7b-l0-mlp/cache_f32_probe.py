#!/usr/bin/env python3
"""Is the remaining cache flip protocol or fp16 precision?

At p6:122 the fp16 cache + fp32 head flips (margin 0.0021) while full-forward
picks the gold token (margin 0.0057). This probe runs the same prefix through
an f32 CPU cache and an f32 CPU full-forward:

  - if f32 cache also flips -> the flip is the cache protocol, not precision;
  - if f32 cache agrees with full-forward -> it is fp16 cache precision.
"""
import json
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

SNAP = os.path.expanduser(
    "~/.cache/huggingface/hub/models--Qwen--Qwen2-7B-Instruct/snapshots/"
    "f2826a00ceef68f0f2b946d945ecc0477ce4450c"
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


def top2(lg, tok):
    t = torch.topk(lg, 2)
    return dict(top1=int(t.indices[0]),
                top1_text=tok.decode([int(t.indices[0])]),
                top2=int(t.indices[1]),
                top2_text=tok.decode([int(t.indices[1])]),
                margin=round(float(t.values[0] - t.values[1]), 6))


def main():
    drift = json.load(open("/tmp/opencode/jobs/drift/drift128.json"))
    tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)
    tests = [("p5", 2), ("p6", 122), ("p6", 98), ("p7", 32)]
    print("loading f32 (CPU) ...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        SNAP, dtype=torch.float32, local_files_only=True)
    model.eval()
    out = []
    for pid, plen in tests:
        prompt = tok(PROMPTS[pid], return_tensors="pt")
        pids0 = prompt["input_ids"]
        gold = drift["results"][pid]["gold"][:plen]
        pref = torch.cat([pids0, torch.tensor([gold])], dim=1)
        gold_tok = drift["results"][pid]["gold"][plen]
        print(f"\n{pid}: prefix {pref.shape[1]} tokens, gold_next={gold_tok} "
              f"({tok.decode([gold_tok])!r})", flush=True)
        with torch.inference_mode():
            lg = model(pref).logits[0, -1].float()
        full = top2(lg, tok)
        print("  f32 full:", full, flush=True)

        # cache: prefill prompt, then feed gold[0..plen-1] one at a time
        with torch.inference_mode():
            o = model.model(pids0, attention_mask=torch.ones_like(pids0),
                            position_ids=torch.arange(pids0.shape[1]).unsqueeze(0),
                            use_cache=True)
            past, h = o.past_key_values, o.last_hidden_state[:, -1]
            mask = torch.ones(1, pids0.shape[1], dtype=torch.long)
            for k in range(plen):
                tok_k = torch.tensor([[gold[k]]])
                pos = torch.tensor([[pids0.shape[1] + k]])
                ids = torch.cat([pids0, torch.tensor([gold[:k + 1]])], dim=1)
                mask = torch.ones(1, ids.shape[1], dtype=torch.long)
                o = model.model(tok_k, attention_mask=mask, position_ids=pos,
                                past_key_values=past, use_cache=True)
                past, h = o.past_key_values, o.last_hidden_state[:, -1]
            lg = model.lm_head(h).float()[0]
        cache = top2(lg, tok)
        print("  f32 cache:", cache, flush=True)
        out.append(dict(prompt=pid, prefix_len=pref.shape[1] - 1,
                        gold_next=gold_tok, full=full, cache=cache,
                        cache_agrees=full["top1"] == cache["top1"]))
    print("\nVERDICT")
    for r in out:
        print(f"  {r['prompt']}:{r['prefix_len']} "
              f"full={r['full']['top1_text']!r} cache={r['cache']['top1_text']!r} "
              f"agrees={r['cache_agrees']}")
    os.makedirs("/tmp/opencode/jobs/cache", exist_ok=True)
    json.dump(out, open("/tmp/opencode/jobs/cache/f32_probe.json", "w"), indent=1)


if __name__ == "__main__":
    main()
