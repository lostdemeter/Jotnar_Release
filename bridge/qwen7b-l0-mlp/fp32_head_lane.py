#!/usr/bin/env python3
"""No-fallback fast lane: fp16 body + fp32 final logits.

The fp16 body keeps the 15 GB checkpoint and native tensor-core speed. The
only change is that the final projection (lm_head) is accumulated/stored in
fp32 instead of being re-quantized to fp16. That preserves decisions whose
top-2 margin is below one fp16 ulp -- the p7:32 tie.

Free-runs the batch of 8 prompts for N tokens and compares to the f32 gold.
"""
import argparse
import json
import os
import time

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


def first_div(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--out", default="/tmp/opencode/jobs/guard/fp32_head128.json")
    a = ap.parse_args()

    drift = json.load(open("/tmp/opencode/jobs/drift/drift128.json"))
    pids = list(PROMPTS)
    tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        SNAP, dtype=torch.float16, device_map="cuda", local_files_only=True)
    model.eval()
    W = model.lm_head.weight.detach().float()
    bias = (model.lm_head.bias.detach().float()
            if model.lm_head.bias is not None else None)
    head_bytes = W.numel() * 4
    print(f"fp32 head copy: {head_bytes/1e9:.2f} GB", flush=True)

    ids = tok([PROMPTS[p] for p in pids], return_tensors="pt", padding=True)
    plen = ids["input_ids"].shape[1]
    prompt_rows = ids["input_ids"].tolist()
    toks = [list(r) for r in prompt_rows]

    rows = []
    t0 = time.time()
    with torch.inference_mode():
        for k in range(a.n):
            o = model(torch.tensor(toks).cuda(), output_hidden_states=True)
            h = o.hidden_states[-1][:, -1].float()
            lg = h @ W.T
            if bias is not None:
                lg = lg + bias
            top = torch.topk(lg, 2, dim=-1)
            margin = (top.values[:, 0] - top.values[:, 1]).tolist()
            pred = lg.argmax(dim=-1).tolist()
            for i, p in enumerate(pids):
                rows.append(dict(step=k, prompt=p, pred=pred[i],
                                 gold=drift["results"][p]["gold"][k],
                                 margin=round(margin[i], 6)))
            toks = [r + [x] for r, x in zip(toks, pred)]
    elapsed = time.time() - t0

    res = {}
    for i, p in enumerate(pids):
        own = [r["pred"] for r in rows if r["prompt"] == p]
        gold = drift["results"][p]["gold"][:a.n]
        res[p] = dict(match=own == gold, first_div=first_div(own, gold))
        print(f"{p}: match={res[p]['match']} first_div={res[p]['first_div']}",
              flush=True)

    wrong = [r for r in rows if r["pred"] != r["gold"]]
    man = dict(job="fp32-head-lane", n=a.n, lane="fp16 body + fp32 head",
               results=res, all=all(v["match"] for v in res.values()),
               wrong=len(wrong), first_wrong=wrong[0] if wrong else None,
               elapsed_s=round(elapsed, 1),
               ms_per_step=round(elapsed / a.n * 1000, 2),
               fp32_head_gb=round(head_bytes / 1e9, 2),
               peak_vram_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2),
               rows=rows)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(man, open(a.out, "w"), indent=1)
    print(f"\nall={man['all']} wrong={man['wrong']} "
          f"{man['ms_per_step']} ms/step peak={man['peak_vram_gb']} GB")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
