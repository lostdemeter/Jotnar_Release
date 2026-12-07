#!/usr/bin/env python3
"""Benchmark HF Qwen2-7B fp16 (native) on the p1-p8 batch, 8 greedy tokens.

Measures prefill, cached decode, and the cache-free full-forward used by the
fast lane; records the token match against the f32 full-forward references.
"""
import argparse
import json
import os
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from torch.profiler import ProfilerActivity, profile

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


def sync():
    torch.cuda.synchronize()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--out", default="/tmp/opencode/jobs/bench/hf_fp16.json")
    ap.add_argument("--profile", action="store_true")
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        SNAP, dtype=torch.float16, device_map="cuda", local_files_only=True)
    model.eval()
    pids = list(PROMPTS)
    texts = [PROMPTS[p] for p in pids]
    ids = tok(texts, return_tensors="pt", padding=True).to("cuda")
    plen = ids["input_ids"].shape[1]

    # warm up kernels/caches before timing
    with torch.no_grad():
        model(**ids, use_cache=True)
        model.generate(**ids, max_new_tokens=2, min_new_tokens=2, do_sample=False)
    sync()
    torch.cuda.reset_peak_memory_stats()

    sync(); t0 = time.time()
    with torch.no_grad():
        model(**ids, use_cache=True)
    sync(); prefill = time.time() - t0

    sync(); t0 = time.time()
    with torch.no_grad():
        g = model.generate(**ids, max_new_tokens=a.n, min_new_tokens=a.n,
                           do_sample=False)
    sync(); cache_total = time.time() - t0
    gen = g[:, plen:].tolist()

    sync(); t0 = time.time()
    toks = ids["input_ids"].tolist()
    for _ in range(a.n):
        with torch.no_grad():
            lg = model(torch.tensor(toks, device="cuda"), use_cache=False).logits[:, -1]
        nxt = lg.argmax(-1).tolist()
        toks = [row + [x] for row, x in zip(toks, nxt)]
    sync(); full = time.time() - t0
    full_new = [row[plen:] for row in toks]
    peak = torch.cuda.max_memory_allocated() / 1e9

    refs = {p: json.load(open(f"/tmp/opencode/hf_greedy_full_{p}.json"))["generated"][5:5 + a.n]
            for p in pids}
    matches = {p: gen[i] == refs[p] for i, p in enumerate(pids)}
    full_matches = {p: full_new[i] == refs[p] for i, p in enumerate(pids)}

    man = dict(lane="hf-fp16-native", dtype="fp16", device="cuda",
               batch=len(pids), n=a.n, horizon=a.n,
               prefill_s=round(prefill, 3),
               cache_total_s=round(cache_total, 3),
               cache_decode_s=round(cache_total - prefill, 3),
               cache_per_token_s=round((cache_total - prefill) / (len(pids) * a.n), 5),
               full_s=round(full, 3),
               full_per_token_s=round(full / (len(pids) * a.n), 5),
               peak_vram_gb=round(peak, 2),
               cache_matches=matches, full_matches=full_matches,
               cache_all=all(matches.values()), full_all=all(full_matches.values()))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(man, open(a.out, "w"), indent=1)
    print(json.dumps(man, indent=1))

    if a.profile:
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            with torch.no_grad():
                model(**ids, use_cache=True)
                model.generate(**ids, max_new_tokens=2, do_sample=False)
        table = prof.key_averages().table(sort_by="cuda_time_total", row_limit=18)
        open("/tmp/opencode/jobs/bench/hf_profile.txt", "w").write(table)
        print(table)


if __name__ == "__main__":
    main()
