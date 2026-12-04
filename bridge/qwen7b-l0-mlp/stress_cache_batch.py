#!/usr/bin/env python3
"""Batch-size and prompt-order stress for the frozen cache lane.

Uses the cached f32 gold. Sweeps batch sizes and random permutations, and
compares every prompt token-for-token to the gold. No fallback.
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


def first_div(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)


def run_lane(model, W, bias, ids0, mask0, n):
    ids, mask = ids0.cuda().clone(), mask0.cuda().clone()
    rows = []
    with torch.inference_mode():
        out = model.model(ids, attention_mask=mask,
                          position_ids=pos_ids(mask), use_cache=True)
        past, h = out.past_key_values, out.last_hidden_state[:, -1]
        for k in range(n):
            lg = h.float() @ W.T
            if bias is not None:
                lg = lg + bias
            rows.append(lg.argmax(dim=-1).tolist())
            if k == n - 1:
                break
            tok = torch.tensor([[x] for x in rows[-1]], device=ids.device)
            ids = torch.cat([ids, tok], dim=1)
            mask = torch.cat([mask, torch.ones(ids.shape[0], 1,
                                               dtype=mask.dtype,
                                               device=mask.device)], dim=1)
            pos = (mask.sum(-1, keepdim=True) - 1)
            out = model.model(tok, attention_mask=mask, position_ids=pos,
                              past_key_values=past, use_cache=True)
            past, h = out.past_key_values, out.last_hidden_state[:, -1]
    return rows


def check(rows, idx, full_ids, n, pids):
    ok, bad = 0, []
    for j, i in enumerate(idx):
        own = [r[j] for r in rows]
        gold = full_ids[i, -n:].tolist()
        if own == gold:
            ok += 1
        else:
            bad.append((pids[i], first_div(own, gold)))
    return ok, bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--gold", default="")
    ap.add_argument("--batch-sizes", default="1,2,3,4,6,8,12")
    ap.add_argument("--perm-seeds", default="0,1,2")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    gold_path = a.gold or f"/tmp/opencode/jobs/stress/gold_n{a.n}.json"
    g = json.load(open(gold_path))
    pids = g["prompts"]
    full_ids = torch.tensor(g["full_ids"])
    full_mask = torch.tensor(g["full_mask"])
    s0 = g["s0"]

    tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        SNAP, dtype=torch.float16, device_map="cuda", local_files_only=True)
    model.eval()
    W = model.lm_head.weight.detach().float()
    bias = (model.lm_head.bias.detach().float()
            if model.lm_head.bias is not None else None)
    saved = install(model, "fp32_resid")
    man = dict(job="stress-cache-batch", n=a.n, prompts=pids,
               batch_sizes=a.batch_sizes, perm_seeds=a.perm_seeds)
    try:
        print(f"n={a.n} prompts={len(pids)}", flush=True)
        for b in [int(x) for x in a.batch_sizes.split(",") if x]:
            t0 = time.time()
            ok, total, bad = 0, 0, []
            for start in range(0, len(pids), b):
                idx = list(range(start, min(start + b, len(pids))))
                rows = run_lane(model, W, bias, full_ids[idx][:, :s0],
                                full_mask[idx][:, :s0], a.n)
                o, bd = check(rows, idx, full_ids, a.n, pids)
                ok += o
                total += len(idx)
                bad += bd
            sec = time.time() - t0
            man[f"b{b}"] = dict(ok=ok, total=total, bad=bad,
                                sec=round(sec, 2))
            print(f"  b={b:2d}: {ok}/{total} ({sec:.1f}s, "
                  f"{total*a.n/sec:.0f} tok/s) bad={bad}", flush=True)
        for seed in [int(x) for x in a.perm_seeds.split(",") if x]:
            gen = torch.Generator().manual_seed(seed)
            order = torch.randperm(len(pids), generator=gen).tolist()
            t0 = time.time()
            rows = run_lane(model, W, bias, full_ids[order][:, :s0],
                            full_mask[order][:, :s0], a.n)
            ok, bad = check(rows, order, full_ids, a.n, pids)
            sec = time.time() - t0
            man[f"perm{seed}"] = dict(ok=ok, total=len(pids), bad=bad,
                                      order=order, sec=round(sec, 2))
            print(f"  perm{seed}: {ok}/{len(pids)} ({sec:.1f}s) bad={bad}",
                  flush=True)
    finally:
        restore(saved)
    man["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    out = a.out or f"/tmp/opencode/jobs/stress/stress_cache_batch_n{a.n}.json"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    json.dump(man, open(out, "w"), indent=1)
    print("peak", man["peak_vram_gb"], "GB; wrote", out)


if __name__ == "__main__":
    main()
