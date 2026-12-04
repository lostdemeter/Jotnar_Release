#!/usr/bin/env python3
"""Free-running b=8 cache lane at a chosen precision mode, no fallback.

Modes come from precision_probe.py:
  baseline, fp32_resid, fp32_kv, both.
Gated on the f32 gold for p1-p8, 128 tokens.
"""
import argparse
import json
import os
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from precision_probe import PROMPTS, SNAP, install, pos_ids, restore  # noqa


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
            top = torch.topk(lg, 2, dim=-1)
            pred = lg.argmax(dim=-1)
            rows.append(dict(step=k, pred=pred.tolist(),
                             margin=(top.values[:, 0] - top.values[:, 1]).tolist()))
            if k == n - 1:
                break
            tok = pred.unsqueeze(1)
            pos = torch.tensor([[ids.shape[1]]], device=ids.device).expand(
                ids.shape[0], 1)
            ids = torch.cat([ids, tok], dim=1)
            mask = torch.cat([mask, torch.ones(ids.shape[0], 1,
                                               dtype=mask.dtype,
                                               device=mask.device)], dim=1)
            out = model.model(tok, attention_mask=mask, position_ids=pos,
                              past_key_values=past, use_cache=True)
            past, h = out.past_key_values, out.last_hidden_state[:, -1]
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="baseline",
                    choices=("baseline", "fp32_resid", "fp32_kv", "both"))
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    drift = json.load(open("/tmp/opencode/jobs/drift/drift128.json"))
    pids = list(PROMPTS)
    gold = [drift["results"][p]["gold"][:a.n] for p in pids]
    tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)
    tok.padding_side = "left"
    enc = tok([PROMPTS[p] for p in pids], return_tensors="pt", padding=True)
    model = AutoModelForCausalLM.from_pretrained(
        SNAP, dtype=torch.float16, device_map="cuda", local_files_only=True)
    model.eval()
    W = model.lm_head.weight.detach().float()
    bias = (model.lm_head.bias.detach().float()
            if model.lm_head.bias is not None else None)
    saved = install(model, a.mode)
    try:
        torch.cuda.synchronize()
        t0 = time.time()
        rows = run_lane(model, W, bias, enc["input_ids"],
                        enc["attention_mask"], a.n)
        torch.cuda.synchronize()
        sec = time.time() - t0
    finally:
        restore(saved)
    res = {}
    for i, p in enumerate(pids):
        own = [r["pred"][i] for r in rows]
        res[p] = dict(match=own == gold[i],
                      first_div=first_div(own, gold[i]))
    print(f"mode={a.mode} n={a.n} batch={len(pids)}")
    print(f"  match {sum(v['match'] for v in res.values())}/{len(pids)} "
          f"sec={sec:.2f} ({len(pids)*a.n/sec:.0f} tok/s) "
          f"peak={torch.cuda.max_memory_allocated()/1e9:.2f} GB")
    print("  mismatches:", {p: v["first_div"] for p, v in res.items()
                            if not v["match"]}, flush=True)
    for p, step in (("p6", 122), ("p6", 98), ("p7", 32), ("p5", 2)):
        i = pids.index(p)
        r = rows[step]
        print(f"  {p}:{step} pred={r['pred'][i]} gold={gold[i][step]} "
              f"margin={r['margin'][i]:.6f} ok={r['pred'][i]==gold[i][step]}")
    out = a.out or f"/tmp/opencode/jobs/precision/lane_{a.mode}.json"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    json.dump(dict(mode=a.mode, n=a.n, results=res, rows=rows,
                   sec=round(sec, 2)), open(out, "w"), indent=1)
    print("wrote", out)


if __name__ == "__main__":
    main()
