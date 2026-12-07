#!/usr/bin/env python3
"""Held-out stress for the cache lane at a chosen precision mode.

Reuses the cached f32 gold from stress_fp32_head.py:
  - full batch, b=1 per prompt, reversed batch order,
  - teacher-forced cache margins at the gold prefixes.

Gates on the f32 gold; no fallback.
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
            top = torch.topk(lg, 2, dim=-1)
            pred = lg.argmax(dim=-1)
            rows.append(dict(step=k, pred=pred.tolist(),
                             margin=(top.values[:, 0] - top.values[:, 1]).tolist()))
            if k == n - 1:
                break
            tok = pred.unsqueeze(1)
            ids = torch.cat([ids, tok], dim=1)
            mask = torch.cat([mask, torch.ones(ids.shape[0], 1,
                                               dtype=mask.dtype,
                                               device=mask.device)], dim=1)
            pos = (mask.sum(-1, keepdim=True) - 1)
            out = model.model(tok, attention_mask=mask, position_ids=pos,
                              past_key_values=past, use_cache=True)
            past, h = out.past_key_values, out.last_hidden_state[:, -1]
    return rows


def teacher(model, W, bias, full_ids, full_mask, s0, n):
    ids, mask = full_ids[:, :s0].cuda(), full_mask[:, :s0].cuda()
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
                             gold=full_ids[:, s0 + k].tolist(),
                             margin=(top.values[:, 0] - top.values[:, 1]).tolist()))
            if k == n - 1:
                break
            tok = full_ids[:, s0 + k:s0 + k + 1].cuda()
            ids = torch.cat([ids, tok], dim=1)
            mask = torch.cat([mask, torch.ones(ids.shape[0], 1,
                                               dtype=mask.dtype,
                                               device=mask.device)], dim=1)
            pos = (mask.sum(-1, keepdim=True) - 1)
            out = model.model(tok, attention_mask=mask, position_ids=pos,
                              past_key_values=past, use_cache=True)
            past, h = out.past_key_values, out.last_hidden_state[:, -1]
    return rows


def compare(rows, gold_cols, pids):
    res = {}
    for i, p in enumerate(pids):
        own = [r["pred"][i] for r in rows]
        res[p] = dict(match=own == gold_cols[i],
                      first_div=first_div(own, gold_cols[i]))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--gold", default="")
    ap.add_argument("--mode", default="fp32_resid",
                    choices=("baseline", "fp32_resid", "fp32_kv", "both"))
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    gold_path = a.gold or f"/tmp/opencode/jobs/stress/gold_n{a.n}.json"
    g = json.load(open(gold_path))
    pids = g["prompts"]
    full_ids = torch.tensor(g["full_ids"])
    full_mask = torch.tensor(g["full_mask"])
    s0 = g["s0"]
    gold_cols = full_ids[:, -a.n:].tolist()

    tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        SNAP, dtype=torch.float16, device_map="cuda", local_files_only=True)
    model.eval()
    W = model.lm_head.weight.detach().float()
    bias = (model.lm_head.bias.detach().float()
            if model.lm_head.bias is not None else None)
    saved = install(model, a.mode)
    man = dict(job="stress-cache-precision", n=a.n, mode=a.mode, prompts=pids)
    try:
        t0 = time.time()
        rows = run_lane(model, W, bias, full_ids[:, :s0], full_mask[:, :s0], a.n)
        man["batch"] = dict(results=compare(rows, gold_cols, pids),
                            sec=round(time.time() - t0, 2))
        print("batch", sum(v["match"] for v in man["batch"]["results"].values()),
              "/", len(pids), flush=True)
        print("  mismatches:", {p: v["first_div"]
                                for p, v in man["batch"]["results"].items()
                                if not v["match"]}, flush=True)

        t0 = time.time()
        res1 = {}
        for i, p in enumerate(pids):
            r = run_lane(model, W, bias, full_ids[i:i + 1, :s0],
                         full_mask[i:i + 1, :s0], a.n)
            own = [x["pred"][0] for x in r]
            res1[p] = dict(match=own == gold_cols[i],
                           first_div=first_div(own, gold_cols[i]))
        man["b1"] = dict(results=res1, sec=round(time.time() - t0, 2))
        print("b1", sum(v["match"] for v in res1.values()), "/", len(pids),
              flush=True)

        t0 = time.time()
        rev = run_lane(model, W, bias, full_ids.flip(0)[:, :s0],
                       full_mask.flip(0)[:, :s0], a.n)
        man["reversed"] = dict(
            results=compare(rev, full_ids.flip(0)[:, -a.n:].tolist(),
                            pids[::-1]),
            sec=round(time.time() - t0, 2))
        print("reversed",
              sum(v["match"] for v in man["reversed"]["results"].values()),
              "/", len(pids), flush=True)

        t0 = time.time()
        trows = teacher(model, W, bias, full_ids, full_mask, s0, a.n)
        flat = [(r, i) for r in trows for i in range(len(pids))]
        wrong = [(pids[i], r["step"], r["margin"][i])
                 for r, i in flat if r["pred"][i] != r["gold"][i]]
        wc = [x for x in wrong if x[2] >= 0.005]
        census = {}
        for eps in (0.005, 0.01, 0.02, 0.05):
            unc = [(r, i) for r, i in flat if r["margin"][i] < eps]
            w = [(pids[i], r["step"]) for r, i in unc
                 if r["pred"][i] != r["gold"][i]]
            census[str(eps)] = dict(uncertified=len(unc), wrong=len(w))
        man["teacher"] = dict(wrong=wrong, wrong_ge_0_005=wc,
                              census=census, sec=round(time.time() - t0, 2))
        print(f"teacher wrong={len(wrong)} wrong>=0.005={len(wc)} "
              f"census={census}", flush=True)
    finally:
        restore(saved)
    man["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    out = a.out or f"/tmp/opencode/jobs/stress/stress_cache_{a.mode}_n{a.n}.json"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    json.dump(man, open(out, "w"), indent=1)
    print("peak", man["peak_vram_gb"], "GB; wrote", out)


if __name__ == "__main__":
    main()
