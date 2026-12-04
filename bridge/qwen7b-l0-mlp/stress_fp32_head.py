#!/usr/bin/env python3
"""Stress test: held-out prompts and batch/order invariance for the fp16 body
+ fp32 head lane.

Gold is the f32 full-forward (CPU). The lane is fp16 body + fp32 final logits
(GPU). Tests:
  - free-running at b=12 (the production-like batch),
  - free-running at b=1 per prompt (batch invariance),
  - free-running at b=12 with the prompt order reversed (order invariance),
  - teacher-forced margins at the f32 gold prefixes (the sound certificate).

Heterogeneous prompt lengths are left-padded with an attention mask and
position ids, so batching does not leak pads into the decision.
"""
import argparse
import gc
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


def position_ids(mask):
    pos = mask.long().cumsum(-1) - 1
    pos.masked_fill_(mask == 0, 1)
    return pos


def first_div(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)


def tokenize(tok, texts):
    enc = tok(texts, return_tensors="pt", padding=True)
    return enc["input_ids"], enc["attention_mask"]


def gold_f32(tok, texts, n):
    print("loading f32 (CPU) for the gold ...", flush=True)
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        SNAP, dtype=torch.float32, local_files_only=True)
    model.eval()
    ids, mask = tokenize(tok, texts)
    s0 = ids.shape[1]
    rows = []
    for k in range(n):
        pos = position_ids(mask)
        with torch.no_grad():
            lg = model(ids, attention_mask=mask,
                       position_ids=pos).logits[:, -1].float()
        top = torch.topk(lg, 2, dim=-1)
        nxt = lg.argmax(dim=-1, keepdim=True)
        rows.append(dict(step=k,
                         top1=top.indices[:, 0].tolist(),
                         top2=top.indices[:, 1].tolist(),
                         margin=(top.values[:, 0] - top.values[:, 1]).tolist(),
                         pred=nxt[:, 0].tolist()))
        ids = torch.cat([ids, nxt], dim=1)
        mask = torch.cat([mask, torch.ones_like(nxt)], dim=1)
        if (k + 1) % 16 == 0:
            print(f"  gold {k+1}/{n} ({time.time()-t0:.0f}s)", flush=True)
    del model
    gc.collect()
    print(f"gold done in {time.time()-t0:.0f}s", flush=True)
    return ids, mask, s0, rows


def run_lane(model, W, bias, ids0, mask0, n):
    ids, mask = ids0.clone(), mask0.clone()
    rows = []
    t0 = time.time()
    with torch.inference_mode():
        for k in range(n):
            pos = position_ids(mask).cuda()
            out = model.model(ids.cuda(), attention_mask=mask.cuda(),
                              position_ids=pos)
            h = out.last_hidden_state[:, -1].float()
            lg = h @ W.T
            if bias is not None:
                lg = lg + bias
            top = torch.topk(lg, 2, dim=-1)
            pred = lg.argmax(dim=-1)
            rows.append(dict(step=k,
                             top1=top.indices[:, 0].tolist(),
                             top2=top.indices[:, 1].tolist(),
                             margin=(top.values[:, 0] - top.values[:, 1]).tolist(),
                             pred=pred.tolist()))
            ids = torch.cat([ids, pred[:, None].cpu()], dim=1)
            mask = torch.cat([mask, torch.ones(ids.shape[0], 1, dtype=mask.dtype)],
                             dim=1)
    return ids, rows, time.time() - t0


def teacher_forced(model, W, bias, full_ids, full_mask, s0, n, gold_rows):
    rows = []
    t0 = time.time()
    with torch.inference_mode():
        for k in range(n):
            ids = full_ids[:, :s0 + k].cuda()
            mask = full_mask[:, :s0 + k].cuda()
            pos = position_ids(mask.cpu()).cuda()
            out = model.model(ids, attention_mask=mask, position_ids=pos)
            h = out.last_hidden_state[:, -1].float()
            lg = h @ W.T
            if bias is not None:
                lg = lg + bias
            top = torch.topk(lg, 2, dim=-1)
            pred = lg.argmax(dim=-1).tolist()
            rows.append(dict(step=k,
                             pred=pred,
                             gold=gold_rows[k]["pred"],
                             margin=(top.values[:, 0] - top.values[:, 1]).tolist()))
    return rows, time.time() - t0


def compare(lane_ids, full_ids, pids, n):
    res = {}
    for i, p in enumerate(pids):
        own = lane_ids[i, -n:].tolist()
        gold = full_ids[i, -n:].tolist()
        res[p] = dict(match=own == gold, first_div=first_div(own, gold),
                      own=own, gold=gold)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--prompts", default="h01,h02,h03,h04,h05,h06,h07,h08,"
                                        "h09,h10,h11,h12")
    ap.add_argument("--out", default="")
    ap.add_argument("--gold", default="", help="cache path; recompute if missing")
    ap.add_argument("--reuse-gold", action="store_true")
    a = ap.parse_args()
    pids = [p for p in a.prompts.split(",") if p]
    texts = [PROMPTS[p] for p in pids]
    out = a.out or f"/tmp/opencode/jobs/stress/stress_fp32_head_n{a.n}.json"
    gold_path = a.gold or f"/tmp/opencode/jobs/stress/gold_n{a.n}.json"
    os.makedirs(os.path.dirname(gold_path), exist_ok=True)

    tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)
    tok.padding_side = "left"

    if a.reuse_gold and os.path.exists(gold_path):
        print("reusing", gold_path, flush=True)
        g = json.load(open(gold_path))
        full_ids = torch.tensor(g["full_ids"])
        full_mask = torch.tensor(g["full_mask"])
        s0, gold_rows = g["s0"], g["rows"]
    else:
        full_ids, full_mask, s0, gold_rows = gold_f32(tok, texts, a.n)
        json.dump(dict(n=a.n, prompts=pids, s0=s0,
                       full_ids=full_ids.tolist(),
                       full_mask=full_mask.tolist(),
                       rows=gold_rows), open(gold_path, "w"))
        print("wrote", gold_path, flush=True)

    print("loading fp16 (GPU) + fp32 head ...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        SNAP, dtype=torch.float16, device_map="cuda", local_files_only=True)
    model.eval()
    W = model.lm_head.weight.detach().float()
    bias = (model.lm_head.bias.detach().float()
            if model.lm_head.bias is not None else None)
    print(f"fp32 head {W.numel()*4/1e9:.2f} GB", flush=True)

    man = dict(job="stress-fp32-head", n=a.n, prompts=pids, s0=s0,
               gold_rows=gold_rows)

    bkey = f"b{len(pids)}"

    ids12, rows12, t12 = run_lane(model, W, bias,
                                  full_ids[:, :s0], full_mask[:, :s0], a.n)
    res12 = compare(ids12, full_ids, pids, a.n)
    man[bkey] = dict(results=res12, sec=round(t12, 1), rows=rows12)
    print(f"{bkey}: {sum(v['match'] for v in res12.values())}/{len(pids)} "
          f"({t12:.0f}s)", flush=True)

    # b=1 per prompt
    res1 = {}
    t1 = time.time()
    for i, p in enumerate(pids):
        one_ids, one_mask = tokenize(tok, [texts[i]])
        li, _, _ = run_lane(model, W, bias, one_ids, one_mask, a.n)
        own = li[0, -a.n:].tolist()
        gold = full_ids[i, -a.n:].tolist()
        res1[p] = dict(match=own == gold, first_div=first_div(own, gold))
    man["b1"] = dict(results=res1, sec=round(time.time() - t1, 1))
    print(f"b1: {sum(v['match'] for v in res1.values())}/{len(pids)} "
          f"({time.time()-t1:.0f}s)", flush=True)

    # b=12 reversed order
    rev_ids, rev_mask = tokenize(tok, texts[::-1])
    li, rows_rev, trev = run_lane(model, W, bias, rev_ids, rev_mask, a.n)
    res_rev = compare(li, full_ids.flip(0), pids[::-1], a.n)
    man[f"{bkey}_reversed"] = dict(results=res_rev, sec=round(trev, 1), rows=rows_rev)
    print(f"{bkey} reversed: {sum(v['match'] for v in res_rev.values())}/{len(pids)} "
          f"({trev:.0f}s)", flush=True)

    # teacher-forced at gold prefixes
    trows, tt = teacher_forced(model, W, bias, full_ids, full_mask, s0, a.n,
                               gold_rows)
    flat = [(r, i) for r in trows for i in range(len(pids))]
    wrong = [(pids[i], r["step"]) for r, i in flat if r["pred"][i] != r["gold"][i]]
    wrong_cert = [(pids[i], r["step"], r["margin"][i])
                  for r, i in flat
                  if r["pred"][i] != r["gold"][i] and r["margin"][i] >= 0.05]
    man["teacher"] = dict(rows=trows, sec=round(tt, 1),
                          wrong=wrong, wrong_certified=wrong_cert)
    print(f"teacher: wrong={len(wrong)} wrong_certified={len(wrong_cert)} "
          f"({tt:.0f}s)", flush=True)

    # margin census
    census = {}
    for eps in (0.005, 0.01, 0.02, 0.05, 0.1):
        unc = [(r, i) for r, i in flat if r["margin"][i] < eps]
        wc = [(pids[i], r["step"]) for r, i in unc if r["pred"][i] != r["gold"][i]]
        census[str(eps)] = dict(uncertified=len(unc), wrong=len(wc))
    man["census"] = census
    print("census:", census, flush=True)

    man["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    man[f"all_{bkey}"] = all(v["match"] for v in res12.values())
    man["all_b1"] = all(v["match"] for v in res1.values())
    man["all_rev"] = all(v["match"] for v in res_rev.values())
    json.dump(man, open(out, "w"), indent=1)
    print(f"\nall_{bkey}={man['all_'+bkey]} all_b1={man['all_b1']} "
          f"all_rev={man['all_rev']} peak={man['peak_vram_gb']} GB")
    print("wrote", out)


if __name__ == "__main__":
    main()
