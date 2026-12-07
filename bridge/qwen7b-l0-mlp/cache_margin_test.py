#!/usr/bin/env python3
"""Are KV-cache path flips margin-detectable?

Runs a manual incremental KV-cache loop (fp16 body) with two heads:
  - fp32 final logits (the frozen lane's head),
  - fp16 final logits (the original fast lane).
And a teacher-forced cache loop that builds the cache from the f32 gold prefix,
so the next-token decision is isolated from earlier divergence.

For comparison it also computes full-forward teacher margins with the fp32 head
at the same gold prefixes.

The question: at every cache flip, is the top-2 margin small enough that the
pre-registered guard would flag it?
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


def heads(h, W32, W16, b32, b16):
    h32 = h.float()
    lg32 = h32 @ W32.T
    if b32 is not None:
        lg32 = lg32 + b32
    lg16 = (h.half() @ W16.T).float()
    if b16 is not None:
        lg16 = lg16 + b16.float()
    return lg32, lg16


def stats(lg):
    top = torch.topk(lg, 2, dim=-1)
    return (lg.argmax(dim=-1), top.indices,
            top.values[:, 0] - top.values[:, 1])


def prefill(model, ids, mask, pos):
    out = model.model(ids, attention_mask=mask, position_ids=pos,
                      use_cache=True)
    return out.past_key_values, out.last_hidden_state[:, -1]


def step(model, tok, mask, pos, past):
    out = model.model(tok, attention_mask=mask, position_ids=pos,
                      past_key_values=past, use_cache=True)
    return out.past_key_values, out.last_hidden_state[:, -1]


def free_lane(model, W32, W16, b32, b16, ids0, mask0, n, follow):
    ids, mask = ids0.cuda().clone(), mask0.cuda().clone()
    with torch.inference_mode():
        past, h = prefill(model, ids, mask,
                          torch.arange(ids.shape[1], device=ids.device).unsqueeze(0).expand(ids.shape[0], -1))
        rows = []
        for k in range(n):
            lg32, lg16 = heads(h, W32, W16, b32, b16)
            p32, t32, m32 = stats(lg32)
            p16, t16, m16 = stats(lg16)
            rows.append(dict(step=k,
                             pred32=p32.tolist(), margin32=m32.tolist(),
                             top32=[t32[:, 0].tolist(), t32[:, 1].tolist()],
                             pred16=p16.tolist(), margin16=m16.tolist(),
                             top16=[t16[:, 0].tolist(), t16[:, 1].tolist()]))
            tok = (p32 if follow == "fp32" else p16).unsqueeze(1)
            pos = torch.tensor([[ids.shape[1]]], device=ids.device).expand(ids.shape[0], 1)
            ids = torch.cat([ids, tok], dim=1)
            mask = torch.cat([mask, torch.ones(ids.shape[0], 1, dtype=mask.dtype,
                                               device=mask.device)], dim=1)
            if k == n - 1:
                break
            past, h = step(model, tok, mask, pos, past)
    return ids, rows


def teacher_lane(model, W32, W16, b32, b16, ids0, mask0, gold, n):
    ids, mask = ids0.cuda().clone(), mask0.cuda().clone()
    rows = []
    with torch.inference_mode():
        past, h = prefill(model, ids, mask,
                          torch.arange(ids.shape[1], device=ids.device).unsqueeze(0).expand(ids.shape[0], -1))
        for k in range(n):
            gstep = [x[k] for x in gold]
            lg32, lg16 = heads(h, W32, W16, b32, b16)
            p32, t32, m32 = stats(lg32)
            p16, t16, m16 = stats(lg16)
            rows.append(dict(step=k, gold=gstep,
                             pred32=p32.tolist(), margin32=m32.tolist(),
                             top32=[t32[:, 0].tolist(), t32[:, 1].tolist()],
                             pred16=p16.tolist(), margin16=m16.tolist(),
                             top16=[t16[:, 0].tolist(), t16[:, 1].tolist()]))
            if k == n - 1:
                break
            tok = torch.tensor(gstep, device=ids.device).unsqueeze(1)
            pos = torch.tensor([[ids.shape[1]]], device=ids.device).expand(ids.shape[0], 1)
            ids = torch.cat([ids, tok], dim=1)
            mask = torch.cat([mask, torch.ones(ids.shape[0], 1, dtype=mask.dtype,
                                               device=mask.device)], dim=1)
            past, h = step(model, tok, mask, pos, past)
    return rows


def full_teacher(model, W32, W16, b32, b16, ids0, mask0, gold, n):
    rows = []
    with torch.inference_mode():
        for k in range(n):
            gstep = [x[k] for x in gold]
            ids = cat_prefix(ids0, gold, k).cuda()
            mask = torch.ones(ids.shape[0], ids.shape[1], dtype=torch.long,
                              device=ids.device)
            out = model.model(ids, attention_mask=mask,
                              position_ids=torch.arange(ids.shape[1], device=ids.device).unsqueeze(0).expand(ids.shape[0], -1))
            lg32, lg16 = heads(out.last_hidden_state[:, -1], W32, W16, b32, b16)
            p32, t32, m32 = stats(lg32)
            p16, t16, m16 = stats(lg16)
            rows.append(dict(step=k, gold=gstep,
                             pred32=p32.tolist(), margin32=m32.tolist(),
                             top32=[t32[:, 0].tolist(), t32[:, 1].tolist()],
                             pred16=p16.tolist(), margin16=m16.tolist(),
                             top16=[t16[:, 0].tolist(), t16[:, 1].tolist()]))
    return rows


def cat_prefix(ids0, gold, k):
    if k == 0:
        return ids0.clone()
    add = torch.tensor([x[:k] for x in gold]).to(ids0.device)
    return torch.cat([ids0, add], dim=1)


def summarize_teacher(rows, pids, head):
    wrong = []
    for r in rows:
        for i, p in enumerate(pids):
            if r[f"pred{head}"][i] != r["gold"][i]:
                wrong.append(dict(prompt=p, step=r["step"],
                                  margin=r[f"margin{head}"][i],
                                  gold=r["gold"][i],
                                  top1=r[f"top{head}"][0][i],
                                  top2=r[f"top{head}"][1][i]))
    undetected = [w for w in wrong if w["margin"] >= 0.05]
    return dict(wrong=wrong, n_wrong=len(wrong),
                undetected_at_0_05=undetected,
                min_margin=min((w["margin"] for w in wrong), default=None),
                max_margin=max((w["margin"] for w in wrong), default=None))


def census(rows, pids, head, eps):
    unc = [(r, i) for r in rows for i in range(len(pids))
           if r[f"margin{head}"][i] < eps]
    wrong = [(r, i) for r, i in unc
             if r[f"pred{head}"][i] != r["gold"][i]]
    return dict(uncertified=len(unc), wrong=len(wrong))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--out", default="/tmp/opencode/jobs/cache/cache_margin128.json")
    a = ap.parse_args()
    drift = json.load(open("/tmp/opencode/jobs/drift/drift128.json"))
    pids = list(PROMPTS)
    gold = [drift["results"][p]["gold"][:a.n] for p in pids]

    tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)
    tok.padding_side = "left"
    enc = tok([PROMPTS[p] for p in pids], return_tensors="pt", padding=True)
    ids0, mask0 = enc["input_ids"], enc["attention_mask"]

    print("loading fp16 (GPU) + fp32 head ...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        SNAP, dtype=torch.float16, device_map="cuda", local_files_only=True)
    model.eval()
    W32 = model.lm_head.weight.detach().float()
    W16 = model.lm_head.weight.detach()
    b32 = (model.lm_head.bias.detach().float()
           if model.lm_head.bias is not None else None)
    b16 = model.lm_head.bias.detach() if model.lm_head.bias is not None else None
    print(f"fp32 head {W32.numel()*4/1e9:.2f} GB", flush=True)

    man = dict(job="cache-margin", n=a.n, prompts=pids, gold=gold)

    t0 = time.time()
    ids_c32, free32 = free_lane(model, W32, W16, b32, b16, ids0, mask0,
                                a.n, "fp32")
    man["free_cache_fp32"] = dict(rows=free32, sec=round(time.time() - t0, 1))
    t0 = time.time()
    ids_c16, free16 = free_lane(model, W32, W16, b32, b16, ids0, mask0,
                                a.n, "fp16")
    man["free_cache_fp16"] = dict(rows=free16, sec=round(time.time() - t0, 1))
    t0 = time.time()
    teach = teacher_lane(model, W32, W16, b32, b16, ids0, mask0, gold, a.n)
    man["teacher_cache"] = dict(rows=teach, sec=round(time.time() - t0, 1))
    t0 = time.time()
    full = full_teacher(model, W32, W16, b32, b16, ids0, mask0, gold, a.n)
    man["teacher_full"] = dict(rows=full, sec=round(time.time() - t0, 1))

    for tag, lane_rows, head in (("free_cache_fp32", free32, "32"),
                                 ("free_cache_fp16", free16, "16")):
        res = {}
        for i, p in enumerate(pids):
            own = [r[f"pred{head}"][i] for r in lane_rows]
            res[p] = dict(match=own == gold[i],
                          first_div=first_div(own, gold[i]))
        man[tag]["results"] = res
        print(tag, {p: (v["match"], v["first_div"]) for p, v in res.items()},
              flush=True)

    man["teacher_cache_summary_fp32"] = summarize_teacher(teach, pids, "32")
    man["teacher_cache_summary_fp16"] = summarize_teacher(teach, pids, "16")
    man["teacher_full_summary_fp32"] = summarize_teacher(full, pids, "32")
    man["teacher_full_summary_fp16"] = summarize_teacher(full, pids, "16")
    man["census"] = {
        f"{lane}_{head}_eps{eps}": census(rows, pids, head, eps)
        for lane, rows in (("cache", teach), ("full", full))
        for head in ("32", "16")
        for eps in (0.005, 0.01, 0.02, 0.05, 0.1)
    }
    man["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(man, open(a.out, "w"), indent=1)

    for k in ("teacher_cache_summary_fp32", "teacher_cache_summary_fp16",
              "teacher_full_summary_fp32", "teacher_full_summary_fp16"):
        s = man[k]
        print(k, "n_wrong", s["n_wrong"], "min", s["min_margin"],
              "max", s["max_margin"],
              "undetected@0.05", len(s["undetected_at_0_05"]))
    print("census:")
    for k, v in man["census"].items():
        print(" ", k, v)
    print("peak", man["peak_vram_gb"], "GB; wrote", a.out)


if __name__ == "__main__":
    main()
