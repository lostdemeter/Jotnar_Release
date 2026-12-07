#!/usr/bin/env python3
"""Cache-first lane with a top-2 margin guard and full-forward fallback.

Runs the manual KV cache (fp16 body + fp32 head). At every step, if the
cache's top-2 margin is below eps, recompute that step with the frozen
full-forward lane (fp16 body + fp32 head) and use its token. The token is then
fed back into the cache.

This is the demonstration hybrid: cache speed, full-forward decisions at the
rare near-ties. Gated on the f32 gold.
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


def head32(h, W, bias):
    lg = h.float() @ W.T
    if bias is not None:
        lg = lg + bias
    return lg


def head_stats(lg):
    top = torch.topk(lg, 2, dim=-1)
    return lg.argmax(dim=-1), top.values[:, 0] - top.values[:, 1]


def pos_ids(mask):
    pos = mask.long().cumsum(-1) - 1
    pos.masked_fill_(mask == 0, 1)
    return pos


def run_hybrid(model, W, bias, ids0, mask0, n, eps):
    ids, mask = ids0.cuda().clone(), mask0.cuda().clone()
    fallbacks = []
    rows = []
    with torch.inference_mode():
        out = model.model(ids, attention_mask=mask,
                          position_ids=pos_ids(mask), use_cache=True)
        past, h = out.past_key_values, out.last_hidden_state[:, -1]
        for k in range(n):
            lg_cache = head32(h, W, bias)
            pred_cache, margin = head_stats(lg_cache)
            pred = pred_cache.clone()
            flagged = margin < eps
            pred_full = None
            if bool(flagged.any()):
                fout = model.model(ids, attention_mask=mask,
                                   position_ids=pos_ids(mask))
                lgf = head32(fout.last_hidden_state[:, -1], W, bias)
                pred_full = lgf.argmax(dim=-1)
                pred[flagged] = pred_full[flagged]
                for i in flagged.nonzero().flatten().tolist():
                    fallbacks.append(dict(step=k, row=i,
                                          margin=round(float(margin[i]), 6),
                                          cache=int(pred_cache[i]),
                                          full=int(pred_full[i])))
            rows.append(dict(step=k, pred=pred.tolist(),
                             pred_cache=pred_cache.tolist(),
                             margin=margin.tolist(),
                             flagged=flagged.tolist()))
            tok = pred.unsqueeze(1)
            pos = torch.tensor([[ids.shape[1]]], device=ids.device).expand(
                ids.shape[0], 1)
            ids = torch.cat([ids, tok], dim=1)
            mask = torch.cat([mask, torch.ones(ids.shape[0], 1,
                                               dtype=mask.dtype,
                                               device=mask.device)], dim=1)
            if k == n - 1:
                break
            past, h = _step(model, tok, mask, pos, past)
    return ids, rows, fallbacks


def _step(model, tok, mask, pos, past):
    out = model.model(tok, attention_mask=mask, position_ids=pos,
                      past_key_values=past, use_cache=True)
    return out.past_key_values, out.last_hidden_state[:, -1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--eps-list", default="0.005,0.01,0.05")
    ap.add_argument("--out", default="/tmp/opencode/jobs/cache/cache_guard128.json")
    a = ap.parse_args()
    eps_list = [float(x) for x in a.eps_list.split(",")]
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
    print(f"fp32 head {W.numel()*4/1e9:.2f} GB", flush=True)

    man = dict(job="cache-guard", n=a.n, prompts=pids, gold=gold)
    for eps in eps_list:
        t0 = time.time()
        ids, rows, fb = run_hybrid(model, W, bias, enc["input_ids"],
                                   enc["attention_mask"], a.n, eps)
        sec = time.time() - t0
        res = {}
        for i, p in enumerate(pids):
            own = [r["pred"][i] for r in rows]
            res[p] = dict(match=own == gold[i],
                          first_div=first_div(own, gold[i]))
        man[f"eps{eps}"] = dict(results=res, fallbacks=fb, sec=round(sec, 1),
                                rows=rows)
        print(f"eps={eps}: {sum(v['match'] for v in res.values())}/{len(pids)} "
              f"fallbacks={len(fb)} sec={sec:.1f} "
              f"({a.n*len(pids)/sec:.0f} tok/s)", flush=True)
        print("  mismatches:", {p: v["first_div"] for p, v in res.items()
                                if not v["match"]}, flush=True)
        print("  fallback steps:", [(pids[f['row']], f['step'], f['margin'])
                                    for f in fb], flush=True)
    man["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(man, open(a.out, "w"), indent=1)
    print("peak", man["peak_vram_gb"], "GB; wrote", a.out)


if __name__ == "__main__":
    main()
