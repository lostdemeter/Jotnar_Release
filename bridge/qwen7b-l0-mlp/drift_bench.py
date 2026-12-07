#!/usr/bin/env python3
"""32-token drift harness: HF f32 gold vs fp16 cache / fp16 full-forward.

Gold = the f32 full-sequence forward (no cache), the same protocol the exact
T2 lane matches. Measures:
  - free-running token match (cache and full),
  - teacher-forced logit drift at every gold prefix,
  - per-layer hidden-state drift at the final gold prefix.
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
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--prompts", default=",".join(PROMPTS))
    ap.add_argument("--out", default="/tmp/opencode/jobs/drift/drift32.json")
    a = ap.parse_args()
    torch.set_num_threads(32)
    pids = [p for p in a.prompts.split(",") if p]
    texts = [PROMPTS[p] for p in pids]
    tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)
    tok.padding_side = "left"

    t0 = time.time()
    print("loading f32 (CPU) and fp16 (GPU) ...", flush=True)
    f32 = AutoModelForCausalLM.from_pretrained(
        SNAP, dtype=torch.float32, local_files_only=True)
    f32.eval()
    fp16 = AutoModelForCausalLM.from_pretrained(
        SNAP, dtype=torch.float16, device_map="cuda", local_files_only=True)
    fp16.eval()
    print(f"loaded in {time.time()-t0:.1f}s", flush=True)

    ids = tok(texts, return_tensors="pt", padding=True)
    plen = ids["input_ids"].shape[1]
    prompt_rows = ids["input_ids"].tolist()

    # ---- f32 gold, full forward ----
    gold_toks = [list(r) for r in prompt_rows]
    gold_logits = []
    tg = time.time()
    for k in range(a.n):
        with torch.no_grad():
            lg = f32(torch.tensor(gold_toks)).logits[:, -1].float()
        gold_logits.append(lg.clone())
        nxt = lg.argmax(-1).tolist()
        gold_toks = [r + [x] for r, x in zip(gold_toks, nxt)]
    gold = [r[plen:] for r in gold_toks]
    print(f"f32 gold: {a.n} steps in {time.time()-tg:.1f}s", flush=True)

    # ---- fp16 cache ----
    gids = {k: v.to("cuda") for k, v in ids.items()}
    with torch.no_grad():
        g = fp16.generate(**gids, max_new_tokens=a.n, min_new_tokens=a.n,
                          do_sample=False)
    cache = g[:, plen:].tolist()

    # ---- fp16 full-forward ----
    full_toks = [list(r) for r in prompt_rows]
    for _ in range(a.n):
        with torch.no_grad():
            lg = fp16(torch.tensor(full_toks).cuda()).logits[:, -1].float().cpu()
        nxt = lg.argmax(-1).tolist()
        full_toks = [r + [x] for r, x in zip(full_toks, nxt)]
    full = [r[plen:] for r in full_toks]

    # ---- teacher-forced fp16 at the gold prefixes ----
    teacher = []
    for k in range(a.n):
        pref = [prompt_rows[i] + gold[i][:k] for i in range(len(pids))]
        with torch.no_grad():
            lg = fp16(torch.tensor(pref).cuda()).logits[:, -1].float().cpu()
        ref = gold_logits[k]
        rel = ((lg - ref).norm(dim=-1) / (ref.norm(dim=-1) + 1e-30)).tolist()
        am = (lg.argmax(dim=-1) == ref.argmax(dim=-1)).tolist()
        teacher.append(dict(step=k, rel=rel, argmax_ok=sum(am), argmax=am))

    # ---- per-layer hidden-state drift at the final gold prefix ----
    pref = [prompt_rows[i] + gold[i] for i in range(len(pids))]
    with torch.no_grad():
        o32 = f32(torch.tensor(pref), output_hidden_states=True)
    with torch.no_grad():
        o16 = fp16(torch.tensor(pref).cuda(), output_hidden_states=True)
    layers = []
    for l in range(len(o32.hidden_states)):
        h32 = o32.hidden_states[l][:, -1].float()
        h16 = o16.hidden_states[l][:, -1].float().cpu()
        rel = ((h32 - h16).norm(dim=-1) / (h32.norm(dim=-1) + 1e-30)).tolist()
        layers.append(dict(layer=l, rel=rel, max=max(rel),
                           mean=sum(rel) / len(rel)))

    res = {}
    for i, pid in enumerate(pids):
        res[pid] = dict(
            gold=gold[i], cache=cache[i], full=full[i],
            cache_match=cache[i] == gold[i],
            full_match=full[i] == gold[i],
            cache_first_div=first_div(cache[i], gold[i]),
            full_first_div=first_div(full[i], gold[i]))
        print(f"{pid}: full_match={res[pid]['full_match']} "
              f"first_div={res[pid]['full_first_div']} | "
              f"cache_match={res[pid]['cache_match']} "
              f"first_div={res[pid]['cache_first_div']}", flush=True)

    man = dict(job="drift-32", n=a.n, prompts=pids, plen=plen,
               gold_protocol="f32 full forward (use_cache=False)",
               gold=gold, cache=cache, full=full, results=res,
               cache_all=all(v["cache_match"] for v in res.values()),
               full_all=all(v["full_match"] for v in res.values()),
               teacher=teacher, layer_drift=layers,
               peak_vram_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2),
               elapsed_s=round(time.time() - t0, 1))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(man, open(a.out, "w"), indent=1)
    print(f"\ncache_all={man['cache_all']} full_all={man['full_all']}")
    print("teacher rel (mean/max) and argmax by step:")
    for t in teacher:
        print(f"  step {t['step']:2d}: rel mean={sum(t['rel'])/len(t['rel']):.3e} "
              f"max={max(t['rel']):.3e} argmax={t['argmax_ok']}/{len(t['rel'])}")
    print("layer drift at the final gold prefix (max rel):")
    for l in layers:
        print(f"  layer {l['layer']:2d}: max={l['max']:.3e} mean={l['mean']:.3e}")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
