#!/usr/bin/env python3
"""Fast PyTorch lane (fp16/bf16) for Qwen2-7B-Instruct.

Greedy generation only; the lane is recorded as `fast`, never `exact`. The
gate compares its tokens to the HF f32 full-forward reference on p1-p8.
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


def load(dtype):
    tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)
    dt = torch.float16 if dtype == "fp16" else torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(
        SNAP, dtype=dt, device_map="cuda", local_files_only=True
    )
    model.eval()
    return tok, model


def generate(model, tok, text, n=8, protocol="cache"):
    ids = tok(text, return_tensors="pt").to("cuda")
    plen = ids["input_ids"].shape[1]
    with torch.no_grad():
        if protocol == "cache":
            out = model.generate(**ids, max_new_tokens=n, min_new_tokens=n,
                                 do_sample=False)
            new = out[0, plen:].tolist()
        else:
            toks = ids["input_ids"][0].tolist()
            for _ in range(n):
                lg = model(torch.tensor([toks], device="cuda"),
                           use_cache=False).logits[0, -1]
                toks.append(int(lg.argmax()))
            new = toks[plen:]
    return new, tok.decode(new)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dtype", choices=["fp16", "bf16"], default="fp16")
    ap.add_argument("--protocol", choices=["cache", "full"], default="cache")
    ap.add_argument("--prompts", default="p1,p2,p3,p4,p5,p6,p7,p8")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    t0 = time.time()
    tok, model = load(a.dtype)
    res = {}
    all_ok = True
    for pid in [p for p in a.prompts.split(",") if p]:
        text = PROMPTS[pid]
        new, txt = generate(model, tok, text, a.n, a.protocol)
        ref = json.load(open(f"/tmp/opencode/hf_greedy_full_{pid}.json"))
        ref_new = ref["generated"][len(ref["prompt"]):][:a.n]
        ok = new == ref_new
        all_ok = all_ok and ok
        res[pid] = dict(prompt=text, tokens=new, text=txt, ref=ref_new, match=ok,
                        first_div=next((i for i, (x, y) in enumerate(zip(new, ref_new))
                                        if x != y), None))
        print(f"{a.dtype} {a.protocol} {pid}: match={ok} "
              f"first_div={res[pid]['first_div']} {txt!r}", flush=True)
    man = dict(job="fast-lane", lane="fast", dtype=a.dtype, protocol=a.protocol,
               horizon=a.n, reference="HF f32 full forward (use_cache=False)",
               prompts=res, verdict="pass" if all_ok else "fail",
               elapsed_s=round(time.time() - t0, 1))
    out = a.out or f"/tmp/opencode/jobs/fast/{a.dtype}_{a.protocol}/manifest.json"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(man, open(out, "w"), indent=1)
    print("VERDICT", man["verdict"], "wrote", out, flush=True)


if __name__ == "__main__":
    main()
