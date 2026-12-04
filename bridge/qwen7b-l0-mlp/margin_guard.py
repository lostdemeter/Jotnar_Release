#!/usr/bin/env python3
"""Top-2 margin guard for the fp16 full-forward lane.

A token is *certified* if the fast lane's top-2 logit margin is at or above a
declared threshold; otherwise it is flagged as a near-tie (uncertified). The
guard never changes the token. Reported two ways:
  - teacher-forced at the f32 gold prefix (the sound view),
  - free-running on the fast lane's own prefix (production view).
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


def summarize(rows):
    wrong = [r for r in rows if r["pred"] != r["gold"]]
    wrong_cert = [r for r in wrong if r["certified"]]
    unc = [r for r in rows if not r["certified"]]
    return dict(tokens=len(rows),
                certified=sum(1 for r in rows if r["certified"]),
                uncertified=len(unc),
                wrong=len(wrong),
                wrong_certified=len(wrong_cert),
                correct_uncertified=len([r for r in unc if r["pred"] == r["gold"]]),
                first_wrong=next(((r["step"], r["prompt"]) for r in wrong), None),
                wrong_certified_rows=wrong_cert[:10])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--eps", type=float, default=0.05,
                    help="pre-registered top-2 margin threshold (logits)")
    ap.add_argument("--out", default="/tmp/opencode/jobs/guard/guard128.json")
    a = ap.parse_args()
    drift = json.load(open("/tmp/opencode/jobs/drift/drift128.json"))
    pids = list(PROMPTS)
    tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        SNAP, dtype=torch.float16, device_map="cuda", local_files_only=True)
    model.eval()
    ids = tok([PROMPTS[p] for p in pids], return_tensors="pt", padding=True)
    plen = ids["input_ids"].shape[1]
    prompt_rows = ids["input_ids"].tolist()

    # free-running: the fast lane's own prefix
    toks = [list(r) for r in prompt_rows]
    free = []
    for k in range(a.n):
        with torch.no_grad():
            lg = model(torch.tensor(toks).cuda()).logits[:, -1].float().cpu()
        top = torch.topk(lg, 2, dim=-1)
        margin = (top.values[:, 0] - top.values[:, 1]).tolist()
        # the generation lane uses argmax; topk tie-breaks differently on an
        # exact tie, so pred must come from argmax to match what is emitted.
        pred = lg.argmax(dim=-1).tolist()
        for i, p in enumerate(pids):
            free.append(dict(step=k, prompt=p, pred=pred[i],
                             gold=drift["results"][p]["gold"][k],
                             margin=round(margin[i], 5),
                             certified=margin[i] >= a.eps))
        toks = [r + [x] for r, x in zip(toks, pred)]

    # teacher-forced at the f32 gold prefixes
    teacher = []
    for k in range(a.n):
        pref = [prompt_rows[i] + drift["results"][p]["gold"][:k]
                for i, p in enumerate(pids)]
        with torch.no_grad():
            lg = model(torch.tensor(pref).cuda()).logits[:, -1].float().cpu()
        top = torch.topk(lg, 2, dim=-1)
        margin = (top.values[:, 0] - top.values[:, 1]).tolist()
        pred = lg.argmax(dim=-1).tolist()
        for i, p in enumerate(pids):
            teacher.append(dict(step=k, prompt=p, pred=pred[i],
                                gold=drift["results"][p]["gold"][k],
                                margin=round(margin[i], 5),
                                certified=margin[i] >= a.eps))

    tsum, fsum = summarize(teacher), summarize(free)
    p732 = [r for r in teacher if r["prompt"] == "p7" and r["step"] == 32]
    man = dict(job="margin-guard", n=a.n, eps=a.eps,
               prompt_ids=pids,
               teacher=dict(summary=tsum, rows=teacher),
               free=dict(summary=fsum, rows=free),
               p7_step32=p732)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(man, open(a.out, "w"), indent=1)
    print(f"eps={a.eps}")
    print("teacher (gold prefix):", tsum)
    print("free-running:", fsum)
    print("p7 step 32:", p732)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
