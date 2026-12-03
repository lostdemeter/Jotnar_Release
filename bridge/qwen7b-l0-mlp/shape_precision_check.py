#!/usr/bin/env python3
"""Precision check: does bf16/fp16 preserve the layer edits vs the f32 reference?

Captures p1/p2 in bf16 and fp16 on the GPU and compares the pre-norm layer
states and the per-layer edits against the existing float32 capture.
"""
import os
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

SNAP = os.path.expanduser(
    "~/.cache/huggingface/hub/models--Qwen--Qwen2-7B-Instruct/snapshots/"
    "f2826a00ceef68f0f2b946d945ecc0477ce4450c"
)
P = "/tmp/opencode/prompts"
tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)

REF = {}
for p in ("p1", "p2"):
    Hh = np.load(f"{P}/{p}/ref_hidden_f32.npy")       # emb, layer0..26, post-norm
    pre = np.load(f"{P}/{p}/ref_pre_norm_f32.npy")   # layer27 pre-norm
    # 29 pre-norm states: emb + layer0..27
    REF[p] = np.stack([Hh[0]] + [Hh[i] for i in range(1, 28)] + [pre])
    REF[p + "_post"] = Hh[28]
    REF[p + "_txt"] = open(f"{P}/{p}/meta.json").read() if False else None

texts = {"p1": "The capital of France is", "p2": "The capital of Japan is"}


def capture(dtype):
    model = AutoModelForCausalLM.from_pretrained(
        SNAP, dtype=dtype, device_map="cuda", local_files_only=True
    )
    model.eval()
    out = {}
    for p, text in texts.items():
        ids = tok(text, return_tensors="pt").to("cuda")
        with torch.no_grad():
            o = model(**ids, output_hidden_states=True, use_cache=False)
        out[p] = np.stack([h[0].float().cpu().numpy() for h in o.hidden_states])
    del model
    torch.cuda.empty_cache()
    return out


def report(name, got):
    print(f"\n=== {name} ===")
    for p in ("p1", "p2"):
        ref = REF[p]
        # check which convention hs[-1] follows
        d_pre = np.abs(got[p][-1] - ref[-1]).max()
        d_post = np.abs(got[p][-1] - REF[p + "_post"]).max()
        print(f" {p}: hs[-1] vs pre-norm {d_pre:.3e}, vs post-norm {d_post:.3e}")
        for l in (0, 1, 4, 10, 17, 26, 27):
            h = got[p][l + 1] if l < 27 else got[p][-1]
            eh = np.abs(h - ref[l + 1]).max() / (np.abs(ref[l + 1]).max() + 1e-12)
            # edit
            if l == 0:
                inp = got[p][0]
            else:
                inp = got[p][l]
            e = h - inp
            if l == 0:
                ein = ref[0]
            else:
                ein = ref[l]
            eref = ref[l + 1] - ein
            ee = np.linalg.norm(e - eref) / (np.linalg.norm(eref) + 1e-12)
            print(f"   l{l:>2}: hidden_rel={eh:.2e} edit_rel={ee:.2e} "
                  f"|E|={np.linalg.norm(e):.3f} ref|E|={np.linalg.norm(eref):.3f}")


for name, dt in (("bf16", torch.bfloat16), ("fp16", torch.float16)):
    try:
        got = capture(dt)
        report(name, got)
    except Exception as exc:
        print(f"{name} FAILED: {exc}")
