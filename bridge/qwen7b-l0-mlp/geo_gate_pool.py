#!/usr/bin/env python3
"""Pooled hidden-state test on the preflight-hard suite.

The last-token state carries semantics in-distribution but not across families.
Here we keep several pools from the same forward:

  last       hidden at the final token
  tail_mean  mean over the last TAIL tokens (covers the plan)
  tail_max   elementwise max over the last TAIL tokens
  all_mean   mean over the whole prompt+plan

Each pool is reduced to PCA-64 and fed to the same linear Jotnar head.
"""
import json
import os
import sys
import tempfile

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import geo_gate_train as G  # noqa
from freeform_hard import make_hard_tasks  # noqa
from geo_gate_hard import plan_text, prompt_for  # noqa
from precision_probe import SNAP, install, pos_ids, restore  # noqa

FIT = os.path.join(HERE, "..", "..", "target", "release", "jotnar-fit")
D = 64
LR, STEPS = 0.05, 200
TAIL = 160


@torch.inference_mode()
def pools_of(model, tok, text):
    enc = tok(text, return_tensors="pt")
    ids = enc["input_ids"].cuda()
    mask = torch.ones_like(ids)
    out = model.model(ids, attention_mask=mask, position_ids=pos_ids(mask),
                      use_cache=False)
    h = out.last_hidden_state[0].float().cpu().numpy()      # [S, D]
    tail = h[-min(TAIL, h.shape[0]):]
    return dict(last=h[-1], tail_mean=tail.mean(axis=0),
                tail_max=tail.max(axis=0), all_mean=h.mean(axis=0))


def main():
    tasks = make_hard_tasks(seed=7, variants=8)
    tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)
    base = AutoModelForCausalLM.from_pretrained(
        SNAP, dtype=torch.float16, device_map="cuda", local_files_only=True)
    core = base
    core.eval()
    saved = install(core, "fp32_resid")

    keys = ["last", "tail_mean", "tail_max", "all_mean"]
    banks = {k: [] for k in keys}
    y, tnames, fams = [], [], []
    try:
        for ti, task in enumerate(tasks):
            for code, label in [(task["reference"], 1)] + \
                    [(w, 0) for w in task["wrong"]]:
                p = pools_of(core, tok, plan_text(task, code))
                for k in keys:
                    banks[k].append(p[k].astype(np.float16))
                y.append(label)
                tnames.append(task["name"])
                fams.append(task["family"])
            print(f"[{ti + 1:2d}/{len(tasks)}] {task['name']}", flush=True)
    finally:
        restore(saved)

    y = np.array(y, np.int64)
    tnames = np.array(tnames)
    fams = np.array(fams)
    np.savez_compressed("/tmp/opencode/jobs/geo_gate/pool_feats.npz",
                        y=y, tnames=tnames, fams=fams,
                        **{k: np.stack(v) for k, v in banks.items()})
    print(f"\n{len(y)} candidates, {y.sum()} correct")


if __name__ == "__main__":
    main()
