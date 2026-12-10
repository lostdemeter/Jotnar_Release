#!/usr/bin/env python3
"""Prospective test of the coverage rule — prediction written BEFORE the run.

Rule under test: for a shape absent from the training mixture, accuracy collapses; adding two
siblings of that shape preserves it.

The target shape is new: it appears in no previous experiment.

    tip_split(r, w):  n*(100+t)/100/k
    "A bill of n dollars has a t% tip and is split between k people. How much does each pay?"

Pre-registered prediction (do not edit after seeing results):

    base target >= 0.80            (otherwise the test is INCONCLUSIVE: no headroom)
    A target >= 0.90 * base        (siblings present -> preserved)
    B target <= 0.30 * base        (control shape instead -> destroyed)
    A - B     >= 0.50              (the effect is large)

Arms: S = 15 families from 5 shapes unrelated to the target and control (pct, unit, ratio,
diffprod, triple). A = S + 2 target siblings. B = S + 2 midpoint families (control).
Same size, examples, steps, seed.

    python llm/tools/frame_prospective.py --arm base
    python llm/tools/frame_prospective.py --arm A
    python llm/tools/frame_prospective.py --arm B
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import frame_steer_discover as fsd  # noqa: E402
import frame_capability_realization as fcr  # noqa: E402
import frame_shape_mixture as sm  # noqa: E402

REPO = HERE.parents[1]

PRED = {"base_min": 0.80, "A_min_frac": 0.90, "B_max_frac": 0.30, "gap_min": 0.50}

TRI_W = [
    "A triangle has base {a} and height {b}. What is its area?",
    "A triangular flag is {a} wide at the base and {b} tall. What is its area?",
    "A sail is cut as a triangle with base {a} and height {b}. How many square units of cloth?",
]

TIP_W = [
    "A bill of {n} dollars has a {t}% tip and is split between {k} people. How much does each pay?",
    "A {n} dollar meal with a {t}% service charge is shared by {k} people. What does each pay?",
    "A taxi fare of {n} dollars plus a {t}% tip is divided among {k} riders. What does each pay?",
]
S_SHAPES = ["pct", "unit", "ratio", "diffprod", "triple"]
CSHAPE = "mid"


def tip(r, w):
    n, t, k = r.choice([100, 200, 300, 400, 500]), r.choice([10, 15, 20, 25]), r.choice([2, 3, 4, 5])
    if (n * (100 + t)) % (100 * k):
        return tip(r, w)
    return w.format(n=n, t=t, k=k), f"{n}*(100+{t})/100/{k}"


def tri(r, w):
    a, b = r.randint(4, 40), r.randint(4, 40)
    if a * b % 2:
        return tri(r, w)
    return w.format(a=a, b=b), f"{a}*{b}/2"


def tri_family(idx):
    w = TRI_W[idx]

    def fam(r):
        for _ in range(100):
            q, e = tri(r, w)
            if fcr.safe_eval(e) == int(fcr.safe_eval(e)):
                return q, e
        raise RuntimeError("tri")

    return fam


def tip_family(idx):
    w = TIP_W[idx]

    def fam(r):
        for _ in range(100):
            q, e = tip(r, w)
            if fcr.safe_eval(e) == int(fcr.safe_eval(e)):
                return q, e
        raise RuntimeError("tip")

    return fam


def build(fams, n, seed):
    r = random.Random(seed)
    out = []
    while len(out) < n:
        q, e = r.choice(fams)(r)
        v = fcr.safe_eval(e)
        if v == int(v):
            out.append((q, e, int(v)))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="qwen25-1.5b-instruct")
    ap.add_argument("--arm", default="base", choices=["base", "A", "B"])
    ap.add_argument("--shape", default="tip", choices=["tip", "tri_area"])
    ap.add_argument("--n-train", type=int, default=2400)
    ap.add_argument("--n-eval", type=int, default=80)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--max-len", type=int, default=96)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train-seed", type=int, default=11,
                    help="data sampler seed; the real variance source")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(REPO / "target" / "prospective"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    name = fsd.REGISTRY.get(a.model, a.model)

    fam_target = tip_family if a.shape == "tip" else tri_family
    S = [sm.make_family(s, i) for s in S_SHAPES for i in range(3)]
    TS = [fam_target(1), fam_target(2)]
    CS = [sm.make_family(CSHAPE, 0), sm.make_family(CSHAPE, 1)]
    fams = S + (TS if a.arm == "A" else CS) if a.arm != "base" else S
    print(f"prospective target {a.shape} | arm {a.arm} | {len(fams)} families "
          f"(S={len(S)})", flush=True)

    import torch
    import torch.nn as nn
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    torch.manual_seed(a.seed)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).to(a.device)

    class LoRA(nn.Module):
        def __init__(self, base, r, alpha):
            super().__init__()
            self.base, self.scale = base, alpha / r
            dev = base.weight.device
            self.lora_A = nn.Parameter(torch.zeros(base.in_features, r, dtype=torch.float32, device=dev))
            self.lora_B = nn.Parameter(torch.zeros(r, base.out_features, dtype=torch.float32, device=dev))
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

        def forward(self, x):
            y = self.base(x)
            return y + ((x.float() @ self.lora_A @ self.lora_B) * self.scale).to(y.dtype)

    for layer in model.model.layers:
        for nm in ("q_proj", "k_proj", "v_proj", "o_proj"):
            setattr(layer.self_attn, nm, LoRA(getattr(layer.self_attn, nm), a.rank, a.alpha))
    for p in model.parameters():
        p.requires_grad = False
    lora_params = [p for nm, p in model.named_parameters() if "lora_" in nm]
    for p in lora_params:
        p.requires_grad = True

    train = build(fams, a.n_train, a.train_seed)
    target = build([fam_target(0)], a.n_eval, 21)
    sibling = build([fam_target(1)], a.n_eval, 31)
    control = build([sm.make_family(CSHAPE, 0)], a.n_eval, 41)
    seen = build(S, a.n_eval, 51)

    def predict(q, max_new=32):
        ids = tok(sm.make_prompt(q), return_tensors="pt").input_ids.to(a.device)
        with torch.no_grad():
            o = model.generate(ids, max_new_tokens=max_new, do_sample=False,
                               pad_token_id=tok.eos_token_id)
        try:
            return int(round(float(fcr.safe_eval(fcr.parse_expr(
                tok.decode(o[0, ids.shape[1]:], skip_special_tokens=True))))))
        except Exception:
            return None

    def acc(items):
        return sum(1 for q, e, v in items if predict(q) == v) / len(items)

    def report(tag):
        r = {"target": acc(target), "sibling": acc(sibling), "control": acc(control),
             "seen": acc(seen)}
        print(f"   {tag:<6} target {r['target']:.2f} | sibling {r['sibling']:.2f} | "
              f"control {r['control']:.2f} | seen {r['seen']:.2f}", flush=True)
        return r

    if a.arm == "base":
        r = report("base")
        res = {"model": name, "shape": a.shape, "arm": "base", "prediction": PRED, **r}
        (out / f"prospective_{a.shape}_base.json").write_text(json.dumps(res, indent=2))
        print("wrote", out / f"prospective_{a.shape}_base.json", flush=True)
        return 0

    def encode(q, e):
        p = tok(sm.make_prompt(q), add_special_tokens=False)["input_ids"]
        c = tok(f"{e})\n", add_special_tokens=False)["input_ids"]
        return (p + c)[: a.max_len], ([-100] * len(p) + c)[: a.max_len]

    opt = torch.optim.AdamW(lora_params, lr=a.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, a.steps))
    model.train()
    rng = random.Random(7)
    torch.manual_seed(a.seed)
    losses = []
    for step in range(1, a.steps + 1):
        batch = [train[rng.randrange(len(train))] for _ in range(a.batch)]
        enc = [encode(q, e) for q, e, _ in batch]
        L = max(len(x[0]) for x in enc)
        ids = torch.tensor([x[0] + [tok.pad_token_id] * (L - len(x[0])) for x in enc], device=a.device)
        lab = torch.tensor([x[1] + [-100] * (L - len(x[1])) for x in enc], device=a.device)
        att = (ids != tok.pad_token_id).long()
        loss = model(input_ids=ids, attention_mask=att, labels=lab).loss
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
        opt.step(); sched.step()
        losses.append(float(loss))
        if step % 100 == 0:
            print(f"  step {step}/{a.steps} loss {np.mean(losses[-100:]):.4f}", flush=True)

    model.eval()
    r = report(a.arm)
    tsfx = "" if a.train_seed == 11 else f"_t{a.train_seed}"
    res = {"model": name, "shape": a.shape, "arm": a.arm, "train_seed": a.train_seed,
           "prediction": PRED, "families": len(fams),
           "n_train": len(train), "steps": a.steps,
           "final_loss": float(np.mean(losses[-20:])), **r}
    (out / f"prospective_{a.shape}_{a.arm}{tsfx}.json").write_text(json.dumps(res, indent=2))
    print("wrote", out / f"prospective_{a.shape}_{a.arm}{tsfx}.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
