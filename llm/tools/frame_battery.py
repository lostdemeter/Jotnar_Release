#!/usr/bin/env python3
"""Prospective battery: test the coverage rule on several fresh shapes at once.

Design (matched arms):
    S   = 15 families from 5 shapes unrelated to any target         (fixed)
    A   = S + (siblings of every target shape)                      (shape covered)
    B   = S + (same number of control-shape families)               (shape not covered)
    base= no training

Each target shape contributes 3 wordings: wording 0 is held out for evaluation, wordings 1-2 are
the siblings present in A (and absent in B).

    python llm/tools/frame_battery.py --mode base --shapes hours_min,dozen,...
    python llm/tools/frame_battery.py --mode A --shapes ...
    python llm/tools/frame_battery.py --mode B --shapes ...

Predictions are pre-registered in the README, not here.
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


def _hours_min(r, w):
    h, m = r.randint(1, 9), r.choice([0, 15, 30, 45])
    return w.format(h=h, m=m), f"{h}*60+{m}"


def _dozen(r, w):
    n = r.randint(2, 12)
    return w.format(n=n), f"{n}*12"


def _tri_perim(r, w):
    a, b, c = r.randint(2, 20), r.randint(2, 20), r.randint(2, 20)
    return w.format(a=a, b=b, c=c), f"{a}+{b}+{c}"


def _money_split(r, w):
    n, k = r.choice([120, 180, 240, 300, 360, 480]), r.choice([2, 3, 4, 5, 6])
    if n % k:
        return _money_split(r, w)
    return w.format(n=n, k=k), f"{n}/{k}"


def _avg3(r, w):
    xs = [r.randrange(2, 60, 2) for _ in range(3)]
    if sum(xs) % 3:
        return _avg3(r, w)
    return w.format(a=xs[0], b=xs[1], c=xs[2]), f"({xs[0]}+{xs[1]}+{xs[2]})/3"


def _pct_of_pct(r, w):
    n, p, q = r.choice([1000, 2000, 4000, 10000]), r.choice([10, 20, 25, 50]), r.choice([10, 20, 50])
    if n * p * q % 10000:
        return _pct_of_pct(r, w)
    return w.format(n=n, p=p, q=q), f"{n}*{p}/100*{q}/100"


def _disc_fee(r, w):
    n, p = r.choice([100, 200, 300, 400]), r.choice([10, 20, 25])
    f = r.choice([5, 10, 15])
    if n * (100 - p) % 100:
        return _disc_fee(r, w)
    return w.format(n=n, p=p, f=f), f"{n}*({100-p})/100+{f}"


FRESH = {
    "hours_min": (_hours_min, [
        "A film runs {h} hours and {m} minutes. How many minutes is that?",
        "A journey takes {h} hours and {m} minutes. How many minutes in total?",
        "A meeting lasts {h} hours and {m} minutes. What is the duration in minutes?"]),
    "dozen": (_dozen, [
        "How many items are in {n} dozen?",
        "A bakery makes {n} dozen rolls. How many rolls is that?",
        "{n} dozen eggs. How many eggs?"]),
    "tri_perim": (_tri_perim, [
        "A triangle has sides {a}, {b} and {c}. What is its perimeter?",
        "A triangular garden has sides {a}, {b} and {c} metres. What is the perimeter in metres?",
        "A triangular plot has edges {a}, {b} and {c}. What is the total edge length?"]),
    "money_split": (_money_split, [
        "A bill of {n} dollars is split equally between {k} people. How much does each pay?",
        "{n} dollars is shared equally by {k} friends. How much does each get?",
        "A prize of {n} dollars is divided equally among {k} winners. How much each?"]),
    "avg3": (_avg3, [
        "What is the average of {a}, {b} and {c}?",
        "Three tests scored {a}, {b} and {c}. What is the mean score?",
        "What is the mean of {a}, {b} and {c}?"]),
    "pct_of_pct": (_pct_of_pct, [
        "What is {q}% of {p}% of {n}?",
        "A {p}% share of {n} is then reduced by {q}%. How much remains?",
        "What is {q}% of a {p}% portion of {n}?"]),
    "disc_fee": (_disc_fee, [
        "A {n} dollar item is {p}% off with a {f} dollar fee. What is the total in dollars?",
        "A {n} dollar coat is discounted {p}% and has {f} dollars shipping. What is the total?",
        "A {n} dollar order gets {p}% off and a {f} dollar delivery charge. What is the total?"]),
}

S_SHAPES = ["pct", "unit", "ratio", "diffprod", "triple"]
# Control shapes must be absent from S and from every target (else they would already be covered).
# These are the three shape_mixture shapes not in S; each has three wordings.
CONTROL_SHAPES = ["mid", "pctfee", "rev"]


def make_family(shape, idx):
    fn, wordings = FRESH[shape] if shape in FRESH else sm.SHAPES[shape]
    w = wordings[idx].replace("TARGET_A ", "")

    def fam(r):
        for _ in range(200):
            q, e = fn(r, w)
            v = fcr.safe_eval(e)
            if v == int(v):
                return q, e
        raise RuntimeError(shape)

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
    ap.add_argument("--shapes", required=True)
    ap.add_argument("--mode", default="base", choices=["base", "A", "B"])
    ap.add_argument("--n-train", type=int, default=2400)
    ap.add_argument("--n-eval", type=int, default=60)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--max-len", type=int, default=96)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(REPO / "target" / "battery"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    name = fsd.REGISTRY.get(a.model, a.model)
    targets = [s.strip() for s in a.shapes.split(",") if s.strip()]

    S = [sm.make_family(s, i) for s in S_SHAPES for i in range(3)]
    TS = [make_family(t, i) for t in targets for i in range(1, 3)]
    for t in targets:
        if t in S_SHAPES or t in CONTROL_SHAPES:
            raise SystemExit(f"target {t!r} is already in S or the control set; not a fresh shape")
    # Round-robin over control shapes so B gets a spread, matched in count to A's siblings.
    CS = [sm.make_family(CONTROL_SHAPES[i % len(CONTROL_SHAPES)], i // len(CONTROL_SHAPES))
          for i in range(2 * len(targets))]
    fams = S + (TS if a.mode == "A" else CS) if a.mode != "base" else S
    print(f"battery {targets} | mode {a.mode} | families {len(fams)}", flush=True)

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

    train = build(fams, a.n_train, 11)
    sets = {}
    for k, t in enumerate(targets):
        sets[t] = build([make_family(t, 0)], a.n_eval, 200 + k)
    sib = {t: build([make_family(t, 1)], a.n_eval, 300 + k) for k, t in enumerate(targets)}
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
        r = {t: acc(sets[t]) for t in targets}
        s = {t: acc(sib[t]) for t in targets}
        seen_a = acc(seen)
        print(f"   {tag:<5} " + " ".join(f"{t}:{r[t]:.2f}" for t in targets)
              + f" | seen {seen_a:.2f}", flush=True)
        print("         sibling: " + " ".join(f"{t}:{s[t]:.2f}" for t in targets), flush=True)
        return r, s, seen_a

    if a.mode == "base":
        r, s, seen_a = report("base")
        res = {"model": name, "mode": "base", "targets": targets, "target": r,
               "sibling": s, "seen": seen_a}
        (out / "battery_base.json").write_text(json.dumps(res, indent=2))
        print("wrote", out / "battery_base.json", flush=True)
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
        if step % 200 == 0:
            print(f"  step {step}/{a.steps} loss {np.mean(losses[-100:]):.4f}", flush=True)

    model.eval()
    r, s, seen_a = report(a.mode)
    res = {"model": name, "mode": a.mode, "targets": targets, "target": r, "sibling": s,
           "seen": seen_a, "families": len(fams), "steps": a.steps,
           "final_loss": float(np.mean(losses[-20:]))}
    (out / f"battery_{a.mode}.json").write_text(json.dumps(res, indent=2))
    print("wrote", out / f"battery_{a.mode}.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
