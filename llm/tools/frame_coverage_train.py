#!/usr/bin/env python3
"""Coverage experiment: does breadth in the training families reverse the held-out-template collapse?

The previous formalizer run trained 12 templates, held out 2, and took unseen-template accuracy from
0.29 (base) to 0.00 (trained). The hypothesis here is that the collapse is a coverage effect, not a
property of fine-tuning.

Design:
  * a pool of 24 structurally distinct families (different expression shapes, not restatements)
  * 6 families are held out and NEVER trained
  * coverage varies: --families 8 / 14 / 18 of the remaining 18
  * CONSTANT example count (2400) and steps (400), so the only variable is breadth:
    more families means fewer examples per family
  * eval on the same three sets every time:
        held-out families   (unseen structure)
        in-family params    (seen structure, unseen numbers)
        hard battery        (transfer, 20 items)

A coverage effect predicts the held-out-family number rising with --families. No effect predicts a
flat curve. Either is a result.

    python llm/tools/frame_coverage_train.py --model qwen25-1.5b-instruct --eval-only
    python llm/tools/frame_coverage_train.py --model qwen25-1.5b-instruct --families 18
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
import frame_schema_pipeline as fsp  # noqa: E402

REPO = HERE.parents[1]


def _ok(x):
    return x if float(x).is_integer() else None


# ------------------------------ family pool -------------------------------------------------
def f_rate(r):
    v, t = r.randint(20, 95), r.randint(2, 9)
    return f"A train travels {v} km/h for {t} hours. How far does it go, in km?", f"{v}*{t}"

def f_pct(r):
    n, p = r.choice([20, 40, 60, 80, 120, 160, 200, 240]), r.choice([5, 10, 15, 20, 25, 30, 40])
    if n * p % 100:
        return f_pct(r)
    return f"What is {p}% of {n}?", f"{n}*{p}/100"

def f_pct_left(r):
    n, p = r.choice([20, 40, 60, 80, 100, 120, 200]), r.choice([10, 20, 25, 50])
    if n * (100 - p) % 100:
        return f_pct_left(r)
    return (f"An item costs {n} dollars and is discounted {p}%. What is the price in dollars?",
            f"{n}*({100-p})/100")

def f_area(r):
    a, b = r.randint(3, 40), r.randint(3, 40)
    return f"A rectangle is {a} by {b}. What is its area?", f"{a}*{b}"

def f_perim(r):
    a, b = r.randint(3, 40), r.randint(3, 40)
    return f"What is the perimeter of a {a} by {b} rectangle?", f"2*({a}+{b})"

def f_unit(r):
    l, d = r.choice([4, 5, 6, 8, 10, 12]), r.choice([50, 100, 150, 200, 250, 300, 350, 400])
    if l * d % 100:
        return f_unit(r)
    return f"A car uses {l} litres per 100 km. How many litres for {d} km?", f"{l}*{d}/100"

def f_work(r):
    w, wl, d = r.randint(2, 6), r.randint(2, 8), r.randint(2, 6)
    w2, d2 = r.randint(4, 20), r.randint(2, 15)
    if (w2 * d2 * wl) % (w * d):
        return f_work(r)
    return (f"If {w} workers build {wl} walls in {d} days, how many walls do {w2} workers "
            f"build in {d2} days?", f"{w2}*{d2}*{wl}/({w}*{d})")

def f_recipe(r):
    p1, p2 = r.choice([2, 3, 4, 5, 6, 8]), r.choice([4, 6, 8, 10, 12, 15])
    g = r.choice([100, 150, 200, 300, 450, 600])
    if g * p2 % p1:
        return f_recipe(r)
    return f"A recipe for {p1} people uses {g} g. How many grams for {p2} people?", f"{g}*{p2}/{p1}"

def f_avg(r):
    xs = [r.randrange(2, 60, 2) for _ in range(4)]
    if sum(xs) % 4:
        return f_avg(r)
    return (f"What is the average of {xs[0]}, {xs[1]}, {xs[2]} and {xs[3]}?",
            f"({xs[0]}+{xs[1]}+{xs[2]}+{xs[3]})/4")

def f_frac(r):
    a, b = r.choice([(1, 2), (1, 3), (2, 3), (3, 4), (2, 5), (3, 5)])
    n = r.choice([60, 90, 120, 150, 180, 240, 300, 360])
    if n * a % b:
        return f_frac(r)
    return f"What is {a}/{b} of {n}?", f"{n}*{a}/{b}"

def f_read(r):
    p, d = r.choice([120, 180, 240, 288, 300, 360, 480]), r.choice([3, 4, 6, 8, 10, 12])
    if p % d:
        return f_read(r)
    return f"You read {p} pages in {d} days. How many pages per day?", f"{p}/{d}"

def f_consec(r):
    n = r.randint(10, 40)
    return f"Three consecutive integers sum to {3*n}. What is the largest?", f"({3*n})/3+1"

def f_rev_pct(r):
    p, v = r.choice([10, 20, 25, 50]), r.choice([110, 120, 125, 150, 200])
    if v * 100 % (100 + p):
        return f_rev_pct(r)
    return (f"After a {p}% rise a price is {v} dollars. What was the price before the rise, in dollars?",
            f"{v}*100/(100+{p})")

def f_compound(r):
    n, p, q = r.choice([100, 200, 400]), r.choice([10, 20, 25]), r.choice([10, 20])
    if n * (100 + p) * (100 - q) % 10000:
        return f_compound(r)
    return (f"A price of {n} dollars rises {p}% and then falls {q}%. What is the final price in dollars?",
            f"{n}*({100+p})*({100-q})/10000")

def f_sumdiff(r):
    small, diff = r.randint(5, 60), r.choice([2, 4, 6, 8, 10, 20])
    big = small + diff
    return (f"Two numbers sum to {small+big} and differ by {diff}. What is the larger number?",
            f"({small+big}+{diff})/2")

def f_change(r):
    paid, cost = r.randint(20, 100), r.randint(1, 19)
    return f"You pay {paid} dollars for an item costing {cost} dollars. How much change, in dollars?", f"{paid}-{cost}"

def f_unit_total(r):
    price, qty = r.randint(2, 25), r.randint(2, 12)
    return f"An item costs {price} dollars each. What do {qty} of them cost, in dollars?", f"{price}*{qty}"

def f_pack(r):
    per, boxes = r.randint(3, 20), r.randint(2, 12)
    total = per * boxes
    return f"{total} items are packed {per} per box. How many boxes are used?", f"{total}/{per}"

def f_wage(r):
    hours, rate = r.randint(3, 40), r.choice([12, 15, 18, 20, 25, 30])
    return f"You work {hours} hours at {rate} dollars per hour. How much do you earn, in dollars?", f"{hours}*{rate}"

def f_area_rem(r):
    a, b = r.randint(10, 40), r.randint(10, 40)
    c, d = r.randint(2, 9), r.randint(2, 9)
    return (f"A {a} by {b} sheet has a {c} by {d} corner removed. What is the remaining area?",
            f"{a}*{b}-{c}*{d}")

def f_sq_perim(r):
    s = r.randint(3, 50)
    return f"What is the perimeter of a square with side {s}?", f"4*{s}"

def f_volume(r):
    a, b, c = r.randint(2, 12), r.randint(2, 12), r.randint(2, 12)
    return f"A box is {a} by {b} by {c}. What is its volume?", f"{a}*{b}*{c}"

def f_speed_rev(r):
    d, t = r.choice([120, 180, 240, 300, 360, 480]), r.choice([2, 3, 4, 5, 6])
    if d % t:
        return f_speed_rev(r)
    return f"A car travels {d} km in {t} hours. What is its speed in km/h?", f"{d}/{t}"

def f_pct_fee(r):
    """Unique shape: percent of a base plus a fixed fee (no other family adds a constant)."""
    n, p = r.choice([40, 60, 80, 100, 120, 200]), r.choice([5, 10, 15, 25])
    k = r.choice([5, 10, 15, 20])
    if n * p % 100:
        return f_pct_fee(r)
    return (f"A bill of {n} dollars has a {p}% tax and a fixed fee of {k} dollars. "
            f"What is the total, in dollars?", f"{n}*(100+{p})/100+{k}")


POOL = [f_rate, f_pct, f_pct_left, f_area, f_perim, f_unit, f_work, f_recipe, f_avg, f_frac,
        f_read, f_consec, f_rev_pct, f_compound, f_sumdiff, f_change, f_unit_total, f_pack,
        f_wage, f_area_rem, f_sq_perim, f_volume, f_speed_rev, f_pct_fee]
HELD = [f_rev_pct, f_compound, f_sumdiff, f_area_rem, f_volume, f_pct_fee]
TRAINABLE = [f for f in POOL if f not in HELD]        # 18 families


def sample(fam, r, tries=200):
    for _ in range(tries):
        q, e = fam(r)
        v = val_of(e)
        if v is not None:
            return q, e, v
    return None


def val_of(expr):
    try:
        return int(round(float(fcr.safe_eval(expr))))
    except Exception:
        return None


def make_prompt(q):
    return f"{q}\nWrite one line of Python: print("


def build(fams, n, seed):
    r = random.Random(seed)
    out = []
    while len(out) < n:
        s = sample(r.choice(fams), r)
        if s:
            out.append(s)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="qwen25-1.5b-instruct")
    ap.add_argument("--families", type=int, default=18, help="how many of the 18 trainable families")
    ap.add_argument("--n-train", type=int, default=2400)
    ap.add_argument("--per-family", type=int, default=0,
                    help="if >0, n_train = families * this (constant depth per family)")
    ap.add_argument("--epochs", type=float, default=2.0,
                    help="used with --per-family to set steps = epochs * n_train/batch")
    ap.add_argument("--n-eval", type=int, default=120)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--max-len", type=int, default=96)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(REPO / "target" / "coverage"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    name = fsd.REGISTRY.get(a.model, a.model)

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

    fams = TRAINABLE[: a.families]
    if a.per_family:
        a.n_train = a.families * a.per_family
        a.steps = int(math.ceil(a.n_train / a.batch) * a.epochs)
    train = build(fams, a.n_train, 11)
    held_o = build(HELD, a.n_eval, 21)               # unseen structure
    held_by = {f.__name__: build([f], max(10, a.n_eval // len(HELD)), 100 + i)
               for i, f in enumerate(HELD)}
    seen = build(fams, a.n_eval, 31)                 # seen structure, unseen numbers
    battery = [(q, None, ans) for q, ans in fsp.BATTERY]

    def predict(q, max_new=32):
        ids = tok(make_prompt(q), return_tensors="pt").input_ids.to(a.device)
        with torch.no_grad():
            o = model.generate(ids, max_new_tokens=max_new, do_sample=False,
                               pad_token_id=tok.eos_token_id)
        txt = tok.decode(o[0, ids.shape[1]:], skip_special_tokens=True)
        expr = fcr.parse_expr(txt)
        return expr, val_of(expr)

    def evaluate(items):
        ok = sum(1 for q, e, v in items if predict(q)[1] == v)
        return ok / len(items)

    def report(tag):
        h, s, b = evaluate(held_o), evaluate(seen), evaluate(battery)
        per = {k: evaluate(v) for k, v in held_by.items()}
        print(f"   {tag:<12} families {a.families:>2} | held-out families {h:.2f} | "
              f"seen families {s:.2f} | battery {b:.2f}", flush=True)
        print("      per held-out family: " + "  ".join(
            f"{k.replace('f_','')}:{v:.2f}" for k, v in per.items()), flush=True)
        return h, s, b, per

    if a.eval_only:
        h, s, b, per = report("base")
        res = {"model": name, "eval_only": True, "seed": a.seed, "held_out_families": h,
               "seen_families": s, "battery": b, "per_family": per}
        (out / f"coverage_base_{a.model}.json").write_text(json.dumps(res, indent=2))
        print("wrote", out / f"coverage_base_{a.model}.json", flush=True)
        return 0

    def encode(q, e):
        p = tok(make_prompt(q), add_special_tokens=False)["input_ids"]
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
    h, s, b, per = report("trained")
    res = {"model": name, "families": a.families, "n_train": len(train), "steps": a.steps,
           "lr": a.lr, "per_family_n": a.per_family, "epochs": a.epochs,
           "final_loss": float(np.mean(losses[-20:])),
           "held_out_families": h, "seen_families": s, "battery": b, "per_family": per}
    tag = f"_f{a.families}" + (f"_d{a.per_family}" if a.per_family else "") + f"_s{a.seed}"
    (out / f"coverage_{a.model}{tag}.json").write_text(json.dumps(res, indent=2))
    print("wrote", out / f"coverage_{a.model}{tag}.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
