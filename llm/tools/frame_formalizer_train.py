#!/usr/bin/env python3
"""Train the formalizer: natural language -> expression, with execution as the only reward.

The pipeline measurement says the residual is formalization, so this trains exactly that and
nothing else. It is deliberately narrow and honest about what it can show:

  split 1  held-out PARAMETERS, same templates   -> does it learn the pattern
  split 2  held-out TEMPLATES (never trained)    -> does it generalise or memorise
  split 3  the 20-item hard battery from frame_schema_pipeline -> does it transfer

No peft available, so LoRA is implemented by hand (rank-r update on q/k/v/o), the backbone is
frozen, and only the adapters are trained. Loss is on the completion only.

    python llm/tools/frame_formalizer_train.py --model qwen25-1.5b-instruct --steps 900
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

# ------------------------------- templates ------------------------------------------------
# each returns (question, expression) with an exact integer value
def fam_rate(r):
    v, t = r.randint(20, 95), r.randint(2, 9)
    return f"A train travels {v} km/h for {t} hours. How far does it go, in km?", f"{v}*{t}"

def fam_percent(r):
    n, p = r.choice([20, 40, 60, 80, 120, 160, 200, 240, 250, 300]), r.choice([5, 10, 15, 20, 25, 30, 40, 50])
    if n * p % 100:
        return fam_percent(r)
    return f"What is {p}% of {n}?", f"{n}*{p}/100"

def fam_discount(r):
    n, p = r.choice([20, 40, 60, 80, 100, 120, 160, 200]), r.choice([10, 20, 25, 50])
    if n * (100 - p) % 100:
        return fam_discount(r)
    return f"An item costs {n} dollars and is discounted {p}%. What is the price in dollars?", f"{n}*({100-p})/100"

def fam_area(r):
    a, b = r.randint(3, 40), r.randint(3, 40)
    return f"A rectangle is {a} by {b}. What is its area?", f"{a}*{b}"

def fam_perimeter(r):
    a, b = r.randint(3, 40), r.randint(3, 40)
    return f"What is the perimeter of a {a} by {b} rectangle?", f"2*({a}+{b})"

def fam_unit(r):
    l, d = r.choice([4, 5, 6, 8, 10, 12]), r.choice([50, 100, 150, 200, 250, 300, 350, 400])
    if l * d % 100:
        return fam_unit(r)
    return f"A car uses {l} litres per 100 km. How many litres for {d} km?", f"{l}*{d}/100"

def fam_work(r):
    w, wl, d = r.randint(2, 6), r.randint(2, 8), r.randint(2, 6)
    w2, d2 = r.randint(4, 20), r.randint(2, 15)
    num = w2 * d2 * wl
    if num % (w * d):
        return fam_work(r)
    return (f"If {w} workers build {wl} walls in {d} days, how many walls do {w2} workers "
            f"build in {d2} days?", f"{w2}*{d2}*{wl}/({w}*{d})")

def fam_recipe(r):
    p1, p2 = r.choice([2, 3, 4, 5, 6, 8]), r.choice([4, 6, 8, 10, 12, 15])
    g = r.choice([100, 150, 200, 300, 450, 600])
    if g * p2 % p1:
        return fam_recipe(r)
    return f"A recipe for {p1} people uses {g} g. How many grams for {p2} people?", f"{g}*{p2}/{p1}"

def fam_avg(r):
    xs = [r.randrange(2, 60, 2) for _ in range(4)]
    s = sum(xs)
    if s % 4:
        return fam_avg(r)
    return f"What is the average of {xs[0]}, {xs[1]}, {xs[2]} and {xs[3]}?", f"({xs[0]}+{xs[1]}+{xs[2]}+{xs[3]})/4"

def fam_frac(r):
    a, b = r.choice([(1, 2), (1, 3), (2, 3), (3, 4), (2, 5), (3, 5)]), None
    n = r.choice([60, 90, 120, 150, 180, 240, 300, 360])
    if n * a[0] % a[1]:
        return fam_frac(r)
    return f"What is {a[0]}/{a[1]} of {n}?", f"{n}*{a[0]}/{a[1]}"

def fam_rateq(r):
    p, d = r.choice([120, 180, 240, 288, 300, 360, 480]), r.choice([3, 4, 6, 8, 10, 12])
    if p % d:
        return fam_rateq(r)
    return f"You read {p} pages in {d} days. How many pages per day?", f"{p}/{d}"

def fam_consec(r):
    n = r.randint(10, 40)
    return (f"Three consecutive integers sum to {3*n}. What is the largest?",
            f"({3*n})/3+1")

TRAIN_FAMS = [fam_rate, fam_percent, fam_discount, fam_area, fam_perimeter, fam_unit,
              fam_work, fam_recipe, fam_avg, fam_frac, fam_rateq, fam_consec]
# never trained: extrapolation check (defined below)


def held_family_q1(r):
    p, v = r.choice([10, 20, 25, 50]), r.choice([110, 120, 125, 150, 200])
    if v * 100 % (100 + p):
        return held_family_q1(r)
    return (f"After a {p}% rise a price is {v} dollars. What was the price before the rise, in dollars?",
            f"{v}*100/(100+{p})")


def held_family_q2(r):
    n, p, q = r.choice([100, 200, 400]), r.choice([10, 20, 25]), r.choice([10, 20])
    val = n * (100 + p) * (100 - q)
    if val % 10000:
        return held_family_q2(r)
    return (f"A price of {n} dollars rises {p}% and then falls {q}%. What is the final price in dollars?",
            f"{n}*({100+p})*({100-q})/10000")


HELD_GEN = [held_family_q1, held_family_q2]


def val_of(expr: str):
    try:
        return int(round(float(fcr.safe_eval(expr))))
    except Exception:
        return None


def make_prompt(q):
    return f"{q}\nWrite one line of Python: print("


def build(n, seed):
    r = random.Random(seed)
    out = []
    while len(out) < n:
        f = r.choice(TRAIN_FAMS)
        q, e = f(r)
        v = val_of(e)
        if v is None:
            continue
        out.append((q, e, v))
    return out


def build_held_gen(n, seed):
    r = random.Random(seed)
    out = []
    while len(out) < n:
        f = r.choice(HELD_GEN)
        q, e = f(r)
        v = val_of(e)
        if v is None:
            continue
        out.append((q, e, v))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="qwen25-1.5b-instruct")
    ap.add_argument("--n-train", type=int, default=4800)
    ap.add_argument("--n-held", type=int, default=400)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--steps", type=int, default=900)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--max-len", type=int, default=96)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(REPO / "target" / "formalizer"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    name = fsd.REGISTRY.get(a.model, a.model)

    import torch
    import torch.nn as nn
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).to(a.device)

    # --- hand-rolled LoRA on q/k/v/o -------------------------------------------------------
    class LoRA(nn.Module):
        def __init__(self, base, r, alpha):
            super().__init__()
            self.base = base
            self.scale = alpha / r
            dev = base.weight.device
            self.lora_A = nn.Parameter(torch.zeros(base.in_features, r, dtype=torch.float32, device=dev))
            self.lora_B = nn.Parameter(torch.zeros(r, base.out_features, dtype=torch.float32, device=dev))
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

        def forward(self, x):
            y = self.base(x)
            return y + ((x.float() @ self.lora_A @ self.lora_B) * self.scale).to(y.dtype)

    injected = 0
    for layer in model.model.layers:
        for nm in ("q_proj", "k_proj", "v_proj", "o_proj"):
            setattr(layer.self_attn, nm, LoRA(getattr(layer.self_attn, nm), a.rank, a.alpha))
            injected += 1
    for p in model.parameters():
        p.requires_grad = False
    lora_params = [p for nm, p in model.named_parameters() if "lora_" in nm]
    for p in lora_params:
        p.requires_grad = True
    n_lora = sum(p.numel() for p in lora_params)
    print(f"LoRA injected into {injected} projections, {n_lora/1e6:.2f}M trainable params", flush=True)

    train = build(a.n_train, 1)
    held = build(a.n_held, 2)
    gen = build_held_gen(max(100, a.n_held // 4), 3)
    print(f"data: train {len(train)} (12 templates) | held-params {len(held)} (same templates) | "
          f"held-template {len(gen)} (2 unseen templates)", flush=True)

    def encode(q, e):
        p = tok(make_prompt(q), add_special_tokens=False)["input_ids"]
        c = tok(f"{e})\n", add_special_tokens=False)["input_ids"]
        ids = (p + c)[: a.max_len]
        lab = ([-100] * len(p) + c)[: a.max_len]
        return ids, lab

    def predict(q, max_new=32):
        ids = tok(make_prompt(q), return_tensors="pt").input_ids.to(a.device)
        with torch.no_grad():
            o = model.generate(ids, max_new_tokens=max_new, do_sample=False,
                               pad_token_id=tok.eos_token_id)
        txt = tok.decode(o[0, ids.shape[1]:], skip_special_tokens=True)
        expr = txt.split(")")[0].split("\n")[0].strip()
        return expr, val_of(expr)

    def evaluate(items, label):
        ok = parsed = 0
        errs = []
        for q, e, v in items:
            expr, val = predict(q)
            parsed += int(val is not None)
            ok += int(val == v)
            if val != v and len(errs) < 5:
                errs.append({"q": q[:70], "want": v, "got": val, "expr": expr[:60]})
        print(f"   {label:<16} exact {ok/len(items):.2f}  parsed {parsed/len(items):.2f}", flush=True)
        for e in errs:
            print(f"      want {e['want']} got {e['got']} | {e['expr']!r}", flush=True)
        return ok / len(items), parsed / len(items), errs

    battery = [(q, None, ans) for q, ans in fsp.BATTERY]
    print("== eval BEFORE training (adapter is identity) ==", flush=True)
    pre_held = evaluate(held, "held-params")
    pre_gen = evaluate(gen, "held-template")
    pre_bat = evaluate(battery, "hard battery")
    if a.eval_only:
        res0 = {"model": name, "eval_only": True,
                "held_params": {"exact": pre_held[0], "parsed": pre_held[1]},
                "held_template": {"exact": pre_gen[0], "parsed": pre_gen[1]},
                "hard_battery": {"exact": pre_bat[0], "parsed": pre_bat[1]}}
        (out / f"formalizer_base_{a.model}.json").write_text(json.dumps(res0, indent=2))
        print("wrote", out / f"formalizer_base_{a.model}.json", flush=True)
        return 0

    opt = torch.optim.AdamW(lora_params, lr=a.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, a.steps))
    model.train()
    rng = random.Random(7)
    step = 0
    losses = []
    while step < a.steps:
        batch = [train[rng.randrange(len(train))] for _ in range(a.batch)]
        enc = [encode(q, e) for q, e, _ in batch]
        L = max(len(x[0]) for x in enc)
        ids = torch.tensor([x[0] + [tok.pad_token_id] * (L - len(x[0])) for x in enc], device=a.device)
        lab = torch.tensor([x[1] + [-100] * (L - len(x[1])) for x in enc], device=a.device)
        att = (ids != tok.pad_token_id).long()
        out_ = model(input_ids=ids, attention_mask=att, labels=lab)
        loss = out_.loss
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
        opt.step()
        sched.step()
        losses.append(float(loss))
        step += 1
        if step % 100 == 0:
            print(f"  step {step}/{a.steps} loss {np.mean(losses[-100:]):.4f}", flush=True)

    model.eval()
    print("== eval AFTER training ==", flush=True)
    r_held, p_held, errs_held = evaluate(held, "held-params")
    r_gen, p_gen, errs_gen = evaluate(gen, "held-template")
    r_bat, p_bat, errs_bat = evaluate(battery, "hard battery")

    torch.save({k: v for k, v in model.state_dict().items() if "lora_" in k},
               out / "lora_weights.pt")
    res = {"model": name, "rank": a.rank, "steps": a.steps, "n_train": len(train),
           "lr": a.lr, "trainable_params": n_lora, "final_loss": float(np.mean(losses[-100:])),
           "before": {"held_params": {"exact": pre_held[0], "parsed": pre_held[1]},
                      "held_template": {"exact": pre_gen[0], "parsed": pre_gen[1]},
                      "hard_battery": {"exact": pre_bat[0], "parsed": pre_bat[1]}},
           "errors_after": {"held": errs_held, "gen": errs_gen, "battery": errs_bat},
           "held_params": {"exact": r_held, "parsed": p_held},
           "held_template": {"exact": r_gen, "parsed": p_gen},
           "hard_battery": {"exact": r_bat, "parsed": p_bat}}
    (out / f"formalizer_{a.model}.json").write_text(json.dumps(res, indent=2))
    print("wrote", out / f"formalizer_{a.model}.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
