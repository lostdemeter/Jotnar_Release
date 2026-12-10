#!/usr/bin/env python3
"""Shape mixture: is transfer caused by SHAPE coverage, or by breadth / mixture noise?

Controlled 2-arm design. For a held-out target wording:

    S  = 15 families from shapes unrelated to the target or the control (fixed within the pair)
    A  = S + 3 SIBLINGS of the target shape      (same expression, different wording)
    B  = S + 3 families of a CONTROL shape       (different expression, different wording)

A and B have the same family count, example count and steps; they differ only in whether the
target's expression shape is present. Evaluation on four sets:

    target   the held-out wording (never trained)      -> the effect of interest
    sibling  a trained wording of the target shape     -> did A learn the shape at all
    control  a trained wording of the control shape    -> did B learn what it was given
    seen     training-set wordings, fresh numbers      -> sanity

If A > B on `target`, shape coverage is causal. If A == B, the variable is wording, not shape.

    python llm/tools/frame_shape_mixture.py --target s2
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


def _int_ok(expr):
    try:
        return int(round(float(fcr.safe_eval(expr))))
    except Exception:
        return None


# ------------------------------- shapes and wordings -----------------------------------------
def _pct(r, w):
    n, p = r.choice([40, 60, 80, 100, 120, 200, 240]), r.choice([5, 10, 15, 20, 25, 50])
    if n * p % 100:
        return _pct(r, w)
    return w.format(n=n, p=p), f"{n}*(100+{p})/100"


def _rev(r, w):
    n, p = r.choice([110, 120, 125, 150, 200, 240, 400]), r.choice([10, 20, 25, 50])
    if n * 100 % (100 + p):
        return _rev(r, w)
    return w.format(n=n, p=p), f"{n}*100/(100+{p})"


def _unit(r, w):
    l, d = r.choice([4, 5, 6, 8, 10, 12]), r.choice([50, 100, 150, 200, 250, 300, 350, 400])
    if l * d % 100:
        return _unit(r, w)
    return w.format(l=l, d=d), f"{l}*{d}/100"


def _ratio(r, w):
    a, b, c = r.randint(2, 6), r.randint(2, 8), r.randint(2, 6)
    a2, c2 = r.randint(4, 20), r.randint(2, 15)
    if (a2 * c2 * b) % (a * c):
        return _ratio(r, w)
    return w.format(a=a, b=b, c=c, a2=a2, c2=c2), f"{a2}*{c2}*{b}/({a}*{c})"


def _diffprod(r, w):
    a, b = r.randint(10, 40), r.randint(10, 40)
    c, d = r.randint(2, 9), r.randint(2, 9)
    return w.format(a=a, b=b, c=c, d=d), f"{a}*{b}-{c}*{d}"


def _triple(r, w):
    a, b, c = r.randint(2, 12), r.randint(2, 12), r.randint(2, 12)
    return w.format(a=a, b=b, c=c), f"{a}*{b}*{c}"


def _mid(r, w):
    s, d = r.randint(20, 120), r.choice([2, 4, 6, 8, 10, 20])
    if (s + d) % 2:
        return _mid(r, w)
    return w.format(s=s, d=d), f"({s}+{d})/2"


def _pctfee(r, w):
    n, p = r.choice([40, 60, 80, 100, 120, 200]), r.choice([5, 10, 15, 25])
    f = r.choice([5, 10, 15, 20])
    if n * p % 100:
        return _pctfee(r, w)
    return w.format(n=n, p=p, f=f), f"{n}*(100+{p})/100+{f}"


SHAPES = {
    "pct": (_pct, [
        "A price of {n} dollars rises by {p}%. What is the new price in dollars?",
        "A {n} dollar bill has {p}% tax added. What is the total in dollars?",
        "A {n} kg shipment gains {p}% in packaging. What is the total weight in kg?",
    ]),
    "rev": (_rev, [
        "After a {p}% rise a price is {n} dollars. What was the price before the rise?",
        "A salary rose {p}% to {n} dollars. What was the salary before the rise?",
        "TARGET_A population grew {p}% to {n}. What was the population before the growth?",
    ]),
    "unit": (_unit, [
        "A car uses {l} litres per 100 km. How many litres for {d} km?",
        "A machine uses {l} units per 100 items. How many units for {d} items?",
        "A mix uses {l} g per 100 g. How many grams in {d} g of mix?",
    ]),
    "ratio": (_ratio, [
        "If {a} workers build {b} walls in {c} days, how many walls do {a2} workers build in {c2} days?",
        "If {a} machines make {b} parts in {c} hours, how many parts do {a2} machines make in {c2} hours?",
        "If {a} typists type {b} pages in {c} days, how many pages do {a2} typists type in {c2} days?",
    ]),
    "diffprod": (_diffprod, [
        "A {a} by {b} sheet has a {c} by {d} corner removed. What is the remaining area?",
        "A {a} by {b} room has a {c} by {d} rug. What area is uncovered?",
        "TARGET_A {a} by {b} wall has a {c} by {d} window. What area is left to paint?",
    ]),
    "triple": (_triple, [
        "A box is {a} by {b} by {c}. What is its volume?",
        "A crate stack is {a} long, {b} wide and {c} high in unit cubes. How many cubes fit?",
        "A prism is {a} by {b} by {c}. What is its volume?",
    ]),
    "mid": (_mid, [
        "Two numbers sum to {s} and differ by {d}. What is the larger number?",
        "The ages of two people add to {s} and differ by {d}. What is the older age?",
        "Two prices total {s} and differ by {d}. What is the higher price?",
    ]),
    "pctfee": (_pctfee, [
        "A bill of {n} dollars has {p}% tax and a {f} dollar fee. What is the total in dollars?",
        "A price of {n} dollars has a {p}% markup and {f} dollars shipping. What is the total?",
        "A cost of {n} dollars has a {p}% surcharge and {f} dollars handling. What is the total?",
    ]),
}

# target shape -> (target wording index, control shape)
TARGETS = {"s2": ("rev", 2, "triple"), "s5": ("diffprod", 2, "mid")}

W, H = 15, 20


def make_family(shape, idx):
    fn, wordings = SHAPES[shape][0], SHAPES[shape][1]
    w = wordings[idx].replace("TARGET_A ", "")

    def fam(r):
        for _ in range(100):
            q, e = fn(r, w)
            if _int_ok(e) is not None:
                return q, e
        raise RuntimeError("cannot sample " + shape)

    return fam


def build(fams, n, seed):
    r = random.Random(seed)
    out = []
    while len(out) < n:
        q, e = r.choice(fams)(r)
        v = _int_ok(e)
        if v is not None:
            out.append((q, e, v))
    return out


def make_prompt(q):
    return f"{q}\nWrite one line of Python: print("


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="qwen25-1.5b-instruct")
    ap.add_argument("--target", default="s2", choices=list(TARGETS))
    ap.add_argument("--arm", default="A", choices=["A", "B", "base"])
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
                    help="data sampler seed; this is the real variance source")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(REPO / "target" / "shape-mixture"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    name = fsd.REGISTRY.get(a.model, a.model)

    tshape, tword, cshape = TARGETS[a.target]
    others = [s for s in SHAPES if s not in (tshape, cshape)]
    base_shapes = others[:5]                      # 15 families, fixed within the pair
    S = [make_family(s, i) for s in base_shapes for i in range(3)]
    # exactly 2 in each arm so A and B are family-count matched (3 wordings, one is the target)
    TS = [make_family(tshape, i) for i in range(3) if i != tword]
    CS = [make_family(cshape, i) for i in range(2)]
    TARGET = make_family(tshape, tword)

    fams = S + (TS if a.arm == "A" else CS) if a.arm != "base" else S + TS
    print(f"target {a.target} (shape {tshape}, wording {tword}) | arm {a.arm} | "
          f"base {len(S)} + {len(fams) - len(S)} = {len(fams)} families", flush=True)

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
    target_set = build([TARGET], a.n_eval, 21)
    sibling_set = build([TS[0]], a.n_eval, 31)
    control_set = build([CS[0]], a.n_eval, 41)
    seen_set = build(S, a.n_eval, 51)

    def predict(q, max_new=32):
        ids = tok(make_prompt(q), return_tensors="pt").input_ids.to(a.device)
        with torch.no_grad():
            o = model.generate(ids, max_new_tokens=max_new, do_sample=False,
                               pad_token_id=tok.eos_token_id)
        txt = tok.decode(o[0, ids.shape[1]:], skip_special_tokens=True)
        expr = fcr.parse_expr(txt)
        return _int_ok(expr)

    def nll(items):
        """Teacher-forced mean NLL per token of the CORRECT completion. Deterministic."""
        vals = []
        for q, e, v in items:
            p = tok(make_prompt(q), add_special_tokens=False)["input_ids"]
            c = tok(f"{e})\n", add_special_tokens=False)["input_ids"]
            ids = torch.tensor([p + c], device=a.device)
            with torch.no_grad():
                lg = model(ids).logits[:, :-1].float()
            tgt = ids[:, 1:]
            lp = torch.log_softmax(lg, -1).gather(-1, tgt[..., None]).squeeze(-1)
            vals.append(-float(lp[0, len(p) - 1:len(p) - 1 + len(c)].mean()))
        return float(np.mean(vals))

    def acc(items, keep=4):
        ok, ex = 0, []
        for q, e, v in items:
            got = predict(q)
            ok += int(got == v)
            if got != v and len(ex) < keep:
                ex.append({"q": q[:80], "want": v, "got": got})
        return ok / len(items), ex

    def report(tag):
        (t, te), (sb, sbe), (c, ce), (sn, sne) = (acc(target_set), acc(sibling_set),
                                                  acc(control_set), acc(seen_set))
        nl_t, nl_s = nll(target_set), nll(sibling_set)
        r = {"target": t, "sibling": sb, "control": c, "seen": sn,
             "nll_target": nl_t, "nll_sibling": nl_s,
             "ex_target": te, "ex_sibling": sbe}
        print(f"   {tag:<6} target {t:.2f} | sibling {sb:.2f} | control {c:.2f} | seen {sn:.2f}"
              f" | nll_target {nl_t:.2f} nll_sibling {nl_s:.2f}", flush=True)
        for x in te[:3]:
            print(f"      target miss: want {x['want']} got {x['got']} | {x['q']!r}", flush=True)
        return r

    if a.arm == "base":
        r = report("base")
        res = {"model": name, "target_id": a.target, "arm": "base", **r}
        (out / f"shape_{a.target}_base_s{a.seed}.json").write_text(json.dumps(res, indent=2))
        print("wrote", out / f"shape_{a.target}_base_s{a.seed}.json", flush=True)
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
    r = report(a.arm)
    res = {"model": name, "target_id": a.target, "arm": a.arm, "shape": tshape,
           "control_shape": cshape, "families": len(fams), "n_train": len(train),
           "steps": a.steps, "seed": a.seed, "train_seed": a.train_seed,
           "final_loss": float(np.mean(losses[-20:])), **r}
    tag = f"shape_{a.target}_{a.arm}_s{a.seed}_t{a.train_seed}.json"
    (out / tag).write_text(json.dumps(res, indent=2))
    print("wrote", out / tag, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
