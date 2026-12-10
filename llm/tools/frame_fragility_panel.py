#!/usr/bin/env python3
"""Fragility panel: is a shape's fragility under fine-tuning predictable from its structure?

Method: train ONE adapter on a fixed base S (12 families from 4 shapes that are NOT in the panel),
then measure every panel shape before and after. The drop is that shape's fragility.

    fragility(shape) = base_acc - trained_acc

Structural features are computed from the expression AST: operator counts, division, nesting depth,
whether division is by a sum (inverse), literal count. Then:

    python llm/tools/frame_fragility_panel.py --seed 0
    python llm/tools/frame_fragility_panel.py --summary --dir target/fragility

If fragility tracks division / inverse structure, it becomes a design rule: "protect inverse shapes".

    python llm/tools/frame_fragility_panel.py --seed 0
"""
from __future__ import annotations

import argparse
import ast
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
W, H = 15, 20


# ------------------------------- extra shapes (not in sm.SHAPES) -----------------------------
def _avg(r, w):
    xs = [r.randrange(2, 60, 2) for _ in range(4)]
    if sum(xs) % 4:
        return _avg(r, w)
    return w.format(a=xs[0], b=xs[1], c=xs[2], d=xs[3]), f"({xs[0]}+{xs[1]}+{xs[2]}+{xs[3]})/4"


def _perim(r, w):
    a, b = r.randint(3, 40), r.randint(3, 40)
    return w.format(a=a, b=b), f"2*({a}+{b})"


def _pack(r, w):
    per, boxes = r.randint(3, 20), r.randint(2, 12)
    return w.format(total=per * boxes, per=per), f"{per*boxes}/{per}"


def _change(r, w):
    paid, cost = r.randint(20, 100), r.randint(1, 19)
    return w.format(paid=paid, cost=cost), f"{paid}-{cost}"


def _wage(r, w):
    h, rate = r.randint(3, 40), r.choice([12, 15, 18, 20, 25, 30])
    return w.format(h=h, rate=rate), f"{h}*{rate}"


def _frac(r, w):
    a, b = r.choice([(1, 2), (1, 3), (2, 3), (3, 4), (2, 5)])
    n = r.choice([60, 90, 120, 150, 180, 240, 300, 360])
    if n * a % b:
        return _frac(r, w)
    return w.format(a=a, b=b, n=n), f"{n}*{a}/{b}"


def _rev_disc(r, w):
    n, p = r.choice([80, 90, 120, 150, 180, 240, 300]), r.choice([10, 20, 25, 50])
    if n * 100 % (100 - p):
        return _rev_disc(r, w)
    return w.format(n=n, p=p), f"{n}*100/(100-{p})"


EXTRA = {
    "avg": (_avg, ["What is the average of {a}, {b}, {c} and {d}?"]),
    "perim": (_perim, ["What is the perimeter of a {a} by {b} rectangle?"]),
    "pack": (_pack, ["{total} items are packed {per} per box. How many boxes are used?",
                     "{total} apples are put {per} per crate. How many crates?",
                     "{total} seats are arranged {per} per row. How many rows?"]),
    "change": (_change, ["You pay {paid} dollars for an item costing {cost}. How much change, in dollars?",
                         "A {paid} dollar note buys a {cost} dollar item. How much is left, in dollars?",
                         "You hand over {paid} dollars for a {cost} dollar purchase. What is the change?"]),
    "wage": (_wage, ["You work {h} hours at {rate} dollars per hour. How much do you earn, in dollars?",
                     "A job pays {rate} dollars an hour for {h} hours. What is the total pay?",
                     "{h} hours of work at {rate} dollars per hour. What is the pay in dollars?"]),
    "frac": (_frac, ["What is {a}/{b} of {n}?", "How many is {a}/{b} of {n}?", "Find {a}/{b} of {n}."]),
    "rev_disc": (_rev_disc, ["A price fell {p}% to {n} dollars. What was the price before the fall?",
                             "After a {p}% discount a price is {n} dollars. What was it before?",
                             "A population fell {p}% to {n}. What was it before the fall?"]),
}

ALL = dict(sm.SHAPES)
ALL.update(EXTRA)

# 10 panel shapes (one wording each) and 4 base shapes (3 wordings each = 12 families)
PANEL = [("pct", 0), ("rev", 0), ("rev_disc", 0), ("unit", 0), ("ratio", 0), ("diffprod", 0),
         ("triple", 0), ("mid", 0), ("pctfee", 0), ("avg", 0), ("perim", 0)]
BASE_SHAPES = ["pack", "change", "wage", "frac"]


def make_family(shape, idx):
    fn, wordings = ALL[shape]
    w = wordings[idx].replace("TARGET_A ", "")

    def fam(r):
        for _ in range(100):
            q, e = fn(r, w)
            try:
                v = int(round(float(fcr.safe_eval(e))))
            except Exception:
                continue
            return q, e
        raise RuntimeError(shape)

    return fam


def build(fams, n, seed):
    r = random.Random(seed)
    out = []
    while len(out) < n:
        q, e = r.choice(fams)(r)
        try:
            v = int(round(float(fcr.safe_eval(e))))
        except Exception:
            continue
        out.append((q, e, v))
    return out


def features(expr: str) -> dict:
    tree = ast.parse(expr, mode="eval")
    ops = [n for n in ast.walk(tree) if isinstance(n, ast.BinOp)]
    n_div = sum(isinstance(n.op, (ast.Div, ast.FloorDiv)) for n in ops)
    n_mul = sum(isinstance(n.op, ast.Mult) for n in ops)
    n_add = sum(isinstance(n.op, (ast.Add, ast.Sub)) for n in ops)
    lits = sum(1 for n in ast.walk(tree) if isinstance(n, ast.Constant))
    # inverse: a division whose denominator contains a +/-
    inv = 0
    for n in ops:
        if isinstance(n.op, (ast.Div, ast.FloorDiv)):
            if any(isinstance(x, ast.BinOp) and isinstance(x.op, (ast.Add, ast.Sub))
                   for x in ast.walk(n.right)):
                inv += 1

    def depth(node):
        if isinstance(node, ast.BinOp):
            return 1 + max(depth(node.left), depth(node.right))
        if isinstance(node, ast.UnaryOp):
            return 1 + depth(node.operand)
        return 0

    return {"n_ops": len(ops), "n_div": n_div, "n_mul": n_mul, "n_add": n_add,
            "inverse": inv, "n_literals": lits, "depth": depth(tree.body),
            "has_paren": any(isinstance(x, ast.BinOp) for n in ops for x in (n.left, n.right))}


def summary(d):
    files = sorted(Path(d).glob("fragility_s*.json"))
    if not files:
        raise SystemExit(f"no fragility_s*.json under {d}")
    data = [json.loads(f.read_text()) for f in files]
    shapes = list(data[0]["panel"].keys())
    print(f"{'shape':<10} {'base':>6} {'trained':>8} {'fragility':>10}   features")
    rows = []
    for s in shapes:
        b = np.mean([x["panel"][s]["base"] for x in data])
        t = np.mean([x["panel"][s]["trained"] for x in data])
        f = b - t
        ft = data[0]["panel"][s]["features"]
        rows.append((s, b, t, f, ft))
        rel = f / max(1e-9, b)
        print(f"{s:<10} {b:>6.2f} {t:>8.2f} {f:>10.2f}  rel {rel:>5.2f}  "
              + " ".join(f"{k}={v}" for k, v in ft.items() if k != "has_paren"))
    # Spearman correlations vs fragility
    frag = np.array([r[3] for r in rows])
    print("\ninverse vs rest (fragility relative to base):")
    inv = [r for r in rows if r[4]["inverse"] > 0]
    oth = [r for r in rows if r[4]["inverse"] == 0]
    for lbl, grp in (("inverse", inv), ("other", oth)):
        if grp:
            rel = np.mean([r[3] / max(1e-9, r[1]) for r in grp])
            print(f"   {lbl:<8} n={len(grp):<2} mean rel-fragility {rel:+.2f}")

    print("\nSpearman(feature, fragility):")
    for k in rows[0][4]:
        x = np.array([r[4][k] for r in rows], dtype=float)
        if x.std() == 0:
            print(f"   {k:<12} constant")
            continue
        rx = np.argsort(np.argsort(x)); ry = np.argsort(np.argsort(frag))
        rho = float(np.corrcoef(rx, ry)[0, 1])
        print(f"   {k:<12} rho {rho:+.2f}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="qwen25-1.5b-instruct")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-train", type=int, default=2400)
    ap.add_argument("--n-eval", type=int, default=40)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--max-len", type=int, default=96)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--dir", default=str(REPO / "target" / "fragility"))
    ap.add_argument("--out", default=str(REPO / "target" / "fragility"))
    a = ap.parse_args()
    if a.summary:
        return summary(a.dir)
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

    S = [make_family(s, i) for s in BASE_SHAPES for i in range(3)]
    train = build(S, a.n_train, 11)
    panel_sets = {s: build([make_family(s, i)], a.n_eval, 100 + k) for k, (s, i) in enumerate(PANEL)}
    feat = {}
    for s, i in PANEL:
        q, e = make_family(s, i)(random.Random(7))
        feat[s] = features(e)

    def predict(q, max_new=32):
        ids = tok(sm.make_prompt(q), return_tensors="pt").input_ids.to(a.device)
        with torch.no_grad():
            o = model.generate(ids, max_new_tokens=max_new, do_sample=False,
                               pad_token_id=tok.eos_token_id)
        txt = tok.decode(o[0, ids.shape[1]:], skip_special_tokens=True)
        try:
            return int(round(float(fcr.safe_eval(fcr.parse_expr(txt)))))
        except Exception:
            return None

    def acc(items):
        return sum(1 for q, e, v in items if predict(q) == v) / len(items)

    base = {s: acc(v) for s, v in panel_sets.items()}
    print("base: " + "  ".join(f"{s}:{base[s]:.2f}" for s in base), flush=True)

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
    trained = {s: acc(v) for s, v in panel_sets.items()}
    print("trained: " + "  ".join(f"{s}:{trained[s]:.2f}" for s in trained), flush=True)
    print("fragility: " + "  ".join(f"{s}:{base[s]-trained[s]:+.2f}" for s in base), flush=True)

    res = {"model": name, "seed": a.seed, "steps": a.steps, "n_train": len(train),
           "final_loss": float(np.mean(losses[-20:])),
           "panel": {s: {"base": base[s], "trained": trained[s],
                         "fragility": base[s] - trained[s], "features": feat[s]} for s in base}}
    (out / f"fragility_s{a.seed}.json").write_text(json.dumps(res, indent=2))
    print("wrote", out / f"fragility_s{a.seed}.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
