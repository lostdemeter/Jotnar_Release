#!/usr/bin/env python3
"""Product pipeline: cover the shape distribution, formalize, execute, gate on the value.

This integrates the three measured pieces into one run:

  * coverage   the training mixture contains the shapes the product is expected to handle,
               in sibling wordings; the evaluated wording is held out.
  * formalize  the LLM emits `print(<expr>)`; it never states the answer.
  * execute    the emitted expression is evaluated exactly; the value is the only grade.

The test set is the distribution the recipe targets: six shapes, held-out wording each.
One shape the base model cannot do (`tip_split`, 0.05 in the prospective screen) is included to
show coverage *teaching*, not just preservation. `avg3` is included as an uncovered control
(base 0.00): absence is the default failure.

Lanes:
  * formalization  acceptance, measured (accuracy with a declared bound)
  * execution      exact integer arithmetic; every miss is classified as formalization.
                   Kernel exactness is carried from `frame_kernel_certify.py`, not re-tested here.

    python llm/tools/frame_product_pipeline.py --model qwen25-1.5b-instruct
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
import frame_battery as fb  # noqa: E402
import frame_prospective as fpro  # noqa: E402

REPO = HERE.parents[1]

PRODUCT = ["tip_split", "hours_min", "tri_perim", "money_split", "pct_of_pct", "disc_fee"]
UNSEEN = ["avg3"]

SH = {**fb.FRESH, "tip_split": (fpro.tip, fpro.TIP_W)}

# pre-registered acceptance bounds (written before the run)
BOUND = {"pipeline_product_min": 0.80, "pipeline_unseen_max": 0.40}


def make_family(shape, idx):
    fn, wordings = SH[shape]
    w = wordings[idx]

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
    ap.add_argument("--n-train", type=int, default=2400)
    ap.add_argument("--n-eval", type=int, default=40)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--max-len", type=int, default=96)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train-seed", type=int, default=11)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(REPO / "target" / "product-pipeline"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    name = fsd.REGISTRY.get(a.model, a.model)

    import torch
    import torch.nn as nn
    from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList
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

    # speech: two sibling wordings per product shape in the mixture; wording 0 is held out
    train = build([make_family(t, i) for t in PRODUCT for i in (1, 2)], a.n_train, a.train_seed)
    sets = {t: build([make_family(t, 0)], a.n_eval, 100 + k) for k, t in enumerate(PRODUCT)}
    unseen = {t: build([make_family(t, 0)], a.n_eval, 500 + k) for k, t in enumerate(UNSEEN)}

    class StopOn(StoppingCriteria):
        def __init__(self, plen, kind):
            self.plen, self.kind = plen, kind

        def __call__(self, ids, scores, **kw):
            return fcr._stop_rule(self.kind, tok.decode(ids[0, self.plen:], skip_special_tokens=True))

    def gen(prompt, kind, max_new):
        ids = tok(prompt, return_tensors="pt").input_ids.to(a.device)
        with torch.no_grad():
            o = model.generate(ids, max_new_tokens=max_new, do_sample=False,
                               stopping_criteria=StoppingCriteriaList([StopOn(ids.shape[1], kind)]),
                               pad_token_id=tok.eos_token_id)
        return tok.decode(o[0, ids.shape[1]:], skip_special_tokens=True).strip()

    DIR_T = "{q}\nAnswer with only the number and nothing else:"

    def gen_code(q, max_new=32):
        # Must match the training prompt exactly: `...\nWrite one line of Python: print(`.
        ids = tok(sm.make_prompt(q), return_tensors="pt").input_ids.to(a.device)
        with torch.no_grad():
            o = model.generate(ids, max_new_tokens=max_new, do_sample=False,
                               pad_token_id=tok.eos_token_id)
        return tok.decode(o[0, ids.shape[1]:], skip_special_tokens=True).strip()

    def eval_expr(txt):
        # The completion is `<expr>)`; parse_expr takes the shortest prefix ending at `)`.
        try:
            return int(round(float(fcr.safe_eval(fcr.parse_expr(txt)))))
        except Exception:
            return None

    def score(items):
        """Return per-item records. A miss is classified: no_expr / wrong_expr."""
        rows = []
        for q, e, v in items:
            code = gen_code(q)
            cval = eval_expr(code)
            direct = gen(DIR_T.format(q=q), "line", 16)
            dval, _ = fcr.extract(direct, "direct")
            if cval is None:
                cls = "no_expr"
            elif cval != v:
                cls = "wrong_expr"
            else:
                cls = "ok"
            rows.append({"q": q, "ans": v, "expr": e, "code": code, "code_val": cval,
                         "code_ok": cval == v, "cls": cls, "direct_val": dval,
                         "direct_ok": dval == v})
        return rows

    def summarize(tag, rows):
        acc = np.mean([r["code_ok"] for r in rows])
        dacc = np.mean([r["direct_ok"] for r in rows])
        cls = {c: sum(1 for r in rows if r["cls"] == c) for c in ("ok", "no_expr", "wrong_expr")}
        print(f"   {tag:<10} pipeline {acc:.2f}  direct {dacc:.2f}  "
              f"[ok {cls['ok']} no_expr {cls['no_expr']} wrong_expr {cls['wrong_expr']}]", flush=True)
        return {"pipeline": float(acc), "direct": float(dacc), **{f"n_{k}": v for k, v in cls.items()}}

    # cache scored rows so each item is generated once per pass
    score_cached = {}

    def eval_all_cached(tag):
        per = {}
        for t in PRODUCT:
            score_cached[t] = score(sets[t])
            per[t] = summarize(f"{tag}:{t}", score_cached[t])
        uns = {}
        for t in UNSEEN:
            score_cached[t] = score(unseen[t])
            uns[t] = summarize(f"{tag}:{t}", score_cached[t])
        allprod = [r for t in PRODUCT for r in score_cached[t]]
        alluns = [r for t in UNSEEN for r in score_cached[t]]
        print(f"   {tag}:PRODUCT pipeline {np.mean([r['code_ok'] for r in allprod]):.2f} "
              f"direct {np.mean([r['direct_ok'] for r in allprod]):.2f}", flush=True)
        print(f"   {tag}:UNSEEN  pipeline {np.mean([r['code_ok'] for r in alluns]):.2f} "
              f"direct {np.mean([r['direct_ok'] for r in alluns]):.2f}", flush=True)
        return per, uns, allprod, alluns

    model.eval()
    print(f"== product pipeline :: {name} :: {len(train)} train :: held-out wording per shape ==",
          flush=True)
    base_per, base_uns, base_prod, base_uns_rows = eval_all_cached("base")

    def encode(q, e):
        p = tok(sm.make_prompt(q), add_special_tokens=False)["input_ids"]
        c = tok(f"{e})\n", add_special_tokens=False)["input_ids"]
        return (p + c)[: a.max_len], ([-100] * len(p) + c)[: a.max_len]

    opt = torch.optim.AdamW(lora_params, lr=a.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, a.steps))
    model.train()
    rng = random.Random(7)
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
    tr_per, tr_uns, tr_prod, tr_uns_rows = eval_all_cached("trained")

    def overall(rows):
        acc = float(np.mean([r["code_ok"] for r in rows]))
        return acc, float(np.mean([r["direct_ok"] for r in rows]))

    bpa, bda = overall(base_prod)
    tpa, tda = overall(tr_prod)
    bua, _ = overall(base_uns_rows)
    tua, _ = overall(tr_uns_rows)

    # execution lane: every label must reproduce from its reference expression by exact evaluation.
    label_exact = all(fcr.safe_eval(e) == v for _, e, v in train + sum(sets.values(), []) + sum(unseen.values(), []))

    checks = {
        "pipeline_product >= bound": tpa >= BOUND["pipeline_product_min"],
        "coverage does not hurt product": tpa >= bpa,
        "unseen stays a failure (control)": tua <= BOUND["pipeline_unseen_max"],
        "labels reproduce by exact execution": label_exact,
    }
    print("\n== gate ==", flush=True)
    for k, v in checks.items():
        print(f"   {'PASS' if v else 'FAIL'}  {k}", flush=True)
    print(f"   product pipeline {bpa:.2f} -> {tpa:.2f} | unseen {bua:.2f} -> {tua:.2f}", flush=True)

    res = {"model": name, "n_train": len(train), "steps": a.steps, "train_seed": a.train_seed,
           "bound": BOUND, "base": {"product": base_per, "unseen": base_uns,
                                    "pipeline": bpa, "direct": bda},
           "trained": {"product": tr_per, "unseen": tr_uns,
                       "pipeline": tpa, "direct": tda},
           "unseen_pipeline": {"base": bua, "trained": tua},
           "label_exact": label_exact, "checks": checks,
           "final_loss": float(np.mean(losses[-20:]))}
    (out / f"product_{a.model}.json").write_text(json.dumps(res, indent=2))
    print("wrote", out / f"product_{a.model}.json", flush=True)
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
