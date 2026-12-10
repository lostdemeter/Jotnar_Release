#!/usr/bin/env python3
"""The pipeline: LLM formalizes, exact kernel computes, gate on the value.

This is the architecture the measurements point to, measured as a product rather than argued:

    natural language  --(LLM)-->  expression  --(exact kernel)-->  value

Every stage is scored separately, so the error cannot hide:

  * parse rate            did an expression come out at all
  * pipeline accuracy     the executed value equals the true value
  * direct accuracy       the model's own stated number (the naive baseline)
  * formalization cost    pipeline minus the kernel (the kernel is exact, so this is the residual)

Grading is by *execution*, never by the model's stated answer. That distinction is not academic:
in the diagnostic pass the 7B wrote `print(487 * 613)` and claimed 297031.

    python llm/tools/frame_math_pipeline.py --model qwen25-7b-instruct
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import frame_steer_discover as fsd  # noqa: E402
import frame_capability_realization as fcr  # noqa: E402

REPO = HERE.parents[1]

# word problems with integer answers; the expression is NOT given (formalization is the test)
PROBLEMS = [
    ("A train travels 60 km/h for 3 hours. How far does it go, in km?", 180),
    ("A shirt costs 24 dollars and is discounted 25%. What is the price in dollars?", 18),
    ("A rectangle is 13 by 7. What is its area?", 91),
    ("A tank holds 120 litres and is 15% full. How many litres are in it?", 18),
    ("If 5 workers build 5 walls in 5 days, how many walls do 50 workers build in 50 days?", 500),
    ("A book has 288 pages; you read 12 pages a day. How many days to finish?", 24),
    ("A car uses 8 litres per 100 km. How many litres for 350 km?", 28),
    ("What is three quarters of 240?", 180),
    ("A price of 100 dollars rises 20% and then falls 10%. What is the new price?", 108),
    ("What is a 15% tip on an 80 dollar bill, in dollars?", 12),
    ("What is the perimeter of a 12 by 9 rectangle?", 42),
    ("How many items are in 7 boxes of 24?", 168),
    ("What is half of three eighths of 960?", 180),
    ("A 200 litre tank leaks 5 litres per hour for 8 hours. How many litres remain?", 160),
    ("What is (12 + 8) times 7?", 140),
    ("What is the average of 12, 18 and 24?", 18),
    ("What is 250 increased by 12 percent?", 280),
    ("Three consecutive integers sum to 72. What is the largest?", 25),
    ("A recipe for 4 people uses 300 g. How many grams for 10 people?", 750),
    ("What is two fifths of 350?", 140),
]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="qwen25-7b-instruct")
    ap.add_argument("--layer-frac", type=float, default=0.6)
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(REPO / "target" / "math-pipeline"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    name = fsd.REGISTRY.get(a.model, a.model)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList
    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).to(a.device).eval()
    Ls = fsd.get_layers(model); nl = len(Ls)
    L = max(1, min(nl - 1, int(round(a.layer_frac * nl))))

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

    code_t = "{q}\nWrite exactly one line of Python: print(<arithmetic expression>). No prose."
    dir_t = "{q}\nAnswer with only the number and nothing else:"

    rows = []
    for q, ans in PROBLEMS:
        t_code = gen(code_t.format(q=q), "code", a.max_new)
        expr_val, how = fcr.extract(t_code, "code")
        t_dir = gen(dir_t.format(q=q), "line", 24)
        dir_val, _ = fcr.extract(t_dir, "direct")
        rows.append({"q": q, "ans": ans, "code_text": t_code, "code_val": expr_val,
                     "code_how": how, "code_ok": expr_val == ans,
                     "direct_text": t_dir, "direct_val": dir_val, "direct_ok": dir_val == ans})

    parsed = [r for r in rows if r["code_how"] in ("exec", "ambiguous")]
    pipe = float(np.mean([r["code_ok"] for r in rows]))
    direct = float(np.mean([r["direct_ok"] for r in rows]))
    parse_rate = len(parsed) / len(rows)
    cond = float(np.mean([r["code_ok"] for r in parsed])) if parsed else 0.0
    print(f"== math pipeline :: {name} :: {len(rows)} word problems ==", flush=True)
    print(f"   parse rate {parse_rate:.2f}   pipeline acc {pipe:.2f}   (given parsed {cond:.2f})",
          flush=True)
    print(f"   direct acc {direct:.2f}   delta {pipe - direct:+.2f}", flush=True)
    print("   kernel error: 0 by construction (exact integer evaluation of the emitted expression)",
          flush=True)

    # paired view
    both = sum(1 for r in rows if r["code_ok"] and r["direct_ok"])
    only_c = sum(1 for r in rows if r["code_ok"] and not r["direct_ok"])
    only_d = sum(1 for r in rows if not r["code_ok"] and r["direct_ok"])
    neither = sum(1 for r in rows if not r["code_ok"] and not r["direct_ok"])
    print(f"   paired: both {both} only-pipeline {only_c} only-direct {only_d} neither {neither}",
          flush=True)
    for r in rows:
        if not r["code_ok"]:
            print(f"     MISS {r['ans']:>6} got {r['code_val']} | {r['code_text'][:70]!r}", flush=True)

    res = {"model": name, "n": len(rows), "parse_rate": parse_rate, "pipeline": pipe,
           "pipeline_given_parsed": cond, "direct": direct,
           "paired": {"both": both, "only_pipeline": only_c, "only_direct": only_d,
                      "neither": neither},
           "rows": rows}
    (out / f"pipeline_{a.model}.json").write_text(json.dumps(res, indent=2))
    print("wrote", out / f"pipeline_{a.model}.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
