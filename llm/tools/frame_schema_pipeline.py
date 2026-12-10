#!/usr/bin/env python3
"""Typed schema vs direct expression: does naming the quantities fix formalization?

The pipeline's residual error is interpretation ("15% full", "largest", "8 L per 100 km"). This
tests whether an explicit binding schema reduces it:

  direct   {q}
           Write exactly one line of Python: print(<expression>)

  schema   {q}
           name the quantities, then answer = <expression of those names>
           (units live in the names: capacity_l, fraction_full, ...)

The schema output is executed the same way -- names are bound, then `answer` is evaluated -- so
both conditions are graded by execution, never by a stated answer.

Battery is written to be *hard for formalization*: percent base, unit-rate direction, selection
and scope, multi-step and reverse problems. Exact integer answers.

    python llm/tools/frame_schema_pipeline.py --model qwen25-7b-instruct
"""
from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import frame_steer_discover as fsd  # noqa: E402
import frame_capability_realization as fcr  # noqa: E402

REPO = HERE.parents[1]

BATTERY = [
    ("A tank holds 120 litres and is 15% full. How many litres are in it?", 18),
    ("A tank holds 120 litres and is 15% empty. How many litres are in it?", 102),
    ("A jacket costs 80 dollars. Its price is raised 25% and then reduced 20%. What is the final price in dollars?", 80),
    ("After a 20% rise a price is 120 dollars. What was the price before the rise, in dollars?", 100),
    ("A car uses 8 litres per 100 km. How many litres for 350 km?", 28),
    ("A car travels 350 km on 28 litres. How many litres per 100 km does it use?", 8),
    ("A machine makes 45 parts per minute. How many parts in 2 hours?", 5400),
    ("A machine makes 5400 parts in 2 hours. How many parts per minute?", 45),
    ("Three consecutive integers sum to 72. What is the largest?", 25),
    ("Three consecutive even integers sum to 72. What is the largest?", 26),
    ("A 200 litre tank leaks 5 litres per hour. How many litres remain after 8 hours?", 160),
    ("A 200 litre tank is 80% full and then loses 5 litres per hour for 8 hours. How many litres remain?", 120),
    ("If 5 workers build 5 walls in 5 days, how many walls do 50 workers build in 50 days?", 500),
    ("If 3 machines make 90 parts in 6 hours, how many parts do 5 machines make in 4 hours?", 100),
    ("A recipe for 4 people uses 300 g. How many grams for 10 people?", 750),
    ("A recipe for 6 people uses 450 g. How many grams for 4 people?", 300),
    ("What is 30% of 250?", 75),
    ("60 is 30% of what number?", 200),
    ("What is the average of 12, 18, 24 and 30?", 21),
    ("You read 288 pages in 12 days. How many pages per day?", 24),
]

DIRECT = "{q}\nWrite exactly one line of Python: print(<arithmetic expression>). No prose."
SCHEMA = ("Example:\ncapacity_l = 50\nfraction_full = 0.4\nanswer = capacity_l * fraction_full\n\n"
          "{q}\nWrite one line per quantity as `name = number` (put the unit in the name), "
          "then a final line `answer = <expression using those names>`.")

LINE = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.+?)\s*$")


ALLOWED_CALLS = {"int": int, "round": round, "float": float, "abs": abs}


def _ev2(node, env):
    if isinstance(node, ast.Call):
        if not (isinstance(node.func, ast.Name) and node.func.id in ALLOWED_CALLS):
            raise ValueError("disallowed call")
        return ALLOWED_CALLS[node.func.id](*[_ev2(x, env) for x in node.args])
    return fcr._ev(node, env)


def eval_env(expr: str, env: dict):
    """Evaluate with a name environment; only numeric casts are callable, no attributes."""
    tree = ast.parse(expr.strip(), mode="eval")
    for node in ast.walk(tree):
        if isinstance(node, (ast.Attribute, ast.Subscript, ast.Lambda)):
            raise ValueError("disallowed node")
        if isinstance(node, ast.Call) if False else isinstance(node, ast.Call):
            if not (isinstance(node.func, ast.Name) and node.func.id in ALLOWED_CALLS):
                raise ValueError("disallowed call")
    return _ev2(tree.body, env)


def read_schema(text: str, lenient: bool = False):
    """Parse `name = expr` lines, evaluate in order. Strict requires an `answer` binding;
    lenient falls back to the last assigned value (reported separately: a format failure is not a
    reasoning failure)."""
    env, answer, last = {}, None, None
    for line in text.splitlines():
        line = line.replace("`", "")
        if not line.strip() or line.strip().startswith("#"):
            continue
        m = LINE.match(line)
        if not m:
            continue
        name, rhs = m.group(1), m.group(2).strip().rstrip(",")
        if rhs.startswith("print("):
            continue
        try:
            val = eval_env(rhs, env)
        except Exception:
            continue
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            env[name] = val
        if name == "answer":
            answer = val
        else:
            last = val
    if answer is not None:
        return int(round(float(answer))), "answer"
    if lenient and last is not None:
        return int(round(float(last))), "last"
    return None, "none"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="qwen25-7b-instruct")
    ap.add_argument("--max-new", type=int, default=320)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(REPO / "target" / "schema-pipeline"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    name = fsd.REGISTRY.get(a.model, a.model)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList
    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).to(a.device).eval()

    class StopOn(StoppingCriteria):
        def __init__(self, plen, kind):
            self.plen, self.kind = plen, kind

        def __call__(self, ids, scores, **kw):
            return fcr._stop_rule(self.kind, tok.decode(ids[0, self.plen:], skip_special_tokens=True))

    def gen(prompt, kind):
        ids = tok(prompt, return_tensors="pt").input_ids.to(a.device)
        with torch.no_grad():
            o = model.generate(ids, max_new_tokens=a.max_new, do_sample=False,
                               stopping_criteria=StoppingCriteriaList([StopOn(ids.shape[1], kind)]),
                               pad_token_id=tok.eos_token_id)
        return tok.decode(o[0, ids.shape[1]:], skip_special_tokens=True).strip()

    rows = []
    for q, ans in BATTERY:
        d_txt = gen(DIRECT.format(q=q), "code")
        d_val, d_how = fcr.extract(d_txt, "code")
        s_txt = gen(SCHEMA.format(q=q), "none")
        s_val, s_how = read_schema(s_txt)
        s_len, _ = read_schema(s_txt, lenient=True)
        rows.append({"q": q, "ans": ans,
                     "direct_text": d_txt, "direct_val": d_val, "direct_how": d_how,
                     "direct_ok": d_val == ans,
                     "schema_text": s_txt, "schema_val": s_val, "schema_how": s_how,
                     "schema_ok": s_val == ans,
                     "schema_lenient_val": s_len, "schema_lenient_ok": s_len == ans})

    dd = float(np.mean([r["direct_ok"] for r in rows]))
    ss = float(np.mean([r["schema_ok"] for r in rows]))
    sl = float(np.mean([r["schema_lenient_ok"] for r in rows]))
    fmt = float(np.mean([r["schema_how"] == "answer" for r in rows]))
    both = sum(1 for r in rows if r["direct_ok"] and r["schema_ok"])
    only_s = sum(1 for r in rows if r["schema_ok"] and not r["direct_ok"])
    only_d = sum(1 for r in rows if r["direct_ok"] and not r["schema_ok"])
    neither = sum(1 for r in rows if not r["direct_ok"] and not r["schema_ok"])
    print(f"== schema vs direct :: {name} :: {len(rows)} hard formalization items ==", flush=True)
    print(f"   direct {dd:.2f}   schema {ss:.2f} (strict, format compliance {fmt:.2f})   "
          f"lenient {sl:.2f}   delta {ss - dd:+.2f}", flush=True)
    print(f"   paired: both {both} only-schema {only_s} only-direct {only_d} neither {neither}",
          flush=True)
    for r in rows:
        if not r["schema_ok"] or not r["direct_ok"]:
            print(f"     {'S' if r['schema_ok'] else '-'}{'D' if r['direct_ok'] else '-'} "
                  f"ans {r['ans']:>6} D={r['direct_val']} S={r['schema_val']} | {r['q'][:56]}",
                  flush=True)

    res = {"model": name, "n": len(rows), "direct": dd, "schema": ss, "schema_lenient": sl,
           "format_compliance": fmt,
           "paired": {"both": both, "only_schema": only_s, "only_direct": only_d,
                      "neither": neither}, "rows": rows}
    (out / f"schema_{a.model}.json").write_text(json.dumps(res, indent=2))
    print("wrote", out / f"schema_{a.model}.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
