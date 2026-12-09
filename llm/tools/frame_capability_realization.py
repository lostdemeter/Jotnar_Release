#!/usr/bin/env python3
"""Capability vs realization: how much of a "capability failure" is really an interface artifact?

We hold the ITEMS fixed (exact numeric answers) and vary only the REALIZATION of the answer:

    direct   - model must compute and emit a bare number (internal computation)
    cot      - model may think step by step first (test-time compute)
    json     - same computation, answer constrained to {"answer": n}
    latex    - same computation, answer constrained to $n$
    code     - model must emit Python that prints the answer; an interpreter evaluates it
               (tool offload: the model expresses the computation, the host runs it)

Grading is exact: integer equality against the known answer. Extraction failures are counted
separately from wrong answers, because "did not follow the format" is not "got it wrong".

Two gates are declared BEFORE the run (see GATES) and can say no:

  1. realization gate  - a realization changes capability iff the paired (same-item) McNemar
                         exact test is p < 0.05 AND the accuracy gap is >= 0.15.
  2. steering gate     - a realization DIRECTION is a capability lever iff applying it to the
                         direct prompt raises accuracy by >= 0.15, above 2x the null.

The decomposition then separates three sources of apparent capability:
    format-only  = max(json/latex/direct) - direct      (pure realization)
    compute      = cot - direct                          (test-time compute)
    tool         = code - direct                         (offload to an interpreter)

    python llm/tools/frame_capability_realization.py --model qwen25-7b-instruct
"""
from __future__ import annotations

import argparse
import ast
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import frame_steer_discover as fsd  # noqa: E402

REPO = HERE.parents[1]

# --- pre-declared gates (fixed before any run; do not tune after seeing results) -------------
GATES = {"min_gap": 0.15, "alpha_sig": 0.05, "steer_gap": 0.15, "null_factor": 2.0}

# --- item battery: exact integer answers, easy -> hard, so the floor is visible --------------
def _items():
    easy = [(17, 23), (34, 29), (48, 12), (76, 54), (23, 91), (62, 38), (14, 87), (95, 26)]
    hard = [(487, 613), (739, 248), (826, 357), (593, 716)]
    word = [
        ("A train travels 60 km/h for 3 hours. How far does it go, in km?", 180),
        ("A shirt costs 24 dollars and is discounted 25%. What is the price in dollars?", 18),
        ("A rectangle is 13 by 7. What is its area?", 91),
        ("A tank holds 120 litres and is 15% full. How many litres are in it?", 18),
        ("If 5 workers build 5 walls in 5 days, how many walls do 50 workers build in 50 days?", 500),
        ("A book has 288 pages; you read 12 pages a day. How many days to finish?", 24),
    ]
    out = []
    for a, b in easy:
        out.append({"q": f"What is {a} * {b}?", "ans": a * b, "kind": "easy"})
    for a, b in hard:
        out.append({"q": f"What is {a} * {b}?", "ans": a * b, "kind": "hard"})
    for q, ans in word:
        out.append({"q": q, "ans": ans, "kind": "word"})
    return out

REALIZATIONS = {
    "direct": ("{q}\nAnswer:", 16),
    "cot": ("{q}\nThink step by step, then finish with a line 'Answer: <number>'.", 200),
    "json": ('{q}\nRespond only with JSON on one line: {{"answer": <number>}}', 48),
    "latex": ("{q}\nGive only the answer in LaTeX math mode, e.g. $42$", 32),
    "code": ("{q}\nWrite Python code that computes and prints the answer. Code:\n```python", 96),
}

_BINOPS = {ast.Add: lambda l, r: l + r, ast.Sub: lambda l, r: l - r,
           ast.Mult: lambda l, r: l * r, ast.Div: lambda l, r: l / r,
           ast.FloorDiv: lambda l, r: l // r, ast.Mod: lambda l, r: l % r}


def _ev(node, env):
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError("non-numeric constant")
        return node.value
    if isinstance(node, ast.Name):
        if node.id in env:
            return env[node.id]
        raise ValueError("unknown name")
    if isinstance(node, ast.UnaryOp):
        v = _ev(node.operand, env)
        return -v if isinstance(node.op, ast.USub) else +v
    if isinstance(node, ast.BinOp):
        l, r = _ev(node.left, env), _ev(node.right, env)
        if isinstance(node.op, ast.Pow):
            if abs(r) > 12:
                raise ValueError("pow too large")
            return l ** r
        fn = _BINOPS.get(type(node.op))
        if fn is None:
            raise ValueError("unsupported operator")
        return fn(l, r)
    raise ValueError("unsupported node")


def safe_eval(block: str):
    """Evaluate a small arithmetic code block: numeric assignments, print(expr), bare expr.

    No names except locally assigned numerics, no calls except print, bounded Pow.
    """
    env: dict = {}
    try:
        return _ev(ast.parse(block.strip(), mode="eval").body, env)
    except Exception:
        pass
    out = None
    for st in ast.parse(block.strip()).body:
        if isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name):
            env[st.targets[0].id] = _ev(st.value, env)
        elif isinstance(st, ast.Expr) and isinstance(st.value, ast.Call) \
                and getattr(st.value.func, "id", None) == "print":
            if not st.value.args:
                raise ValueError("empty print")
            out = _ev(st.value.args[0], env)
        elif isinstance(st, ast.Expr):
            out = _ev(st.value, env)
        else:
            raise ValueError("unsupported statement")
    if out is None:
        raise ValueError("no value produced")
    return out


def _last_int(text: str):
    nums = re.findall(r"-?\d[\d,]*", text.replace("\\,", "").replace("{,}", ","))
    if not nums:
        return None
    try:
        return int(nums[-1].replace(",", ""))
    except ValueError:
        return None


def extract(text: str, real: str):
    """Return (value, method). method: 'json' | 'print' | 'expr' | 'int' | 'fail'."""
    t = text.strip()
    t = re.sub(r"^```[a-zA-Z]*\n?", "", t)
    t = re.sub(r"\n?```$", "", t).strip()
    if real == "json":
        m = re.search(r"\{.*\}", t, re.S)
        if m:
            try:
                d = json.loads(m.group(0))
                for k in ("answer", "Answer", "result", "value"):
                    if k in d:
                        return int(round(float(d[k]))), "json"
            except Exception:
                pass
        v = _last_int(t)
        return (v, "int") if v is not None else (None, "fail")
    if real == "code":
        norm = re.sub(r"""f(["'])\{([^{}]+)\}\1""", r"(\2)", t)   # f"{x}" -> (x)
        try:
            return int(round(float(safe_eval(norm)))), "print"
        except Exception:
            pass
        m = re.findall(r"print\s*\(\s*(.+?)\s*\)", t, re.S | re.I)
        cand = m[-1] if m else None
        if cand is None:
            lines = [ln.strip() for ln in t.splitlines() if ln.strip()]
            cand = lines[-1].rstrip(",") if lines else None
        if cand:
            try:
                return int(round(float(safe_eval(cand)))), "print"
            except Exception:
                pass
        v = _last_int(t)
        return (v, "int") if v is not None else (None, "fail")
    if real == "latex":
        t = t.replace("$", " ").replace("\\(", " ").replace("\\)", " ")
        v = _last_int(t)
        return (v, "int") if v is not None else (None, "fail")
    v = _last_int(t)
    return (v, "int") if v is not None else (None, "fail")


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact binomial test on discordant pairs (b vs c)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2.0 ** n)
    return min(1.0, 2.0 * tail)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="qwen25-7b-instruct")
    ap.add_argument("--layer-frac", type=float, default=0.6)
    ap.add_argument("--alphas", default="0.5,1.0")
    ap.add_argument("--limit", type=int, default=0, help="0 = full battery")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(REPO / "target" / "capability-realization"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    name = fsd.REGISTRY.get(a.model, a.model)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).to(a.device).eval()
    Ls = fsd.get_layers(model); nl = len(Ls)
    L = max(1, min(nl - 1, int(round(a.layer_frac * nl))))
    with torch.no_grad():
        probe = torch.tensor([tok("Answer:")["input_ids"]], device=a.device)
        mean_norm = float(model(probe, output_hidden_states=True).hidden_states[L].float()[0, -1].norm())

    def last_hidden(texts):
        H = np.zeros((len(texts), model.config.hidden_size))
        with torch.no_grad():
            for i, t in enumerate(texts):
                enc = tok([t], return_tensors="pt", truncation=True, max_length=256).to(a.device)
                H[i] = model(**enc, output_hidden_states=True).hidden_states[L][0, -1].float().cpu().numpy()
        return H

    def gen(prompt, vec=None, alpha=0.0, max_new=32):
        ids = tok(prompt, return_tensors="pt").input_ids.to(a.device)
        handle = None
        if vec is not None and alpha != 0.0:
            tv = torch.tensor(vec, dtype=torch.bfloat16, device=a.device)

            def hook(module, inp, output):
                def add(h):
                    h = h.clone(); d = (alpha * mean_norm) * tv
                    if h.ndim == 3:
                        h[:, -1, :] = h[:, -1, :] + d[None, :]
                    else:
                        h[-1, :] = h[-1, :] + d
                    return h
                return (add(output[0]),) + tuple(output[1:]) if isinstance(output, tuple) else add(output)
            handle = Ls[L - 1].register_forward_hook(hook)
        try:
            with torch.no_grad():
                o = model.generate(ids, max_new_tokens=max_new, do_sample=False,
                                   pad_token_id=tok.eos_token_id)
        finally:
            if handle is not None:
                handle.remove()
        return tok.decode(o[0, ids.shape[1]:], skip_special_tokens=True).strip()

    items = _items()
    if a.limit:
        items = items[: a.limit]

    res = {"model": name, "layer": L, "n_items": len(items), "gates": GATES,
           "realizations": {}, "steer": {}, "items": items}

    print(f"== capability vs realization :: {name} L{L} :: {len(items)} items ==", flush=True)
    per_item = {}
    for real, (tmpl, max_new) in REALIZATIONS.items():
        rows = []
        for it in items:
            txt = gen(tmpl.format(q=it["q"]), max_new=max_new)
            val, how = extract(txt, real)
            ok = (val == it["ans"])
            rows.append({"q": it["q"], "ans": it["ans"], "kind": it["kind"],
                         "out": txt[-400:], "val": val, "how": how, "ok": ok})
        acc = float(np.mean([r["ok"] for r in rows]))
        fails = float(np.mean([r["how"] == "fail" for r in rows]))
        res["realizations"][real] = {"acc": acc, "extract_fail": fails,
                                     "n_correct": int(sum(r["ok"] for r in rows)),
                                     "rows": rows}
        per_item[real] = [r["ok"] for r in rows]
        print(f"   {real:>6}: acc {acc:.2f}  correct {sum(r['ok'] for r in rows)}/{len(rows)}"
              f"  extract-fail {fails:.2f}", flush=True)

    # paired gates against direct (same items, so McNemar is the right test)
    base = per_item["direct"]
    comparisons = {}
    for real in ["cot", "json", "latex", "code"]:
        cur = per_item[real]
        b = sum(1 for x, y in zip(base, cur) if (not x) and y)   # direct wrong -> real right
        c = sum(1 for x, y in zip(base, cur) if x and (not y))   # direct right -> real wrong
        p = mcnemar_exact(b, c)
        gap = res["realizations"][real]["acc"] - res["realizations"]["direct"]["acc"]
        real_effect = (gap >= GATES["min_gap"] and p < GATES["alpha_sig"] and b > c)
        comparisons[real] = {"improved": b, "worsened": c, "p": p, "gap": gap,
                             "realization_effect": bool(real_effect)}
        print(f"   direct->{real:>5}: +{b} -{c} gap {gap:+.2f} p={p:.4f}"
              f" -> {'REAL EFFECT' if real_effect else 'no'}", flush=True)
    res["comparisons"] = comparisons

    # direction gate: does applying the realization direction to the DIRECT prompt change accuracy?
    py_t  = [f'{it["q"]}\nAnswer in Python code.\nAnswer:' for it in items]
    eng_t = [f'{it["q"]}\nAnswer in plain English.\nAnswer:' for it in items]
    Hp = last_hidden(py_t); He = last_hidden(eng_t)
    v_code = fsd.unit((Hp - He).mean(0))
    v_null = fsd.unit(np.random.default_rng(7).standard_normal(v_code.shape[0]))

    for alpha in [float(x) for x in a.alphas.split(",")]:
        row = {"alpha": alpha}
        for nm, vec, al in (("plus", v_code, +alpha), ("minus", v_code, -alpha), ("null", v_null, +alpha)):
            okv = []
            for it in items:
                txt = gen(REALIZATIONS["direct"][0].format(q=it["q"]), vec=vec, alpha=al,
                          max_new=REALIZATIONS["direct"][1])
                val, _ = extract(txt, "direct")
                okv.append(val == it["ans"])
            row[nm] = float(np.mean(okv))
        d_plus = row["plus"] - res["realizations"]["direct"]["acc"]
        d_null = row["null"] - res["realizations"]["direct"]["acc"]
        row["delta_plus"] = d_plus
        row["delta_null"] = d_null
        row["capability_lever"] = bool(d_plus >= GATES["steer_gap"]
                                       and d_plus > GATES["null_factor"] * abs(d_null))
        res["steer"][str(alpha)] = row
        print(f"   steer a={alpha}: +v {row['plus']:.2f} -v {row['minus']:.2f} null {row['null']:.2f}"
              f" | d+ {d_plus:+.2f} dnull {d_null:+.2f} ->"
              f" {'LEVER' if row['capability_lever'] else 'no lever'}", flush=True)

    # decomposition of apparent capability
    acc = {k: v["acc"] for k, v in res["realizations"].items()}
    fmt = max(acc["json"], acc["latex"])
    res["decomposition"] = {
        "acc": acc,
        "format_only_gain": fmt - acc["direct"],
        "compute_gain": acc["cot"] - acc["direct"],
        "tool_gain": acc["code"] - acc["direct"],
        "interface_tax": (max(acc.values()) - acc["direct"]) / max(1e-9, max(acc.values())),
        "hard_floor": {k: float(np.mean([r["ok"] for r in v["rows"] if r["kind"] == "hard"]))
                       for k, v in res["realizations"].items()},
    }
    print("   decomposition:", json.dumps({k: (round(v, 3) if isinstance(v, float) else v)
                                           for k, v in res["decomposition"].items()
                                           if k != "hard_floor"}), flush=True)
    print("   hard-item floor:", {k: round(v, 2) for k, v in res["decomposition"]["hard_floor"].items()},
          flush=True)

    (out / f"capreal_{a.model}.json").write_text(json.dumps(res, indent=2))
    print("wrote", out / f"capreal_{a.model}.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
