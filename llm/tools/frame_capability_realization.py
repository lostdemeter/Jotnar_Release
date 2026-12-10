#!/usr/bin/env python3
"""Capability vs realization: how much of a "capability failure" is really an interface artifact?

ITEM is fixed (exact integer answer); only the REALIZATION of the answer varies:

    direct   - model must compute and emit a bare number (internal computation)
    cot      - model may think step by step first, then a final 'Answer: n' line
    json     - same computation, answer constrained to {"answer": n}
    latex    - same computation, answer constrained to $n$
    code     - model emits one line `print(<expr>)`; the HOST evaluates it (tool offload)

Fairness rules (learned the hard way; each rule is a guard against a measurement artifact):
  * every realization shares the SAME ceiling (768 tokens) and stops on its OWN rule: a bare
    number stops at the first newline, code stops after its print line, CoT runs to EOS. Without
    this, "direct" silently got a chain-of-thought budget (Qwen-7B cap-truncated 56% of items);
  * truncation is recorded, never scored as a wrong answer, and gates comparability;
  * each realization has one declared answer slot, parsed by its own rule;
  * for `code` only the code is executed. Any "Output:" block the model *claims* is ignored --
    the interpreter decides, otherwise we would grade the model's arithmetic twice;
  * a comparison is only gated when both sides truncate < 10%.

Gates, declared before the run (GATES):
  1. realization gate - paired (same-item) McNemar p < 0.05 AND gap >= 0.15 AND comparable.
  2. steering gate    - the realization direction applied to the direct prompt raises accuracy
                        by >= 0.15 and beats 2x the null.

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
GATES = {"min_gap": 0.15, "alpha_sig": 0.05, "steer_gap": 0.15,
         "null_factor": 2.0, "max_truncation": 0.10}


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
    "direct": ("{q}\nAnswer with only the number and nothing else:", "first", "line"),
    "cot": ("{q}\nThink step by step, then end with a single final line 'Answer: <number>'.", "answer_line", "none"),
    "json": ('{q}\nRespond only with JSON on one line: {{"answer": <number>}}', "json", "line"),
    # LaTeX is multi-line by construction ($$, \begin{align*}), so it gets no line stop: a
    # first-completed-line rule truncated it to "." and produced a 100% extraction failure.
    "latex": ("{q}\nGive only the answer in LaTeX math mode, e.g. $42$", "first", "none"),
    "code": ("{q}\nWrite exactly one line of Python: print(<arithmetic expression>). No prose.", "exec", "code"),
}


def _stop_rule(kind, text):
    """The realization's natural stop: a COMPLETED line (non-space content followed by a
    newline), so a leading newline from the chat template does not truncate the answer.
    `direct` means a bare number, so it stops at its first completed line; otherwise a model that
    ignores 'only the number' silently gets a chain-of-thought budget (Qwen-7B did: 56% of
    direct rows ran to the cap)."""
    if kind == "line":
        return bool(re.search(r"\S[^\n]*\n", text))
    if kind == "code":
        i = text.find("print(")
        if i < 0:
            return False
        return bool(re.search(r"\S[^\n]*\n", text[i:]))
    return False


# --------------------------- safe arithmetic interpreter -------------------------------------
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
    """Evaluate a small arithmetic block: numeric assignments, print(expr), bare expr.
    No names except locally assigned numerics, no calls except print, bounded Pow."""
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


# --------------------------- extraction: one declared slot per realization -------------------
def _ints(text: str):
    return [int(x.replace(",", "")) for x in re.findall(r"-?\d[\d,]*", text)]


def _code_only(text: str) -> str:
    """Keep the code, discard any claimed 'Output:' block or prose after the closing fence."""
    t = text.strip()
    if t.startswith("```"):
        t = re.sub(r"^```[a-zA-Z]*\n?", "", t)
    t = re.split(r"```", t)[0]          # stop at the closing fence (or the opening one if inline)
    t = re.split(r"\n\s*(?:Output|output|Result|result)\s*:?", t)[0]
    t = re.sub(r"f([\"'])\{([^{}]+)\}\1", r"(\2)", t)      # f"{x}" -> (x)
    return t.strip()


def _math_segments(t: str):
    segs = re.findall(r"\$\$(.+?)\$\$", t, re.S)
    segs += re.findall(r"(?<!\$)\$([^$]+?)\$(?!\$)", t, re.S)
    segs += re.findall(r"\\\[(.+?)\\\]", t, re.S)
    segs += re.findall(r"\\\((.+?)\\\)", t, re.S)
    return segs


def _latex_value(t: str):
    """Declared LaTeX slot: \\boxed{..} wins, else the last math segment that carries a number,
    else the first integer in the text. Returns (value, how)."""
    m = re.findall(r"\\boxed\{\s*([^{}]+?)\s*\}", t)
    if m:
        v = _ints(m[-1])
        if v:
            return v[-1], "boxed"
    for seg in reversed(_math_segments(t)):
        v = _ints(seg)
        if v:
            return v[-1], "math_tail"
    v = _ints(t.replace("$", " "))
    return (v[0], "fallback") if v else (None, "fail")


def extract(text: str, real: str):
    """Return (value, method). method: 'json'|'exec'|'first'|'answer_line'|'boxed'|'math_tail'
    |'fallback'|'fail'|'ambiguous'."""
    t = text.strip()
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
        v = _ints(t)
        return (v[0], "fallback") if v else (None, "fail")
    if real == "code":
        code = _code_only(t)
        prints = re.findall(r"print\s*\(", code, re.I)
        if len(prints) > 1:
            # the prompt asks for exactly one line; picking one of several prints would be
            # an arbitrary choice, so the row is excluded from accuracy, not scored.
            try:
                return int(round(float(safe_eval(code)))), "ambiguous"
            except Exception:
                pass
            m = re.findall(r"print\s*\(\s*(.+?)\s*\)", code, re.S | re.I)
            for cand in m:
                try:
                    return int(round(float(safe_eval(cand)))), "ambiguous"
                except Exception:
                    continue
            return None, "ambiguous"
        try:
            return int(round(float(safe_eval(code)))), "exec"
        except Exception:
            pass
        m = re.findall(r"print\s*\(\s*(.+?)\s*\)", code, re.S | re.I)
        if m:
            try:
                return int(round(float(safe_eval(m[-1])))), "exec"
            except Exception:
                pass
        return None, "fail"
    if real == "cot":
        parts = re.split(r"answer\s*:", t, flags=re.I)
        if len(parts) > 1:
            v = _ints(parts[-1])
            if v:
                return v[0], "answer_line"
        v = _ints(t)
        return (v[-1], "fallback") if v else (None, "fail")
    if real == "latex":
        return _latex_value(t)
    # direct: the answer is asserted first
    t = t.replace("$", " ")
    v = _ints(t)
    return (v[0], "first") if v else (None, "fail")


def _selftest() -> int:
    """Tables for the two things that decide every number in this battery: the answer slot and
    the natural stop. Run with --selftest; it needs no model."""
    ext = [("391", "direct", 391), ("The answer is 391.", "direct", 391),
           ('{"answer": 391}', "json", 391), ("$391$", "latex", 391),
           ("$$60 \\times 3 = \\boxed{180}$$", "latex", 180), ("$180\\text{ km}$", "latex", 180),
           ("print(17*23)", "code", 391),
           ("print(17*23)\n```\nOutput:\n```\n999\n```", "code", 391),
           ("answer = 76 * 54\nprint(answer)\n```\nOutput:\n```\n4150.4\n```", "code", 4104),
           ("Step 1: 34*29.\nAnswer: 986", "cot", 986)]
    stops = [("line", "$180$\n", "$180$\n"), ("line", "\n$180$\n", "\n$180$\n"),
             ("line", "391\n\nExplanation: ...", "391\n"),
             ("code", "```python\nprint(60 * 3)\n```", "```python\nprint(60 * 3)\n"),
             ("code", "print(17*23)", None),
             ("none", "$$\\n\\boxed{180}\\n$$", None)]
    bad = 0
    for txt, real, exp in ext:
        v, h = extract(txt, real)
        if v != exp:
            bad += 1
            print(f"  FAIL extract {real}: {txt!r} -> {v} ({h}), expected {exp}")
    for kind, target, exp in stops:
        got = next((target[:i] for i in range(1, len(target) + 1)
                    if _stop_rule(kind, target[:i])), None)
        if got != exp:
            bad += 1
            print(f"  FAIL stop {kind}: {target!r} -> {got!r}, expected {exp!r}")
    print(f"selftest: {len(ext) + len(stops) - bad}/{len(ext) + len(stops)} pass")
    return 0 if bad == 0 else 1


def parse_expr(txt: str) -> str:
    """Parse a `print(<expr>)` completion. Take the first line, drop one closing paren.

    Do NOT split on the first ')': the expression itself contains parentheses, and splitting there
    truncates it (150*100/(100+50)) -> 150*100/(100+50). That bug scored every parenthesised family
    at zero while the model was emitting the correct expression.
    """
    line = txt.strip().split("\n")[0].strip()
    line = re.sub(r"^print\s*\(\s*", "", line)
    # The model often writes `EXPR) prose...` on one line. Take the shortest prefix that ends at a
    # ')' AND parses; that handles both `120 / 1.5) ...` and `150*100/(100+50))`.
    for i, ch in enumerate(line):
        if ch == ")":
            cand = line[:i].strip()
            try:
                safe_eval(cand)
                return cand
            except Exception:
                pass
    cand = line.rstrip(";").strip()
    if cand.endswith(")"):
        cand = cand[:-1].strip()
    return cand


def mcnemar_exact(b: int, c: int) -> float:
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
    ap.add_argument("--max-new", type=int, default=768,
                    help="shared ceiling; each realization stops on its own rule")
    ap.add_argument("--limit", type=int, default=0, help="0 = full battery")
    ap.add_argument("--selftest", action="store_true",
                    help="run the extraction/stop-rule tables and exit (no model)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(REPO / "target" / "capability-realization"))
    a = ap.parse_args()
    if a.selftest:
        return _selftest()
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

    from transformers import StoppingCriteria, StoppingCriteriaList

    class StopOn(StoppingCriteria):
        def __init__(self, prompt_len, kind):
            self.prompt_len, self.kind = prompt_len, kind

        def __call__(self, input_ids, scores, **kw):
            txt = tok.decode(input_ids[0, self.prompt_len:], skip_special_tokens=True)
            return _stop_rule(self.kind, txt)

    def gen(prompt, vec=None, alpha=0.0, max_new=64, stop_kind="none"):
        ids = tok(prompt, return_tensors="pt").input_ids.to(a.device)
        crit = StoppingCriteriaList([StopOn(ids.shape[1], stop_kind)])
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
                                   stopping_criteria=crit, pad_token_id=tok.eos_token_id)
        finally:
            if handle is not None:
                handle.remove()
        n_new = int(o.shape[1] - ids.shape[1])
        # Length-based, token-id-agnostic: a model may stop on <|im_end|> while eos_token_id
        # points at <|endoftext|> (Qwen2.5 ships both), so comparing ids gives false truncations.
        truncated = n_new >= max_new
        return tok.decode(o[0, ids.shape[1]:], skip_special_tokens=True).strip(), truncated, n_new

    items = _items()
    if a.limit:
        items = items[: a.limit]

    res = {"model": name, "layer": L, "n_items": len(items), "max_new": a.max_new,
           "gates": GATES, "realizations": {}, "steer": {}, "items": items}
    print(f"== capability vs realization :: {name} L{L} :: {len(items)} items "
          f":: budget {a.max_new} ==", flush=True)

    per_item = {}
    for real, (tmpl, rule, stop_kind) in REALIZATIONS.items():
        rows = []
        for it in items:
            txt, trunc, nlen = gen(tmpl.format(q=it["q"]), max_new=a.max_new, stop_kind=stop_kind)
            val, how = extract(txt, real)
            rows.append({"q": it["q"], "ans": it["ans"], "kind": it["kind"], "out": txt[-600:],
                         "val": val, "how": how, "truncated": trunc, "gen_len": nlen,
                         "ok": (val == it["ans"])})
        scored = [r for r in rows if r["how"] != "ambiguous"]
        acc = float(np.mean([r["ok"] for r in scored])) if scored else 0.0
        answered = [r for r in scored if not r["truncated"]]
        acc_ans = float(np.mean([r["ok"] for r in answered])) if answered else 0.0
        trunc = float(np.mean([r["truncated"] for r in rows]))
        amb = float(np.mean([r["how"] == "ambiguous" for r in rows]))
        res["realizations"][real] = {
            "acc": acc, "acc_answered": acc_ans, "truncation": trunc, "ambiguous": amb,
            "extract_fail": float(np.mean([r["how"] == "fail" for r in rows])),
            "n_correct": int(sum(r["ok"] for r in scored)), "rows": rows}
        per_item[real] = [(r["ok"] if r["how"] != "ambiguous" else None) for r in rows]
        print(f"   {real:>6}: acc {acc:.2f} (answered {acc_ans:.2f})"
              f"  correct {sum(r['ok'] for r in rows)}/{len(rows)}"
              f"  trunc {trunc:.2f}  amb {amb:.2f}  extract-fail "
              f"{res['realizations'][real]['extract_fail']:.2f}", flush=True)

    # paired gates vs direct
    base = per_item["direct"]
    comparisons = {}
    for real in ["cot", "json", "latex", "code"]:
        cur = per_item[real]
        pairs = [(x, y) for x, y in zip(base, cur) if x is not None and y is not None]
        b = sum(1 for x, y in pairs if (not x) and y)
        c = sum(1 for x, y in pairs if x and (not y))
        p = mcnemar_exact(b, c)
        gap = res["realizations"][real]["acc"] - res["realizations"]["direct"]["acc"]
        comparable = all(res["realizations"][k][f] <= GATES["max_truncation"]
                         for k in (real, "direct") for f in ("truncation", "ambiguous"))
        eff = bool(comparable and gap >= GATES["min_gap"] and p < GATES["alpha_sig"] and b > c)
        comparisons[real] = {"improved": b, "worsened": c, "p": p, "gap": gap,
                             "comparable": bool(comparable), "realization_effect": eff}
        print(f"   direct->{real:>5}: +{b} -{c} gap {gap:+.2f} p={p:.4f}"
              f" comparable={comparable} -> "
              f"{'REAL EFFECT' if eff else ('not comparable' if not comparable else 'no')}", flush=True)
    res["comparisons"] = comparisons

    # direction gate: realization direction applied to the DIRECT prompt
    py_t = [f'{it["q"]}\nAnswer in Python code.\nAnswer:' for it in items]
    eng_t = [f'{it["q"]}\nAnswer in plain English.\nAnswer:' for it in items]
    Hp = last_hidden(py_t); He = last_hidden(eng_t)
    v_code = fsd.unit((Hp - He).mean(0))
    v_null = fsd.unit(np.random.default_rng(7).standard_normal(v_code.shape[0]))
    base_acc = res["realizations"]["direct"]["acc"]

    for alpha in [float(x) for x in a.alphas.split(",")]:
        row = {"alpha": alpha}
        for nm, vec, al in (("plus", v_code, +alpha), ("minus", v_code, -alpha), ("null", v_null, +alpha)):
            okv = []
            for it in items:
                txt, _, _ = gen(REALIZATIONS["direct"][0].format(q=it["q"]), vec=vec, alpha=al,
                                max_new=a.max_new, stop_kind="line")
                val, _ = extract(txt, "direct")
                okv.append(val == it["ans"])
            row[nm] = float(np.mean(okv))
        d_plus = row["plus"] - base_acc
        d_null = row["null"] - base_acc
        row["delta_plus"] = d_plus
        row["delta_null"] = d_null
        row["capability_lever"] = bool(d_plus >= GATES["steer_gap"]
                                       and d_plus > GATES["null_factor"] * abs(d_null))
        res["steer"][str(alpha)] = row
        print(f"   steer a={alpha}: +v {row['plus']:.2f} -v {row['minus']:.2f} null {row['null']:.2f}"
              f" | d+ {d_plus:+.2f} dnull {d_null:+.2f} ->"
              f" {'LEVER' if row['capability_lever'] else 'no lever'}", flush=True)

    acc = {k: v["acc"] for k, v in res["realizations"].items()}
    model_only = max(acc["direct"], acc["cot"], acc["json"], acc["latex"])
    best = max(model_only, acc["code"])
    res["decomposition"] = {
        "acc": acc,
        "format_only_gain": max(acc["json"], acc["latex"]) - acc["direct"],
        "compute_gain": acc["cot"] - acc["direct"],
        "tool_gain": acc["code"] - acc["direct"],
        "interface_tax_model_only": (model_only - acc["direct"]) / max(1e-9, model_only),
        "interface_tax_with_tool": (best - acc["direct"]) / max(1e-9, best),
        "kind_acc": {k: {kind: float(np.mean([r["ok"] for r in v["rows"]
                                              if r["kind"] == kind and r["how"] != "ambiguous"]))
                         for kind in ("easy", "hard", "word")}
                     for k, v in res["realizations"].items()},
    }
    print("   decomposition:", json.dumps({k: (round(v, 3) if isinstance(v, float) else v)
                                           for k, v in res["decomposition"].items()
                                           if k != "kind_acc"}), flush=True)
    for kind in ("easy", "hard", "word"):
        print(f"   {kind:>4} acc: " + " ".join(
            f"{k} {res['decomposition']['kind_acc'][k][kind]:.2f}" for k in REALIZATIONS), flush=True)

    (out / f"capreal_{a.model}.json").write_text(json.dumps(res, indent=2))
    print("wrote", out / f"capreal_{a.model}.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
