#!/usr/bin/env python3
"""Experiment A: code-form benchmark.

For each small code/data task, ask the model for the program in three forms:
  oneline -- "one line of Python"
  lines   -- a JSON array of lines, one statement per line
  repair  -- oneline, and if it fails syntax, one repair attempt as lines

Every result is parsed, syntax-checked with ast.parse, run in the bubblewrap
sandbox, and checked against the task's expected output.
"""
import argparse
import json
import os
import re
import shutil
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from agent_protocol import call_tool  # noqa
from precision_probe import SNAP, install, pos_ids, restore  # noqa

ROOT = "/tmp/opencode/jobs/code_form"


def _mean_check(ws):
    t = open(os.path.join(ws, "summary.txt"), errors="replace").read()
    return bool(re.search(r"mean\s*[:=]\s*6(?:\.0+)?", t))


def _filter_check(ws):
    import csv
    rows = list(csv.DictReader(open(os.path.join(ws, "filtered.csv"))))
    return sorted(int(r["y"]) for r in rows) == [9, 16]


def _group_check(ws):
    t = open(os.path.join(ws, "group.txt"), errors="replace").read().lower()
    return ("a" in t and "2" in t and "b" in t and "4" in t)


def _count_check(ws):
    t = open(os.path.join(ws, "count.txt"), errors="replace").read()
    return bool(re.search(r"3", t))


def _upper_check(ws):
    t = open(os.path.join(ws, "output.txt"), errors="replace").read()
    return "HELLO WORLD" in t


def _words_check(ws):
    t = open(os.path.join(ws, "words.txt"), errors="replace").read()
    return bool(re.search(r"3", t))


def _sum_check(ws):
    t = open(os.path.join(ws, "sum.txt"), errors="replace").read()
    return bool(re.search(r"15", t))


def _copy_check(ws):
    t = open(os.path.join(ws, "b.txt"), errors="replace").read()
    return t.strip() == "abc"


def _detail(ws, name):
    p = os.path.join(ws, name)
    if not os.path.exists(p):
        return f"{name}: missing"
    try:
        t = open(p, errors="replace").read()
    except Exception:
        return f"{name}: unreadable"
    return f"{name}: {t[:200]!r}"


TASKS = [
    dict(name="csv_mean",
         prompt="Read data.csv (header x,y) and compute the mean of column y. "
                "Write summary.txt containing exactly 'mean: <value>'.",
         files={"data.csv": "x,y\n0,0\n1,1\n2,4\n3,9\n4,16\n"},
         template=dict(name="csv_mean",
                       args={"path": "data.csv", "column": "y",
                             "out": "summary.txt"}),
         check=_mean_check, detail=lambda ws: _detail(ws, "summary.txt")),
    dict(name="csv_filter",
         prompt="Read data.csv (header x,y). Write filtered.csv with the same "
                "header and only rows where y > 4.",
         files={"data.csv": "x,y\n0,0\n1,1\n2,4\n3,9\n4,16\n"},
         check=_filter_check, detail=lambda ws: _detail(ws, "filtered.csv")),
    dict(name="csv_group",
         prompt="Read data.csv (header category,value). Write group.txt with "
                "one line per category, '<category>: <mean value>'.",
         files={"data.csv": "category,value\na,1\na,3\nb,2\nb,6\n"},
         template=dict(name="csv_group_mean",
                       args={"path": "data.csv", "group_by": "category",
                             "column": "value", "out": "group.txt"}),
         check=_group_check, detail=lambda ws: _detail(ws, "group.txt")),
    dict(name="json_count",
         prompt="Read data.json (a JSON list). Write count.txt containing "
                "'count: <number of items>'.",
         files={"data.json": "[10, 20, 30]\n"},
         check=_count_check, detail=lambda ws: _detail(ws, "count.txt")),
    dict(name="text_upper",
         prompt="Read input.txt and write output.txt with the text uppercased.",
         files={"input.txt": "hello world\n"},
         check=_upper_check, detail=lambda ws: _detail(ws, "output.txt")),
    dict(name="word_count",
         prompt="Read input.txt and write words.txt containing "
                "'words: <word count>'.",
         files={"input.txt": "one two three\n"},
         check=_words_check, detail=lambda ws: _detail(ws, "words.txt")),
    dict(name="sum_numbers",
         prompt="Read numbers.txt (one integer per line). Write sum.txt "
                "containing 'sum: <total>'.",
         files={"numbers.txt": "1\n2\n3\n4\n5\n"},
         check=_sum_check, detail=lambda ws: _detail(ws, "sum.txt")),
    dict(name="copy_rename",
         prompt="Read a.txt and write b.txt with the same contents.",
         files={"a.txt": "abc\n"},
         check=_copy_check, detail=lambda ws: _detail(ws, "b.txt")),
]


def generate(model, W, bias, tok, prompt, n):
    enc = tok(prompt, return_tensors="pt")
    ids = enc["input_ids"].cuda()
    mask = torch.ones_like(ids)
    toks = []
    with torch.inference_mode():
        out = model.model(ids, attention_mask=mask,
                          position_ids=pos_ids(mask), use_cache=True)
        past, h = out.past_key_values, out.last_hidden_state[:, -1]
        for k in range(n):
            lg = h.float() @ W.T
            if bias is not None:
                lg = lg + bias
            nxt = int(lg.argmax(dim=-1)[0])
            toks.append(nxt)
            if k == n - 1:
                break
            t = torch.tensor([[nxt]], device="cuda")
            ids = torch.cat([ids, t], dim=1)
            mask = torch.cat([mask, torch.ones(1, 1, dtype=mask.dtype,
                                              device=mask.device)], dim=1)
            pos = (mask.sum(-1, keepdim=True) - 1)
            out = model.model(t, attention_mask=mask, position_ids=pos,
                              past_key_values=past, use_cache=True)
            past, h = out.past_key_values, out.last_hidden_state[:, -1]
    return tok.decode(toks, skip_special_tokens=True), len(toks)


def clean_code(text):
    t = text.strip()
    if "```" in t:
        parts = t.split("```")
        if len(parts) >= 3:
            block = parts[1]
            if "\n" in block:
                block = block.split("\n", 1)[1]
            t = block
    return t.strip()


def parse_lines(text):
    t = clean_code(text)
    i, j = t.find("["), t.rfind("]")
    if i < 0 or j < i:
        raise ValueError("no JSON array")
    arr = json.loads(t[i:j + 1])
    if not isinstance(arr, list) or not all(isinstance(x, str) for x in arr):
        raise ValueError("array of strings required")
    return "\n".join(arr)


def run_program(ws, code):
    with open(os.path.join(ws, "script.py"), "w") as f:
        f.write(code)
    os.environ["QWEN_WORKSPACE"] = ws
    os.environ["QWEN_PLOT_DIR"] = os.path.join(ws, "plots")
    os.environ["QWEN_SANDBOX"] = "bwrap"
    r = call_tool("workspace_run", {"file": "script.py", "timeout_s": 15})
    return r


def setup_workspace(task, form):
    ws = os.path.join(ROOT, task["name"], form)
    shutil.rmtree(ws, ignore_errors=True)
    os.makedirs(ws, exist_ok=True)
    for name, content in task["files"].items():
        with open(os.path.join(ws, name), "w") as f:
            f.write(content)
    return ws


def base_prompt(task, form):
    head = ("You are a Python coding assistant. Work in the current directory. "
            "Use only the standard library.\n\n"
            f"TASK: {task['prompt']}\n"
            f"INPUT FILES: {', '.join(task['files'])}\n\n")
    if form == "oneline":
        return head + ("Respond with ONLY a single-line Python program. "
                       "No markdown fences, no explanation.\n")
    return head + ("Respond with ONLY a JSON array of strings, where each "
                   "string is one line of the program. Use one statement per "
                   "line and no markdown fences.\n")


def evaluate(task, form, code, tokens, elapsed, parse_error=None):
    ws = os.path.join(ROOT, task["name"], form)
    if parse_error is not None:
        r = {"ok": False, "syntax_error": True, "error": parse_error}
    else:
        r = run_program(ws, code)
    syntax_ok = (not r.get("syntax_error")) and parse_error is None
    runs_ok = bool(r.get("ok"))
    try:
        task_ok = bool(task["check"](ws))
    except Exception:
        task_ok = False
    return dict(task=task["name"], form=form,
                parse_ok=parse_error is None, parse_error=parse_error,
                single_line=("\n" not in code.strip()),
                syntax_ok=syntax_ok, runs_ok=runs_ok, task_ok=task_ok,
                tokens=tokens, elapsed=round(elapsed, 2),
                code=code, error=r.get("error") or r.get("hint"),
                stderr=(r.get("stderr") or "")[-600:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="")
    ap.add_argument("--n-oneline", type=int, default=192)
    ap.add_argument("--n-lines", type=int, default=320)
    ap.add_argument("--out", default=os.path.join(ROOT, "results.json"))
    a = ap.parse_args()
    tasks = TASKS
    if a.tasks:
        names = set(a.tasks.split(","))
        tasks = [t for t in tasks if t["name"] in names]

    tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        SNAP, dtype=torch.float16, device_map="cuda", local_files_only=True)
    model.eval()
    W = model.lm_head.weight.detach().float()
    bias = (model.lm_head.bias.detach().float()
            if model.lm_head.bias is not None else None)
    saved = install(model, "fp32_resid")
    results = []
    try:
        for task in tasks:
            # oneline
            ws = setup_workspace(task, "oneline")
            t0 = time.time()
            text, nt = generate(model, W, bias, tok,
                                base_prompt(task, "oneline"), a.n_oneline)
            code = clean_code(text)
            oneline_res = evaluate(task, "oneline", code, nt,
                                   time.time() - t0)
            results.append(oneline_res)

            # lines
            ws = setup_workspace(task, "lines")
            t0 = time.time()
            text, nt = generate(model, W, bias, tok,
                                base_prompt(task, "lines"), a.n_lines)
            parse_err = None
            try:
                code_lines = parse_lines(text)
            except Exception as e:
                code_lines = ""
                parse_err = str(e)
            results.append(evaluate(task, "lines", code_lines, nt,
                                    time.time() - t0, parse_err))

            # template (where one exists)
            if task.get("template"):
                ws = setup_workspace(task, "template")
                os.environ["QWEN_WORKSPACE"] = ws
                os.environ["QWEN_PLOT_DIR"] = os.path.join(ws, "plots")
                os.environ["QWEN_SANDBOX"] = "bwrap"
                t0 = time.time()
                tr = call_tool("template_run",
                               {"name": task["template"]["name"],
                                "args": task["template"]["args"]})
                try:
                    tok_ok = bool(task["check"](ws))
                except Exception:
                    tok_ok = False
                results.append(dict(task=task["name"], form="template",
                                    parse_ok=True,
                                    syntax_ok=bool(tr.get("ok")),
                                    runs_ok=bool(tr.get("ok")),
                                    task_ok=tok_ok, single_line=False,
                                    tokens=0,
                                    elapsed=round(time.time() - t0, 2),
                                    code="", error=tr.get("error"),
                                    stderr=(tr.get("stderr") or "")[-600:]))

            # repair any oneline task/runtime failure with a multi-line script
            if not oneline_res["task_ok"]:
                ws = setup_workspace(task, "repair")
                err = (oneline_res.get("error")
                       or (oneline_res.get("stderr") or "")[-700:]
                       or "task check failed")
                repair_prompt = (
                    "You are a Python coding assistant. Work in the current "
                    "directory. Use only the standard library.\n\n"
                    f"TASK: {task['prompt']}\n"
                    f"INPUT FILES: {', '.join(task['files'])}\n\n"
                    "PREVIOUS PROGRAM:\n"
                    f"{oneline_res.get('code', '')}\n\n"
                    "ERROR:\n"
                    f"{err}\n\n"
                    "Write a corrected multi-line Python program. Use only "
                    "the standard library. Respond with ONLY the code, no "
                    "markdown fences.\n")
                t0 = time.time()
                text, nt = generate(model, W, bias, tok, repair_prompt,
                                    a.n_lines)
                results.append(evaluate(task, "repair", clean_code(text), nt,
                                        time.time() - t0))
            else:
                results.append(dict(task=task["name"], form="repair",
                                    skipped=True))
    finally:
        restore(saved)

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(results, open(a.out, "w"), indent=1)
    print(f"{'task':16} {'form':8} {'parse':5} {'syntax':6} {'runs':5} "
          f"{'task':5} {'1line':5} {'tok':>4}")
    for r in results:
        if r.get("skipped"):
            print(f"{r['task']:16} {'repair':8} {'-':5} {'-':6} {'-':5} "
                  f"{'-':5} {'-':5} {'-':>4}  (no oneline failure)")
            continue
        print(f"{r['task']:16} {r['form']:8} "
              f"{str(r['parse_ok']):5} {str(r['syntax_ok']):6} "
              f"{str(r['runs_ok']):5} {str(r['task_ok']):5} "
              f"{str(r['single_line']):5} {r['tokens']:4d}")
    print("\naggregate:")
    for form in ("oneline", "lines", "template", "repair"):
        rs = [r for r in results if r["form"] == form and not r.get("skipped")]
        if not rs:
            continue
        n = len(rs)
        print(f"  {form:8} n={n:2d} "
              f"syntax={sum(r['syntax_ok'] for r in rs)}/{n} "
              f"runs={sum(r['runs_ok'] for r in rs)}/{n} "
              f"task={sum(r['task_ok'] for r in rs)}/{n} "
              f"avg_tok={sum(r['tokens'] for r in rs)/n:.0f}")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
