#!/usr/bin/env python3
"""Experiment A3: planner runtime repair.

Uses the planner JSON envelope with `code_lines`. If a task fails (syntax,
runtime, or output check), the error and the previous program are fed back for
up to `--attempts` total attempts. Measures first-pass vs final success.
"""
import argparse
import json
import os
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from agent_protocol import call_tool  # noqa
from code_form_bench import TASKS, generate, setup_workspace  # noqa
from planner_serialization_bench import (env_for, parse_obj,  # noqa
                                         prompt_for, tool_args)
from precision_probe import SNAP, install, restore  # noqa


def run_call(ws, obj):
    args, err = tool_args(obj, "workspace_run", ["code_lines"])
    if args is None:
        return {"ok": False, "error": err}, None
    lines = args.get("code_lines")
    if not (isinstance(lines, list) and all(isinstance(x, str) for x in lines)):
        return {"ok": False, "error": "code_lines must be an array of strings"}, None
    env_for(ws)
    return call_tool("workspace_run", {"code_lines": lines}), lines


def repair_prompt(task, prev_lines, error):
    code = "\n".join(prev_lines)
    return (
        "You are the planner in a bounded agent loop.\n"
        f"GOAL: {task['prompt']}\n"
        f"INPUT FILES: {', '.join(task['files'])}\n"
        "Work in the current directory.\n"
        "Use ONLY the Python standard library. The sandbox has no pandas, "
        "numpy, or third-party packages.\n\n"
        "PREVIOUS PROGRAM:\n"
        f"{code}\n\n"
        "IT FAILED:\n"
        f"{error}\n\n"
        "Write a corrected program. Check indentation, grouping logic, and the "
        "exact output file. Respond with EXACTLY ONE JSON object and nothing "
        "else:\n"
        '{"action":"tool","tool":{"name":"workspace_run",'
        '"arguments":{"code_lines":["line 1","line 2"]}}}\n'
        "One statement per line. No markdown fences, no explanation.\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="")
    ap.add_argument("--attempts", type=int, default=3)
    ap.add_argument("--n", type=int, default=448)
    ap.add_argument("--out", default="/tmp/opencode/jobs/planner_repair/results.json")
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
            attempts = []
            prev_lines = []
            error = ""
            for attempt in range(a.attempts):
                ws = setup_workspace(task, f"repair{attempt}")
                prompt = (prompt_for(task, "code_lines") if attempt == 0
                          else repair_prompt(task, prev_lines, error))
                t0 = time.time()
                text, nt = generate(model, W, bias, tok, prompt, a.n)
                obj, perr = parse_obj(text)
                r, lines = run_call(ws, obj)
                syntax_ok = bool(r.get("ok")) or not r.get("syntax_error")
                syntax_ok = syntax_ok and obj is not None
                runs_ok = bool(r.get("ok"))
                try:
                    task_ok = bool(task["check"](ws))
                except Exception:
                    task_ok = False
                err = (r.get("hint") or r.get("error")
                       or (r.get("stderr") or "")[-500:]
                       or perr or "task check failed")
                if not task_ok and runs_ok:
                    try:
                        d = task.get("detail", lambda ws: "")(ws)
                    except Exception:
                        d = ""
                    if d:
                        err = f"task check failed; {d}"
                rec = dict(attempt=attempt, task=task["name"],
                           json_ok=obj is not None, json_error=perr,
                           syntax_ok=syntax_ok, runs_ok=runs_ok,
                           task_ok=task_ok, tokens=nt,
                           elapsed=round(time.time() - t0, 2),
                           error=err, stderr=(r.get("stderr") or "")[-600:],
                           code_lines=lines or [], text=text)
                attempts.append(rec)
                if lines:
                    prev_lines = lines
                if task_ok:
                    break
                error = err
            first = attempts[0]
            final = attempts[-1]
            results.append(dict(task=task["name"], attempts=attempts,
                                first_task_ok=first["task_ok"],
                                final_task_ok=final["task_ok"],
                                fixed=(not first["task_ok"]) and final["task_ok"],
                                rounds=len(attempts),
                                tokens=sum(x["tokens"] for x in attempts)))
    finally:
        restore(saved)

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(results, open(a.out, "w"), indent=1)
    print(f"{'task':16} {'first':5} {'final':5} {'fixed':5} {'rounds':6} {'tok':>5}")
    for r in results:
        print(f"{r['task']:16} {str(r['first_task_ok']):5} "
              f"{str(r['final_task_ok']):5} {str(r['fixed']):5} "
              f"{r['rounds']:6d} {r['tokens']:5d}")
    print("\nper-attempt aggregate:")
    for i in range(a.attempts):
        rows = [r["attempts"][i] for r in results
                if i < len(r["attempts"])]
        if not rows:
            continue
        n = len(rows)
        print(f"  attempt {i}: n={n:2d} "
              f"syntax={sum(x['syntax_ok'] for x in rows)}/{n} "
              f"runs={sum(x['runs_ok'] for x in rows)}/{n} "
              f"task={sum(x['task_ok'] for x in rows)}/{n}")
    n = len(results)
    print(f"\nfinal: {sum(r['final_task_ok'] for r in results)}/{n} "
          f"(fixed {sum(r['fixed'] for r in results)} after first pass)")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
