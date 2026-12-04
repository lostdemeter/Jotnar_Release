#!/usr/bin/env python3
"""Experiment A2: planner serialization benchmark.

Same tasks as the code-form benchmark, but the model must emit a planner JSON
tool call instead of raw code:

  code       -- workspace_run {"code": "<one-line program>"}
  code_lines -- workspace_run {"code_lines": ["line 1", "line 2"]}
  file       -- workspace_write {"lines": [...]} then workspace_run {"file"}

Measures JSON parse, argument shape, syntax, run, and task success.
"""
import argparse
import json
import os
import shutil
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from agent_protocol import _extract_json, call_tool  # noqa
from code_form_bench import (ROOT, TASKS, generate, setup_workspace)  # noqa
from precision_probe import SNAP, install, restore  # noqa


def parse_obj(text):
    try:
        return _extract_json(text), None
    except Exception as e:
        return None, str(e)


def tool_args(obj, name, required):
    if not isinstance(obj, dict):
        return None, "not an object"
    tool = obj.get("tool")
    if not isinstance(tool, dict) or tool.get("name") != name:
        return None, f"tool name must be {name}"
    args = tool.get("arguments")
    if not isinstance(args, dict):
        return None, "arguments must be an object"
    for key in required:
        if key not in args:
            return None, f"missing {key}"
    return args, None


def env_for(ws):
    os.environ["QWEN_WORKSPACE"] = ws
    os.environ["QWEN_PLOT_DIR"] = os.path.join(ws, "plots")
    os.environ["QWEN_SANDBOX"] = "bwrap"


def prompt_for(task, form):
    head = ("You are the planner in a bounded agent loop.\n"
            f"GOAL: {task['prompt']}\n"
            f"INPUT FILES: {', '.join(task['files'])}\n"
            "Work in the current directory. Use only the standard library.\n\n")
    if form == "code":
        return head + (
            "Respond with EXACTLY ONE JSON object and nothing else:\n"
            '{"action":"tool","tool":{"name":"workspace_run",'
            '"arguments":{"code":"<single-line program>"}}}\n'
            "No markdown fences, no explanation.\n")
    if form == "code_lines":
        return head + (
            "Respond with EXACTLY ONE JSON object and nothing else:\n"
            '{"action":"tool","tool":{"name":"workspace_run",'
            '"arguments":{"code_lines":["line 1","line 2"]}}}\n'
            "One statement per line. No markdown fences, no explanation.\n")
    return head + (
        "Step 1: write the program with workspace_write.\n"
        "Respond with EXACTLY ONE JSON object and nothing else:\n"
        '{"action":"tool","tool":{"name":"workspace_write",'
        '"arguments":{"path":"script.py","lines":["line 1","line 2"]}}}\n'
        "One statement per line. No markdown fences, no explanation.\n")


RUN_PROMPT = (
    "Step 2: run the script you wrote.\n"
    "Respond with EXACTLY ONE JSON object and nothing else:\n"
    '{"action":"tool","tool":{"name":"workspace_run",'
    '"arguments":{"file":"script.py"}}}\n'
    "No markdown fences, no explanation.\n")


def evaluate(task, form, ws, obj, err, text, tokens, elapsed, extra=None):
    args_ok = False
    args_err = err
    r = {"ok": False, "syntax_error": True, "error": err}
    if obj is not None:
        if form == "code":
            args, args_err = tool_args(obj, "workspace_run", ["code"])
            if args is not None:
                args_ok = True
                env_for(ws)
                r = call_tool("workspace_run", {"code": args["code"]})
        elif form == "code_lines":
            args, args_err = tool_args(obj, "workspace_run", ["code_lines"])
            if args is not None:
                lines = args.get("code_lines")
                if isinstance(lines, list) and all(isinstance(x, str)
                                                   for x in lines):
                    args_ok = True
                    env_for(ws)
                    r = call_tool("workspace_run", {"code_lines": lines})
                else:
                    args_err = "code_lines must be an array of strings"
        else:  # file step 1
            args, args_err = tool_args(obj, "workspace_write",
                                       ["path", "lines"])
            if args is not None:
                args_ok = True
                env_for(ws)
                wr = call_tool("workspace_write", args)
                if not wr.get("ok"):
                    r = wr
                else:
                    obj2, err2 = extra
                    if obj2 is None:
                        r = {"ok": False, "error": err2}
                    else:
                        args2, err3 = tool_args(obj2, "workspace_run",
                                                ["file"])
                        if args2 is None:
                            r = {"ok": False, "error": err3}
                        else:
                            r = call_tool("workspace_run", args2)
    syntax_ok = (not r.get("syntax_error")) and args_ok
    runs_ok = bool(r.get("ok"))
    try:
        task_ok = bool(task["check"](ws))
    except Exception:
        task_ok = False
    return dict(task=task["name"], form=form,
                json_ok=obj is not None, json_error=err,
                args_ok=args_ok, args_error=args_err,
                syntax_ok=syntax_ok, runs_ok=runs_ok, task_ok=task_ok,
                tokens=tokens, elapsed=round(elapsed, 2),
                error=r.get("error") or r.get("hint"),
                stderr=(r.get("stderr") or "")[-600:], text=text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="")
    ap.add_argument("--n", type=int, default=448)
    ap.add_argument("--out", default="/tmp/opencode/jobs/planner_ser/results.json")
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
            for form in ("code", "code_lines", "file"):
                ws = setup_workspace(task, form)
                t0 = time.time()
                text, nt = generate(model, W, bias, tok,
                                    prompt_for(task, form), a.n)
                obj, err = parse_obj(text)
                extra = None
                toks = nt
                if form == "file" and obj is not None:
                    text2, nt2 = generate(model, W, bias, tok,
                                          RUN_PROMPT, 96)
                    toks += nt2
                    obj2, err2 = parse_obj(text2)
                    extra = (obj2, err2)
                results.append(evaluate(task, form, ws, obj, err, text,
                                        toks, time.time() - t0, extra))
    finally:
        restore(saved)

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(results, open(a.out, "w"), indent=1)
    print(f"{'task':16} {'form':10} {'json':5} {'args':5} {'syntax':6} "
          f"{'runs':5} {'task':5} {'tok':>4}")
    for r in results:
        print(f"{r['task']:16} {r['form']:10} {str(r['json_ok']):5} "
              f"{str(r['args_ok']):5} {str(r['syntax_ok']):6} "
              f"{str(r['runs_ok']):5} {str(r['task_ok']):5} "
              f"{r['tokens']:4d}")
    print("\naggregate:")
    for form in ("code", "code_lines", "file"):
        rs = [r for r in results if r["form"] == form]
        n = len(rs)
        print(f"  {form:10} n={n:2d} "
              f"json={sum(r['json_ok'] for r in rs)}/{n} "
              f"args={sum(r['args_ok'] for r in rs)}/{n} "
              f"syntax={sum(r['syntax_ok'] for r in rs)}/{n} "
              f"runs={sum(r['runs_ok'] for r in rs)}/{n} "
              f"task={sum(r['task_ok'] for r in rs)}/{n}")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
