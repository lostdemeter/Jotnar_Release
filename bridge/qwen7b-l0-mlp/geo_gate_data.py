#!/usr/bin/env python3
"""Collect training data for the geometric acceptance gate.

For each free-form task we sample several planner plans from frozen Qwen2-7B
(fp16 body + fp32 residual lane), execute each in the sandbox, label it, and
save the last-token hidden state. The head that will be trained by
`jotnar-fit` reads only that hidden state (no templates, no fine-tuning).

Labels are objective: parse / runs / task success from the task checker.
"""
import argparse
import json
import os
import shutil
import sys
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from agent_protocol import call_tool  # noqa
from freeform_tasks import make_tasks  # noqa
from planner_serialization_bench import parse_obj, tool_args  # noqa
from precision_probe import SNAP, install, pos_ids, restore  # noqa

ROOT = "/tmp/opencode/jobs/geo_gate"
MAX_NEW = 256


def prompt_for(task):
    return (
        "You are the planner in a bounded agent loop.\n"
        f"GOAL: {task['prompt']}\n"
        f"INPUT FILES: {', '.join(task['files'])}\n"
        "Work in the current directory. Use only the Python standard library.\n\n"
        "Respond with EXACTLY ONE JSON object and nothing else:\n"
        '{"action":"tool","tool":{"name":"workspace_run",'
        '"arguments":{"code_lines":["line 1","line 2"]}}}\n'
        "One statement per line. No markdown fences, no explanation.\n")


def _json_closed(text):
    """True once a top-level JSON object has closed (quote/escape aware)."""
    depth = 0
    in_str = False
    esc = False
    seen = False
    for ch in text:
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
            seen = True
        elif ch == "}":
            depth -= 1
            if seen and depth == 0:
                return True
    return False


@torch.inference_mode()
def sample_generate(model, W, bias, tok, prompt, n, temp, seed):
    torch.manual_seed(seed)
    enc = tok(prompt, return_tensors="pt")
    ids = enc["input_ids"].cuda()
    mask = torch.ones_like(ids)
    out = model.model(ids, attention_mask=mask,
                      position_ids=pos_ids(mask), use_cache=True)
    past, h = out.past_key_values, out.last_hidden_state[:, -1]
    toks, logps = [], []
    for _ in range(n):
        lg = h.float() @ W.T
        if bias is not None:
            lg = lg + bias
        if temp <= 0:
            nxt = int(lg.argmax(-1)[0])
        else:
            probs = torch.softmax(lg / temp, dim=-1)
            nxt = int(torch.multinomial(probs, 1)[0, 0])
        logps.append(float(torch.log_softmax(lg, -1)[0, nxt]))
        if nxt == tok.eos_token_id:
            break
        toks.append(nxt)
        t = torch.tensor([[nxt]], device="cuda")
        ids = torch.cat([ids, t], dim=1)
        mask = torch.cat([mask, torch.ones(1, 1, dtype=mask.dtype,
                                          device=mask.device)], dim=1)
        pos = mask.sum(-1, keepdim=True) - 1
        out = model.model(t, attention_mask=mask, position_ids=pos,
                          past_key_values=past, use_cache=True)
        past, h = out.past_key_values, out.last_hidden_state[:, -1]
        if len(toks) % 8 == 0 and _json_closed(
                tok.decode(toks, skip_special_tokens=True)):
            break
    text = tok.decode(toks, skip_special_tokens=True)
    feat = h.squeeze(0).float().cpu().numpy().astype(np.float16)
    mean_lp = sum(logps) / len(logps) if logps else 0.0
    return text, feat, len(toks), mean_lp


def fresh_workspace(task, tag):
    ws = os.path.join(ROOT, f"{task['name']}_{tag}")
    shutil.rmtree(ws, ignore_errors=True)
    os.makedirs(ws, exist_ok=True)
    for name, content in task["files"].items():
        with open(os.path.join(ws, name), "w") as f:
            f.write(content)
    os.environ["QWEN_WORKSPACE"] = ws
    os.environ["QWEN_PLOT_DIR"] = os.path.join(ws, "plots")
    os.environ["QWEN_SANDBOX"] = "bwrap"
    return ws


def evaluate_plan(task, text, r):
    obj, perr = parse_obj(text)
    args, aerr = (tool_args(obj, "workspace_run", ["code_lines"])
                  if obj is not None else (None, perr))
    lines = args.get("code_lines") if args else None
    if lines is None:
        return dict(parse_ok=False, runs_ok=False, syntax_ok=False,
                    task_ok=False, error=aerr, lines=[])
    ws = fresh_workspace(task, f"s{r}")
    res = call_tool("workspace_run", {"code_lines": lines})
    try:
        task_ok = bool(task["check"](ws))
    except Exception:
        task_ok = False
    return dict(parse_ok=True, runs_ok=bool(res.get("ok")),
                syntax_ok=not bool(res.get("syntax_error")),
                task_ok=task_ok,
                error=res.get("error") or res.get("hint") or "",
                lines=lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--variants", type=int, default=1)
    ap.add_argument("--samples", type=int, default=1)
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--n", type=int, default=MAX_NEW)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    tasks = make_tasks(seed=a.seed, variants=a.variants)
    tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)
    base = AutoModelForCausalLM.from_pretrained(
        SNAP, dtype=torch.float16, device_map="cuda", local_files_only=True)
    core = base
    core.eval()
    W = core.lm_head.weight.detach().float()
    bias = (core.lm_head.bias.detach().float()
            if core.lm_head.bias is not None else None)
    saved = install(core, "fp32_resid")

    feats, rows = [], []
    t0 = time.time()
    try:
        for ti, task in enumerate(tasks):
            for s in range(a.samples):
                prompt = prompt_for(task)
                text, feat, nt, mean_lp = sample_generate(
                    core, W, bias, tok, prompt, a.n, a.temp,
                    seed=1000 * ti + s)
                lab = evaluate_plan(task, text, s)
                feats.append(feat)
                rows.append(dict(
                    task=task["name"],
                    family=task["name"].rsplit("_", 2)[0],
                    sample=s, tokens=nt, mean_logprob=round(mean_lp, 6),
                    **{k: v for k, v in lab.items() if k != "lines"},
                    lines=lab["lines"], text=text))
                print(f"[{len(rows):4d}] {task['name']:18s} s{s} "
                      f"parse={lab['parse_ok']} runs={lab['runs_ok']} "
                      f"task={lab['task_ok']} tok={nt}", flush=True)
    finally:
        restore(saved)

    out = a.out or f"{ROOT}/data_seed{a.seed}.npz"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    F = np.stack(feats) if feats else np.zeros((0, 1), np.float16)
    np.savez_compressed(
        out, feats=F,
        parse=np.array([r["parse_ok"] for r in rows], np.int8),
        runs=np.array([r["runs_ok"] for r in rows], np.int8),
        task=np.array([r["task_ok"] for r in rows], np.int8),
        tokens=np.array([r["tokens"] for r in rows], np.int32),
        mean_logprob=np.array([r["mean_logprob"] for r in rows], np.float32))
    json.dump(rows, open(out.replace(".npz", ".json"), "w"), indent=1)
    dt = time.time() - t0
    n = len(rows)
    print(f"\n{n} plans, {dt:.1f}s ({dt/max(n,1):.1f}s/plan)")
    if n:
        print(f"parse {sum(r['parse_ok'] for r in rows)}/{n}  "
              f"runs {sum(r['runs_ok'] for r in rows)}/{n}  "
              f"task {sum(r['task_ok'] for r in rows)}/{n}")
    print("wrote", out)


if __name__ == "__main__":
    main()
