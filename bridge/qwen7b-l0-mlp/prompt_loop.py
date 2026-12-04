#!/usr/bin/env python3
"""Run the frozen v2 lane over a prompt queue, with optional self-chaining.

Modes:
  queue -- fixed queue, repeats for --cycles
  chain -- each output becomes the next prompt (self-directed continuation)
  agent -- planner proposes the next instruction, executor acts; bounded by
           --rounds, --max-total-tokens, --max-seconds, and a planner stop word

Examples:
  python3 prompt_loop.py --keys p1,p7,h05,h12 --n 96
  python3 prompt_loop.py --keys h12 --n 64 --cycles 4 --mode chain
  python3 prompt_loop.py --queue-file queue.txt --n 128 --cycles 0
  python3 prompt_loop.py --goal "Explain rainbows step by step" \
      --mode agent --rounds 5 --n 96
"""
import argparse
import os
import re
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from precision_probe import SNAP, install, pos_ids, restore  # noqa
from sample_text import PROMPTS  # noqa


def generate_stream(model, W, bias, tok, text, n, stream=True):
    enc = tok(text, return_tensors="pt", truncation=True, max_length=2048)
    ids = enc["input_ids"].cuda()
    mask = torch.ones_like(ids)
    toks = []
    prev = ""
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
            if stream:
                now = tok.decode(toks, skip_special_tokens=True)
                print(now[len(prev):], end="", flush=True)
                prev = now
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
    if stream:
        print()
    return toks


def derive_next(text, chain_mode, chain_chars):
    text = text.strip()
    if chain_mode == "sentence":
        parts = [p for p in re.split(r"(?<=[.!?])\s+", text) if p.strip()]
        last = parts[-1] if parts else text
        if len(last) < 24 and len(parts) > 1:
            last = parts[-2] + " " + last
        return last[-chain_chars:].strip()
    # continue: give the model its own tail and ask it to go on
    tail = text[-chain_chars:].strip()
    return "Continue the following text:\n\n" + tail


PLANNER = """You are the planner in a bounded self-directed loop.
GOAL: {goal}

TRANSCRIPT SO FAR:
{history}

Write the single next instruction that best advances the goal.
Reply with exactly one line beginning with "NEXT:".
If the goal is fully complete, reply with exactly "DONE".
"""

ACTOR = """You are the executor in a bounded self-directed loop.
GOAL: {goal}
INSTRUCTION: {instruction}

Do the instruction concisely and concretely.
"""


def parse_planner(text, stop_markers):
    line = text.strip().splitlines()[0].strip() if text.strip() else ""
    low = line.lower()
    if any(m.lower() in low for m in stop_markers):
        return None, line
    if low.startswith("next:"):
        line = line[5:].strip()
    return (line or None), line


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keys", default="",
                    help="comma-separated keys from sample_text.PROMPTS")
    ap.add_argument("--queue", default="", help="raw prompts separated by |")
    ap.add_argument("--queue-file", default="", help="one raw prompt per line")
    ap.add_argument("--n", type=int, default=96, help="tokens per prompt")
    ap.add_argument("--cycles", type=int, default=1,
                    help="passes; 0 = forever (Ctrl-C to stop)")
    ap.add_argument("--mode", choices=("queue", "chain", "agent"),
                    default="queue")
    ap.add_argument("--chain-mode", choices=("continue", "sentence"),
                    default="continue")
    ap.add_argument("--chain-chars", type=int, default=320)
    ap.add_argument("--goal", default="", help="agent goal (default: first queue item)")
    ap.add_argument("--rounds", type=int, default=5,
                    help="agent: hard cap on actor rounds")
    ap.add_argument("--planner-tokens", type=int, default=48)
    ap.add_argument("--max-total-tokens", type=int, default=2000,
                    help="agent: hard cap on all generated tokens")
    ap.add_argument("--max-seconds", type=float, default=300.0,
                    help="agent: wall-clock cap")
    ap.add_argument("--history-chars", type=int, default=2000)
    ap.add_argument("--stop-markers", default="DONE,GOAL COMPLETE")
    ap.add_argument("--delay", type=float, default=0.0)
    ap.add_argument("--no-stream", action="store_true")
    a = ap.parse_args()

    queue = []
    for k in [x for x in a.keys.split(",") if x]:
        queue.append(PROMPTS[k])
    if a.queue_file:
        with open(a.queue_file) as f:
            queue += [line.rstrip("\n") for line in f if line.strip()]
    if a.queue:
        queue += [x.strip() for x in a.queue.split("|") if x.strip()]
    if not queue and not (a.mode == "agent" and a.goal):
        raise SystemExit("empty queue (or pass --goal for agent mode)")

    tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        SNAP, dtype=torch.float16, device_map="cuda", local_files_only=True)
    model.eval()
    W = model.lm_head.weight.detach().float()
    bias = (model.lm_head.bias.detach().float()
            if model.lm_head.bias is not None else None)
    saved = install(model, "fp32_resid")
    stream = not a.no_stream
    total_tokens, t_start = 0, time.time()
    try:
        if a.mode == "queue":
            cycles = a.cycles if a.cycles > 0 else 10 ** 9
            step = 0
            for cycle in range(cycles):
                for i, prompt in enumerate(queue):
                    step += 1
                    print("\n" + "=" * 70)
                    print(f"[{step}] prompt: {prompt}")
                    print("-" * 70)
                    t0 = time.time()
                    toks = generate_stream(model, W, bias, tok, prompt, a.n,
                                           stream=stream)
                    dt = time.time() - t0
                    total_tokens += len(toks)
                    print(f"({len(toks)} tokens, {dt:.2f}s, "
                          f"{len(toks)/dt:.0f} tok/s)")
                    if a.delay:
                        time.sleep(a.delay)
        elif a.mode == "chain":
            prompt = queue[0]
            cycles = a.cycles if a.cycles > 0 else 10 ** 9
            for step in range(1, cycles + 1):
                print("\n" + "=" * 70)
                print(f"[{step}] prompt: {prompt}")
                print("-" * 70)
                t0 = time.time()
                toks = generate_stream(model, W, bias, tok, prompt, a.n,
                                       stream=stream)
                dt = time.time() - t0
                total_tokens += len(toks)
                text = tok.decode(toks, skip_special_tokens=True)
                prompt = derive_next(text, a.chain_mode, a.chain_chars)
                print(f"({len(toks)} tokens, {dt:.2f}s, "
                      f"{len(toks)/dt:.0f} tok/s)")
                print(f"next prompt: {prompt[:200]!r}"
                      + ("..." if len(prompt) > 200 else ""))
                if a.delay:
                    time.sleep(a.delay)
        else:  # agent
            goal = a.goal or queue[0]
            history = ""
            instruction = goal
            rounds = max(1, a.rounds)
            stop_markers = [m.strip() for m in a.stop_markers.split(",")
                            if m.strip()]
            reason = f"round cap ({rounds})"
            for r in range(1, rounds + 1):
                if total_tokens >= a.max_total_tokens:
                    reason = f"token cap ({a.max_total_tokens})"
                    break
                if time.time() - t_start >= a.max_seconds:
                    reason = f"time cap ({a.max_seconds:.0f}s)"
                    break
                print("\n" + "=" * 70)
                print(f"[agent {r}/{rounds}] goal: {goal}")
                print(f"instruction: {instruction}")
                print("-" * 70)
                t0 = time.time()
                toks = generate_stream(
                    model, W, bias, tok,
                    ACTOR.format(goal=goal, instruction=instruction),
                    a.n, stream=stream)
                dt = time.time() - t0
                total_tokens += len(toks)
                out_text = tok.decode(toks, skip_special_tokens=True)
                history = (history
                           + f"\n[round {r}]\ninstruction: {instruction}\n"
                           + f"output: {out_text}\n")[-a.history_chars:]
                print(f"({len(toks)} tokens, {dt:.2f}s, "
                      f"{len(toks)/dt:.0f} tok/s)")
                if r == rounds:
                    reason = f"round cap ({rounds})"
                    break
                ptoks = generate_stream(
                    model, W, bias, tok,
                    PLANNER.format(goal=goal, history=history),
                    a.planner_tokens, stream=False)
                total_tokens += len(ptoks)
                ptext = tok.decode(ptoks, skip_special_tokens=True)
                nxt, line = parse_planner(ptext, stop_markers)
                print(f"planner: {line[:300]}")
                if nxt is None:
                    reason = f"planner stop ({line[:60]})"
                    break
                instruction = nxt
            print(f"\n[agent stopped: {reason}]")
    except KeyboardInterrupt:
        print("\n[stopped]")
    finally:
        restore(saved)
    dt = time.time() - t_start
    print(f"\n{total_tokens} tokens in {dt:.1f}s "
          f"({total_tokens/dt:.0f} tok/s overall, batch 1)")


if __name__ == "__main__":
    main()
