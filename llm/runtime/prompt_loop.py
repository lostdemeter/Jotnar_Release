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
import json
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_paths import SNAP  # noqa
from agent_protocol import (MemoryStore, actor_prompt, auto_verify_check,
                            call_tool, compact_prompt, cycle_prompt,
                            format_summary, get_last_artifact,
                            parse_compact_summary, parse_cycle_summary,
                            parse_decision, parse_plan, plan_prompt,
                            planner_prompt, set_last_artifact, set_memory,
                            tool_specs)


JOTNAR = os.environ.get("QWEN_BACKEND", "hf").lower() == "jotnar"
STOPS = ["\nassistant", "\nHuman:", "\nUser:", "\nSystem:", "\n###"]


def clean_text(tok, toks, stops=STOPS):
    text = tok.decode(toks, skip_special_tokens=True)
    for s in stops:
        if s in text:
            text = text.split(s)[0]
    return text


def generate_stream(model, W, bias, tok, text, n, stream=True, stops=STOPS):
    if getattr(model, "is_jotnar", False):
        return model.generate_stream(tok, text, n, stream=stream, stops=stops)
    import torch
    from precision_probe import pos_ids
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
            now = tok.decode(toks, skip_special_tokens=True)
            hit = next((s for s in stops if s in now), None)
            if hit:
                if stream:
                    cut = now.find(hit)
                    print(now[len(prev):cut], end="", flush=True)
                break
            if stream:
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
    ap.add_argument("--planner-tokens", type=int, default=96)
    ap.add_argument("--tools",
                    default="calc,now,remember,recall,plot,image,verify,"
                            "workspace_list,workspace_read,workspace_write,"
                            "workspace_run,csv_stats,template_list,"
                            "template_run")
    ap.add_argument("--tts", action="store_true",
                    help="add the say (text-to-speech) tool")
    ap.add_argument("--stt", action="store_true",
                    help="add the transcribe (speech-to-text) tool")
    ap.add_argument("--max-tool-calls", type=int, default=5)
    ap.add_argument("--agent-cycles", type=int, default=1,
                    help="agent: number of plan/execute/reflect cycles")
    ap.add_argument("--memory", default="",
                    help="agent: JSONL memory path (default: per-run temp file)")
    ap.add_argument("--memory-chars", type=int, default=1500)
    ap.add_argument("--summary-tokens", type=int, default=192)
    ap.add_argument("--compact-every", type=int, default=6)
    ap.add_argument("--compact-batch", type=int, default=4)
    ap.add_argument("--max-level", type=int, default=3)
    ap.add_argument("--continue-if-empty", action="store_true",
                    help="agent: if a summary has no next goal but cycles "
                         "remain, continue from the original goal")
    ap.add_argument("--prune", action="store_true",
                    help="agent: archive covered records after compaction")
    ap.add_argument("--prune-every", type=int, default=24,
                    help="agent: active records before pruning")
    ap.add_argument("--archive", default="",
                    help="agent: archive path (default: <memory>.archive)")
    ap.add_argument("--no-archive", action="store_true",
                    help="agent: drop covered records instead of archiving")
    ap.add_argument("--metrics", default="",
                    help="agent: append per-cycle memory metrics here")
    ap.add_argument("--workspace", default="",
                    help="agent: workspace root (default: per-run temp dir)")
    ap.add_argument("--sandbox", choices=("bwrap", "auto", "off"),
                    default="bwrap",
                    help="agent: workspace_run isolation (default: bwrap)")
    ap.add_argument("--archive-max-mb", type=float, default=8.0,
                    help="agent: rotate the archive above this size "
                         "(0 = off)")
    ap.add_argument("--max-total-tokens", type=int, default=2000,
                    help="agent: hard cap on all generated tokens")
    ap.add_argument("--max-seconds", type=float, default=300.0,
                    help="agent: wall-clock cap")
    ap.add_argument("--history-chars", type=int, default=2000)
    ap.add_argument("--delay", type=float, default=0.0)
    ap.add_argument("--no-stream", action="store_true")
    a = ap.parse_args()

    queue = []
    if a.keys:
        from sample_text import PROMPTS  # heavyweight; queue mode only
    for k in [x for x in a.keys.split(",") if x]:
        queue.append(PROMPTS[k])
    if a.queue_file:
        with open(a.queue_file) as f:
            queue += [line.rstrip("\n") for line in f if line.strip()]
    if a.queue:
        queue += [x.strip() for x in a.queue.split("|") if x.strip()]
    if not queue and not (a.mode == "agent" and a.goal):
        raise SystemExit("empty queue (or pass --goal for agent mode)")

    if JOTNAR:
        socket_path = os.environ.get("JOTNAR_SOCKET", "")
        if socket_path:
            # The client only decodes tokens; the service owns encoding. The
            # Rust tokenizer avoids importing torch/transformers per task.
            from tokenizers import Tokenizer
            tok = Tokenizer.from_file(os.path.join(SNAP, "tokenizer.json"))
            from jotnar_backend import JotnarClient
            model = JotnarClient(socket_path)
            print(f"[jotnar] service {socket_path}", flush=True)
        else:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)
            from jotnar_backend import JotnarBackend
            model = JotnarBackend(tok=tok)
            print(f"[jotnar] warm-up {model.warmup_s:.2f}s, "
                  f"TMAX={model.tmax}", flush=True)
        W = None
        bias = None
        saved = []
    else:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from precision_probe import install, pos_ids, restore
        tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(
            SNAP, dtype=torch.float16, device_map="cuda",
            local_files_only=True,
            attn_implementation=os.environ.get("QWEN_ATTN_IMPL", "sdpa"))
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
                text = clean_text(tok, toks)
                prompt = derive_next(text, a.chain_mode, a.chain_chars)
                print(f"({len(toks)} tokens, {dt:.2f}s, "
                      f"{len(toks)/dt:.0f} tok/s)")
                print(f"next prompt: {prompt[:200]!r}"
                      + ("..." if len(prompt) > 200 else ""))
                if a.delay:
                    time.sleep(a.delay)
        else:  # agent: plan -> execute -> reflect, with durable memory
            base_goal = a.goal or queue[0]
            goal = base_goal
            rounds = max(1, a.rounds)
            cycles = max(1, a.agent_cycles)
            tool_names = [t.strip() for t in a.tools.split(",") if t.strip()]
            if a.tts:
                for name in ("say", "audio_devices"):
                    if name not in tool_names:
                        tool_names.append(name)
            if a.stt:
                for name in ("transcribe", "audio_devices"):
                    if name not in tool_names:
                        tool_names.append(name)
            specs = tool_specs(tool_names)
            mem_path = a.memory or (
                "/tmp/opencode/jobs/agent_memory/run_"
                + time.strftime("%Y%m%dT%H%M%S") + ".jsonl")
            archive_path = a.archive or (mem_path + ".archive")
            store = MemoryStore(mem_path, goal=base_goal,
                                archive_path=archive_path)
            set_memory(store)
            set_last_artifact(None)
            ws = (a.workspace or os.environ.get("QWEN_WORKSPACE")
                  or (f"/tmp/opencode/jobs/workspace/run_"
                      + time.strftime("%Y%m%dT%H%M%S")))
            ws = os.path.abspath(ws)
            os.makedirs(ws, exist_ok=True)
            os.environ["QWEN_WORKSPACE"] = ws
            os.environ["QWEN_SANDBOX"] = a.sandbox
            if not os.environ.get("QWEN_PLOT_DIR"):
                os.environ["QWEN_PLOT_DIR"] = os.path.join(ws, "plots")
            os.makedirs(os.environ["QWEN_PLOT_DIR"], exist_ok=True)
            print(f"[memory] {store.path} (run {store.run_id})")
            print(f"[workspace] {ws}  plots: {os.environ['QWEN_PLOT_DIR']}"
                  f"  sandbox={a.sandbox}")
            tool_calls = 0
            reason = f"cycle cap ({cycles})"

            for cyc in range(1, cycles + 1):
                if total_tokens >= a.max_total_tokens:
                    reason = f"token cap ({a.max_total_tokens})"
                    break
                if time.time() - t_start >= a.max_seconds:
                    reason = f"time cap ({a.max_seconds:.0f}s)"
                    break
                memory_brief = store.brief(a.memory_chars)
                history = ""
                print(f"\n{'#' * 70}")
                print(f"[cycle {cyc}/{cycles}] goal: {goal}")
                if memory_brief:
                    print(f"[memory brief]\n{memory_brief[:800]}")

                # plan this cycle
                plan_p = plan_prompt(goal, specs, memory_brief, cyc, cycles,
                                     last_artifact=get_last_artifact())
                plan_prompt_chars = len(plan_p)
                ptoks = generate_stream(
                    model, W, bias, tok, plan_p,
                    a.planner_tokens, stream=False)
                total_tokens += len(ptoks)
                ptext = clean_text(tok, ptoks)
                try:
                    todo = parse_plan(ptext)
                    print(f"[plan] {json.dumps(todo, ensure_ascii=False)}")
                except Exception as e:
                    todo = [goal]
                    print(f"[plan fallback] {e}; using the goal as one step")
                parts = re.split(r"\bthen\b", goal, flags=re.IGNORECASE)
                if len(parts) > 1 and len(todo) < len(parts):
                    for extra in parts[len(todo):]:
                        if extra.strip():
                            todo.append(extra.strip())
                    print(f"[plan split] added "
                          f"{len(parts) - 1} 'then' clause(s)")

                # execute one action per subgoal; the loop owns the pop
                cycle_tool_calls = 0
                planner_prompt_chars = 0
                cycle_reason = f"round cap ({rounds})"
                for r in range(1, rounds + 1):
                    if not todo:
                        cycle_reason = "todo empty (done)"
                        break
                    if total_tokens >= a.max_total_tokens:
                        cycle_reason = f"token cap ({a.max_total_tokens})"
                        break
                    if time.time() - t_start >= a.max_seconds:
                        cycle_reason = f"time cap ({a.max_seconds:.0f}s)"
                        break
                    current = todo[0]
                    auto = auto_verify_check(current, get_last_artifact())
                    if auto:
                        try:
                            res = call_tool("verify", auto)
                        except Exception as e:
                            res = {"ok": False, "error": str(e)}
                        print(f"[auto-verify] "
                              f"{json.dumps(auto, ensure_ascii=False)[:200]}"
                              f" -> "
                              f"{json.dumps(res, ensure_ascii=False)[:400]}")
                        history = (history + f"\n[round {r}] auto-verify -> "
                                   + json.dumps(res, ensure_ascii=False)
                                   + "\n")[-a.history_chars:]
                        if res.get("ok"):
                            todo.pop(0)
                            print("(auto-verified)")
                            continue
                        todo[0] = ("Fix the failed verification: "
                                   + str(res.get("detail")
                                         or res.get("error")
                                         or res)[:400])
                        print("(auto-verification failed; repair queued)")
                        continue
                    planner_p = planner_prompt(goal, todo, current, history,
                                               specs, memory_brief,
                                               last_artifact=get_last_artifact())
                    planner_prompt_chars = len(planner_p)
                    if os.environ.get("QWEN_DUMP_PROMPT"):
                        open(os.environ["QWEN_DUMP_PROMPT"], "w").write(planner_p)
                    ptoks = generate_stream(
                        model, W, bias, tok, planner_p,
                        a.planner_tokens, stream=False)
                    total_tokens += len(ptoks)
                    ptext = clean_text(tok, ptoks)
                    dec, err = parse_decision(ptext, tool_names)
                    if err:
                        print(f"\n[planner raw] {ptext[:400]!r}")
                        cycle_reason = f"protocol error: {err}"
                        break
                    print("\n" + "=" * 70)
                    print(f"[agent {r}/{rounds}] current: {current}")
                    shown = {k: v for k, v in dec.items() if k != "reason"}
                    print(f"planner: "
                          f"{json.dumps(shown, ensure_ascii=False)[:600]}")
                    print("-" * 70)
                    if dec["action"] == "done":
                        todo.pop(0)
                        print("(skipped)")
                        continue
                    if dec["action"] == "verify":
                        results = []
                        for chk in dec["checks"]:
                            try:
                                res = call_tool("verify", chk)
                            except Exception as e:
                                res = {"ok": False, "error": str(e)}
                            results.append(res)
                            print(f"verify "
                                  f"{json.dumps(chk, ensure_ascii=False)[:200]}"
                                  f" -> "
                                  f"{json.dumps(res, ensure_ascii=False)[:400]}")
                        all_ok = all(x.get("ok") for x in results)
                        history = (history + f"\n[round {r}] verify -> "
                                   + json.dumps(results, ensure_ascii=False)
                                   + "\n")[-a.history_chars:]
                        if all_ok:
                            todo.pop(0)
                            print("(verified)")
                            continue
                        fail = next((x for x in results if not x.get("ok")), {})
                        todo[0] = ("Fix the failed verification: "
                                   + str(fail.get("detail")
                                         or fail.get("error")
                                         or fail)[:400])
                        print("(verification failed; repair queued)")
                        continue
                    if dec["action"] == "tool":
                        tool_calls += 1
                        cycle_tool_calls += 1
                        if cycle_tool_calls > a.max_tool_calls:
                            cycle_reason = (f"tool cap "
                                            f"({a.max_tool_calls}/cycle)")
                            break
                        name = dec["tool"]["name"]
                        args = dec["tool"]["arguments"]
                        try:
                            result = call_tool(name, args)
                        except Exception as e:
                            result = {"error": str(e)}
                        if isinstance(result, dict) and result.get("path"):
                            set_last_artifact(result["path"])
                        print(f"tool {name}("
                              f"{json.dumps(args, ensure_ascii=False)})"
                              f" -> {json.dumps(result, ensure_ascii=False)}")
                        history = (history
                                   + f"\n[round {r}] subgoal: {current}\n"
                                   + f"tool {name} "
                                   + json.dumps(args, ensure_ascii=False)
                                   + " -> "
                                   + json.dumps(result, ensure_ascii=False)
                                   + "\n")[-a.history_chars:]
                        failed = (isinstance(result, dict)
                                  and (result.get("ok") is False
                                       or result.get("error")
                                       or result.get("syntax_error")))
                        if failed:
                            detail = (result.get("hint")
                                      or result.get("error")
                                      or result.get("detail")
                                      or "tool failed")
                            todo[0] = ("Fix the tool error: "
                                       + str(detail)[:400])
                            print("(tool failed; repair queued)")
                            continue
                        todo.pop(0)
                        continue
                    instruction = dec["instruction"]
                    print(f"instruction: {instruction}")
                    t0 = time.time()
                    toks = generate_stream(
                        model, W, bias, tok,
                        actor_prompt(goal, instruction, history),
                        a.n, stream=stream)
                    dt = time.time() - t0
                    total_tokens += len(toks)
                    out_text = clean_text(tok, toks)
                    history = (history
                               + f"\n[round {r}] subgoal: {current}\n"
                               + f"instruction: {instruction}\n"
                               + f"output: {out_text}\n")[-a.history_chars:]
                    print(f"({len(toks)} tokens, {dt:.2f}s, "
                          f"{len(toks)/dt:.0f} tok/s)")
                    todo.pop(0)

                # reflect / compact into durable memory
                if total_tokens >= a.max_total_tokens:
                    reason = f"token cap ({a.max_total_tokens})"
                    break
                if time.time() - t_start >= a.max_seconds:
                    reason = f"time cap ({a.max_seconds:.0f}s)"
                    break
                stoks = generate_stream(
                    model, W, bias, tok,
                    cycle_prompt(goal, history, memory_brief, cyc, cycles),
                    a.summary_tokens, stream=False)
                total_tokens += len(stoks)
                stext = clean_text(tok, stoks)
                try:
                    summ = parse_cycle_summary(stext)
                except Exception as e:
                    print(f"\n[cycle summary parse error] "
                          f"{e}: {stext[:300]!r}")
                    store.append("cycle_raw", stext)
                    reason = f"summary parse error: {e}"
                    break
                store.append("cycle_summary", summ["summary"], summ)
                print("\n" + format_summary(summ))
                print(f"[memory] wrote cycle {cyc} summary")

                # hierarchical compaction: fold old records into epoch summaries
                while True:
                    batch_size = min(a.compact_batch, a.compact_every)
                    item = store.next_compaction(a.compact_every, batch_size,
                                                 a.max_level)
                    if item is None:
                        break
                    if (total_tokens >= a.max_total_tokens
                            or time.time() - t_start >= a.max_seconds):
                        print("[memory compact] skipped (cap)")
                        break
                    source_level, target_level, batch = item
                    ctoks = generate_stream(model, W, bias, tok,
                                            compact_prompt(batch),
                                            a.summary_tokens, stream=False)
                    total_tokens += len(ctoks)
                    ctext = clean_text(tok, ctoks)
                    fallback = False
                    try:
                        cs = parse_compact_summary(ctext)
                    except Exception as e:
                        fallback = True
                        cs = dict(summary=" | ".join(
                            str(r.get("text", "")) for r in batch)[:600],
                            facts=[], open=[], next="")
                        print(f"[memory compact] parse fallback: {e}")
                    store.append("epoch_summary", cs["summary"],
                                 data={"source_level": source_level,
                                       "target_level": target_level,
                                       "covers": [r["id"] for r in batch],
                                       "facts": cs["facts"],
                                       "open": cs["open"],
                                       "next": cs["next"],
                                       "count": len(batch),
                                       "fallback": fallback},
                                 level=target_level)
                    tag = (" (root)" if source_level == target_level else "")
                    print(f"[memory compact] L{source_level} x{len(batch)} -> "
                          f"L{target_level}{tag}: {cs['summary'][:160]}")
                if a.prune and len(store.load()) >= a.prune_every:
                    dropped, kept = store.prune(archive=not a.no_archive)
                    if dropped:
                        print(f"[memory prune] {dropped} covered records -> "
                              f"archive, {kept} active")
                if a.prune and not a.no_archive and a.archive_max_mb > 0:
                    rotated = store.rotate_archive(
                        int(a.archive_max_mb * 1024 * 1024))
                    if rotated:
                        print(f"[memory rotate] archive -> {rotated}")

                if a.metrics:
                    st = store.stats()
                    row = dict(cycle=cyc, goal=goal,
                               brief_chars=len(memory_brief),
                               history_chars=len(history),
                               plan_prompt_chars=plan_prompt_chars,
                               planner_prompt_chars=planner_prompt_chars,
                               total_tokens=total_tokens,
                               elapsed_s=round(time.time() - t_start, 2),
                               **st)
                    if os.path.dirname(a.metrics):
                        os.makedirs(os.path.dirname(a.metrics), exist_ok=True)
                    with open(a.metrics, "a") as f:
                        f.write(json.dumps(row) + "\n")
                    print(f"[metrics] brief={row['brief_chars']}c "
                          f"history={row['history_chars']}c "
                          f"active={row['records']}recs/"
                          f"{row['active_bytes']}B "
                          f"archive={row['archive_records']}recs/"
                          f"{row['archive_bytes']}B")

                if cycle_reason.startswith(("token cap", "time cap",
                                            "tool cap", "protocol error")):
                    reason = cycle_reason
                    break
                if not summ["next"]:
                    if a.continue_if_empty and cyc < cycles:
                        goal = ("Continue the original goal: "
                                f"{base_goal}. Take the next concrete step.")
                        print("[continue] summary had no next; "
                              "continuing from the original goal")
                        continue
                    reason = "no next goal"
                    break
                goal = summ["next"]

            print(f"\n[agent stopped: {reason}]")
            mem = store.load()
            print(f"memory: {store.path} ({len(mem)} records, "
                  f"{sum(1 for r in mem if r.get('kind') == 'epoch_summary')} "
                  f"epoch summaries)")
            print(f"tool calls: {tool_calls}")
    except KeyboardInterrupt:
        print("\n[stopped]")
    finally:
        if getattr(model, "is_jotnar", False):
            model.close()
        if not JOTNAR:
            restore(saved)
    dt = time.time() - t_start
    print(f"\n{total_tokens} tokens in {dt:.1f}s "
          f"({total_tokens/dt:.0f} tok/s overall, batch 1)")


if __name__ == "__main__":
    main()
