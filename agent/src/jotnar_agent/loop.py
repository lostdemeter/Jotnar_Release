"""Extracted plan -> execute -> verify -> reflect loop."""
import json
import os
import re
import time
from dataclasses import dataclass, field

from .generate import clean_text, generate_stream
from .protocol import (MemoryStore, actor_prompt, auto_verify_check, call_tool,
                       compact_prompt, cycle_prompt, format_summary,
                       get_last_artifact, parse_compact_summary,
                       parse_cycle_summary, parse_decision, parse_plan,
                       plan_prompt, planner_prompt, set_last_artifact,
                       set_memory, tool_specs)


def _home():
    return os.environ.get("JOTNAR_HOME") or os.path.expanduser(
        "~/.local/share/jotnar-agent")


def _stamp():
    return time.strftime("%Y%m%dT%H%M%S")


@dataclass
class AgentConfig:
    goal: str
    tools: list = field(default_factory=list)
    rounds: int = 5
    cycles: int = 1
    n: int = 96
    planner_tokens: int = 96
    summary_tokens: int = 192
    max_tool_calls: int = 5
    max_total_tokens: int = 2000
    max_seconds: float = 300.0
    memory_chars: int = 1500
    history_chars: int = 2000
    workspace: str = ""
    sandbox: str = "bwrap"
    memory: str = ""
    archive: str = ""
    stream: bool = True
    compact_every: int = 6
    compact_batch: int = 4
    max_level: int = 3
    prune: bool = False
    prune_every: int = 24
    no_archive: bool = False
    archive_max_mb: float = 8.0
    metrics: str = ""
    continue_if_empty: bool = False


def run_agent(model, tok, W, bias, cfg, log=print):
    if not cfg.goal.strip():
        raise ValueError("goal is empty")
    tool_names = [t for t in cfg.tools if t]
    specs = tool_specs(tool_names)
    if not specs:
        raise ValueError("no valid tools")

    ts = _stamp()
    mem_path = cfg.memory or os.path.join(
        _home(), "memory", f"run_{ts}.jsonl")
    store = MemoryStore(mem_path, goal=cfg.goal,
                        archive_path=cfg.archive or (mem_path + ".archive"))
    set_memory(store)
    set_last_artifact(None)

    ws = cfg.workspace or os.path.join(_home(), "workspace", f"run_{ts}")
    ws = os.path.abspath(os.path.expanduser(ws))
    os.makedirs(ws, exist_ok=True)
    os.environ["QWEN_WORKSPACE"] = ws
    os.environ["QWEN_SANDBOX"] = cfg.sandbox
    plot = os.environ.setdefault("QWEN_PLOT_DIR", os.path.join(ws, "plots"))
    os.makedirs(plot, exist_ok=True)
    log(f"[memory] {mem_path}")
    log(f"[workspace] {ws}  plots: {plot}  sandbox={cfg.sandbox}")

    total = 0
    calls = 0
    t0 = time.time()
    goal = cfg.goal
    reason = f"cycle cap ({cfg.cycles})"
    summary = ""

    for cyc in range(1, cfg.cycles + 1):
        if total >= cfg.max_total_tokens:
            reason = f"token cap ({cfg.max_total_tokens})"
            break
        if time.time() - t0 >= cfg.max_seconds:
            reason = f"time cap ({cfg.max_seconds:.0f}s)"
            break
        brief = store.brief(cfg.memory_chars)
        history = ""
        log(f"\n{'#' * 70}")
        log(f"[cycle {cyc}/{cfg.cycles}] goal: {goal}")

        plan_p = plan_prompt(goal, specs, brief, cyc, cfg.cycles,
                             last_artifact=get_last_artifact())
        pt = generate_stream(model, W, bias, tok, plan_p,
                             cfg.planner_tokens, stream=False)
        total += len(pt)
        ptext = clean_text(tok, pt)
        try:
            todo = parse_plan(ptext)
            log(f"[plan] {json.dumps(todo, ensure_ascii=False)}")
        except Exception as e:
            todo = [goal]
            log(f"[plan fallback] {e}; using the goal as one step")
        parts = re.split(r"\bthen\b", goal, flags=re.IGNORECASE)
        if len(parts) > 1 and len(todo) < len(parts):
            for extra in parts[len(todo):]:
                if extra.strip():
                    todo.append(extra.strip())
            log(f"[plan split] added {len(parts) - 1} 'then' clause(s)")

        cycle_reason = f"round cap ({cfg.rounds})"
        cycle_calls = 0
        for r in range(1, cfg.rounds + 1):
            if not todo:
                cycle_reason = "todo empty (done)"
                break
            if total >= cfg.max_total_tokens:
                cycle_reason = f"token cap ({cfg.max_total_tokens})"
                break
            if time.time() - t0 >= cfg.max_seconds:
                cycle_reason = f"time cap ({cfg.max_seconds:.0f}s)"
                break
            current = todo[0]
            auto = auto_verify_check(current, get_last_artifact())
            if auto:
                try:
                    res = call_tool("verify", auto)
                except Exception as e:
                    res = {"ok": False, "error": str(e)}
                log(f"[auto-verify] "
                    f"{json.dumps(auto, ensure_ascii=False)[:200]} -> "
                    f"{json.dumps(res, ensure_ascii=False)[:400]}")
                history = (history + f"\n[round {r}] auto-verify -> "
                           + json.dumps(res, ensure_ascii=False)
                           + "\n")[-cfg.history_chars:]
                if res.get("ok"):
                    todo.pop(0)
                    log("(auto-verified)")
                    continue
                todo[0] = ("Fix the failed verification: "
                           + str(res.get("detail") or res.get("error")
                                 or res)[:400])
                log("(auto-verification failed; repair queued)")
                continue

            planner_p = planner_prompt(goal, todo, current, history, specs,
                                       brief,
                                       last_artifact=get_last_artifact())
            pt = generate_stream(model, W, bias, tok, planner_p,
                                 cfg.planner_tokens, stream=False)
            total += len(pt)
            ptext = clean_text(tok, pt)
            dec, err = parse_decision(ptext, tool_names)
            if err:
                log(f"\n[planner raw] {ptext[:400]!r}")
                cycle_reason = f"protocol error: {err}"
                break
            log(f"\n{'=' * 70}")
            log(f"[agent {r}/{cfg.rounds}] current: {current}")
            shown = {k: v for k, v in dec.items() if k != "reason"}
            log("planner: " + json.dumps(shown, ensure_ascii=False)[:600])
            log("-" * 70)

            if dec["action"] == "done":
                todo.pop(0)
                log("(skipped)")
                continue
            if dec["action"] == "verify":
                results = []
                for chk in dec["checks"]:
                    try:
                        res = call_tool("verify", chk)
                    except Exception as e:
                        res = {"ok": False, "error": str(e)}
                    results.append(res)
                    log(f"verify "
                        f"{json.dumps(chk, ensure_ascii=False)[:200]} -> "
                        f"{json.dumps(res, ensure_ascii=False)[:400]}")
                all_ok = all(x.get("ok") for x in results)
                history = (history + f"\n[round {r}] verify -> "
                           + json.dumps(results, ensure_ascii=False)
                           + "\n")[-cfg.history_chars:]
                if all_ok:
                    todo.pop(0)
                    log("(verified)")
                    continue
                fail = next((x for x in results if not x.get("ok")), {})
                todo[0] = ("Fix the failed verification: "
                           + str(fail.get("detail") or fail.get("error")
                                 or fail)[:400])
                log("(verification failed; repair queued)")
                continue
            if dec["action"] == "tool":
                calls += 1
                cycle_calls += 1
                if cycle_calls > cfg.max_tool_calls:
                    cycle_reason = f"tool cap ({cfg.max_tool_calls}/cycle)"
                    break
                name = dec["tool"]["name"]
                args = dec["tool"]["arguments"]
                try:
                    result = call_tool(name, args)
                except Exception as e:
                    result = {"error": str(e)}
                if isinstance(result, dict) and result.get("path"):
                    set_last_artifact(result["path"])
                log(f"tool {name}("
                    f"{json.dumps(args, ensure_ascii=False)}) -> "
                    f"{json.dumps(result, ensure_ascii=False)}")
                history = (history
                           + f"\n[round {r}] subgoal: {current}\n"
                           + f"tool {name} "
                           + json.dumps(args, ensure_ascii=False)
                           + " -> "
                           + json.dumps(result, ensure_ascii=False)
                           + "\n")[-cfg.history_chars:]
                failed = (isinstance(result, dict)
                          and (result.get("ok") is False
                               or result.get("error")
                               or result.get("syntax_error")))
                if failed:
                    detail = (result.get("hint") or result.get("error")
                              or result.get("detail") or "tool failed")
                    todo[0] = ("Fix the tool error: "
                               + str(detail)[:400])
                    log("(tool failed; repair queued)")
                    continue
                todo.pop(0)
                continue

            instruction = dec["instruction"]
            log(f"instruction: {instruction}")
            ta = time.time()
            toks = generate_stream(
                model, W, bias, tok,
                actor_prompt(goal, instruction, history),
                cfg.n, stream=cfg.stream)
            dt = time.time() - ta
            total += len(toks)
            out_text = clean_text(tok, toks)
            history = (history
                       + f"\n[round {r}] subgoal: {current}\n"
                       + f"instruction: {instruction}\n"
                       + f"output: {out_text}\n")[-cfg.history_chars:]
            log(f"({len(toks)} tokens, {dt:.2f}s, "
                f"{len(toks) / max(dt, 1e-6):.0f} tok/s)")
            todo.pop(0)

        if total >= cfg.max_total_tokens:
            reason = f"token cap ({cfg.max_total_tokens})"
            break
        if time.time() - t0 >= cfg.max_seconds:
            reason = f"time cap ({cfg.max_seconds:.0f}s)"
            break
        st = generate_stream(model, W, bias, tok,
                             cycle_prompt(goal, history, brief, cyc,
                                          cfg.cycles),
                             cfg.summary_tokens, stream=False)
        total += len(st)
        stext = clean_text(tok, st)
        try:
            summ = parse_cycle_summary(stext)
        except Exception as e:
            log(f"\n[cycle summary parse error] {e}: {stext[:300]!r}")
            store.append("cycle_raw", stext)
            reason = f"summary parse error: {e}"
            break
        store.append("cycle_summary", summ["summary"], summ)
        summary = summ["summary"]
        log("\n" + format_summary(summ))
        log(f"[memory] wrote cycle {cyc} summary")

        # hierarchical compaction: fold old records into epoch summaries
        while True:
            batch_size = min(cfg.compact_batch, cfg.compact_every)
            item = store.next_compaction(cfg.compact_every, batch_size,
                                         cfg.max_level)
            if item is None:
                break
            if (total >= cfg.max_total_tokens
                    or time.time() - t0 >= cfg.max_seconds):
                log("[memory compact] skipped (cap)")
                break
            source_level, target_level, batch = item
            ctoks = generate_stream(model, W, bias, tok,
                                    compact_prompt(batch),
                                    cfg.summary_tokens, stream=False)
            total += len(ctoks)
            ctext = clean_text(tok, ctoks)
            fallback = False
            try:
                cs = parse_compact_summary(ctext)
            except Exception as e:
                fallback = True
                cs = dict(summary=" | ".join(
                    str(r.get("text", "")) for r in batch)[:600],
                    facts=[], open=[], next="")
                log(f"[memory compact] parse fallback: {e}")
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
            tag = " (root)" if source_level == target_level else ""
            log(f"[memory compact] L{source_level} x{len(batch)} -> "
                f"L{target_level}{tag}: {cs['summary'][:160]}")

        if cfg.prune and len(store.load()) >= cfg.prune_every:
            dropped, kept = store.prune(archive=not cfg.no_archive)
            if dropped:
                log(f"[memory prune] {dropped} covered records -> "
                    f"archive, {kept} active")
        if cfg.prune and not cfg.no_archive and cfg.archive_max_mb > 0:
            rotated = store.rotate_archive(
                int(cfg.archive_max_mb * 1024 * 1024))
            if rotated:
                log(f"[memory rotate] archive -> {rotated}")

        if cfg.metrics:
            st = store.stats()
            row = dict(cycle=cyc, goal=goal,
                       brief_chars=len(brief),
                       history_chars=len(history),
                       total_tokens=total,
                       elapsed_s=round(time.time() - t0, 2), **st)
            if os.path.dirname(cfg.metrics):
                os.makedirs(os.path.dirname(cfg.metrics), exist_ok=True)
            with open(cfg.metrics, "a") as f:
                f.write(json.dumps(row) + "\n")
            log(f"[metrics] brief={row['brief_chars']}c "
                f"history={row['history_chars']}c "
                f"active={row['records']}recs/{row['active_bytes']}B "
                f"archive={row['archive_records']}recs/"
                f"{row['archive_bytes']}B")

        if cycle_reason.startswith(("token cap", "time cap", "tool cap",
                                    "protocol error")):
            reason = cycle_reason
            break
        if not summ["next"]:
            if cfg.continue_if_empty and cyc < cfg.cycles:
                goal = ("Continue the original goal: "
                        f"{cfg.goal}. Take the next concrete step.")
                log("[continue] summary had no next; continuing from the "
                    "original goal")
                continue
            reason = "no next goal"
            break
        goal = summ["next"]

    log(f"\n[agent stopped: {reason}]")
    return {"goal": cfg.goal, "summary": summary, "reason": reason,
            "tokens": total, "tool_calls": calls,
            "memory": mem_path, "workspace": ws}
