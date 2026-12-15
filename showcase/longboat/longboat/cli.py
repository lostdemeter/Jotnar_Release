#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Longboat: the Qwen2.5-7B Jotnar developer agent, speaking MCP.

Two modes:

  --task "..."   one open-ended task; the model calls the MCP freely.
  --suite FILE   a fixed task suite; the host does scope/help, writes the
                 listing to a path, and the model must gate it with
                 check/verify. Results and a small task memory are persisted.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from .agent import (SYSTEM, SUITE_SYSTEM, MCPClient, parse_call, count_calls,
                    parse_ok, load_memory, save_memory, memory_note,
                    run_model_loop)

HOME = Path.home()
DEFAULT_WORK = HOME / ".cache" / "jotnar" / "llm_qwen2p5_7b"
DEFAULT_SNAP = HOME / ".cache" / "huggingface" / "hub" / \
    "models--Qwen--Qwen2.5-7B-Instruct" / "snapshots" / \
    "a09a35458c702b33eeacc393d103063234e8bc28"
DEFAULT_MCP = HOME / "longboat" / "bin" / "jotnar-mcp-v2"
DEFAULT_MODEL_MCP = HOME / "longboat" / "bin" / "longboat-model"
DEFAULT_ROOT = HOME / "longboat" / "jotnar-root"
DEFAULT_OUT = HOME / "longboat" / "runs"
DEFAULT_PUB = HOME / "longboat" / "published"
DEFAULT_MEMORY = HOME / "longboat" / "memory.json"


def run_suite(args, backend, tok, mcp):
    tasks = json.loads(Path(args.suite).read_text())
    mem = load_memory(args.memory)
    out = Path(args.out).expanduser()
    results = []
    for t in tasks:
        tid = t.get("id") or f"task{len(results)}"
        d = out / tid
        d.mkdir(parents=True, exist_ok=True)
        lp = d / "listing.asm"
        listing = t["listing"]
        if isinstance(listing, list):
            listing = "\n".join(listing)
        lp.write_text(listing.rstrip() + "\n")
        expect = t.get("expect") or {}
        scope = mcp.call("scope", t.get("scope") or {
            "verdict": "jotnar", "request": t.get("task", tid),
            "reason": "suite task", "shape": "map"})
        mcp.call("help", {})
        hc = mcp.call("check", {"listing_path": str(lp)})
        hv = mcp.call("verify", {"listing_path": str(lp)}) \
            if "verify_ok" in expect else None
        host_ok = True
        if "check_ok" in expect:
            host_ok = host_ok and parse_ok(hc["text"]) == expect["check_ok"]
        if hv is not None:
            host_ok = host_ok and parse_ok(hv["text"]) == expect["verify_ok"]
        system = (SUITE_SYSTEM +
                  "\nThe exact listing path for this task is: " + str(lp) +
                  "\nUse this exact string in both calls.\n")
        user = (t.get("task", tid) + "\n\nListing path: " + str(lp) +
                "\n\nHost scope: " + scope["text"][:600] +
                "\n\n" + memory_note(mem))
        final, calls = run_model_loop(backend, tok, mcp, system, user,
                                      args.n, args.steps,
                                      required=["check", "verify"],
                                      expected_path=str(lp))
        mcheck = [c for c in calls if c["tool"] == "check"]
        mverify = [c for c in calls if c["tool"] == "verify"]
        model_check = parse_ok(mcheck[-1]["text"]) if mcheck else None
        model_verify = parse_ok(mverify[-1]["text"]) if mverify else None
        model_ok = True
        if "check_ok" in expect:
            model_ok = model_ok and model_check == expect["check_ok"]
        if "verify_ok" in expect:
            model_ok = model_ok and model_verify == expect["verify_ok"]
        rec = {"id": tid, "host_ok": host_ok, "model_ok": model_ok,
               "model_tools": [c["tool"] for c in calls],
               "check_ok": model_check, "verify_ok": model_verify,
               "final": final[:500], "ts": int(time.time())}
        results.append(rec)
        mem.append(rec)
        save_memory(args.memory, mem)
        print("\nRESULT " + json.dumps(rec, indent=1), flush=True)
    print("\nSUITE " + json.dumps(
        [{"id": r["id"], "host_ok": r["host_ok"],
          "model_ok": r["model_ok"],
          "tools": r["model_tools"]} for r in results], indent=1), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="")
    ap.add_argument("--suite", default="")
    ap.add_argument("--work", default=str(DEFAULT_WORK))
    ap.add_argument("--snap", default=str(DEFAULT_SNAP))
    ap.add_argument("--mcp", default=str(DEFAULT_MCP))
    ap.add_argument("--require", action="append", default=[],
                    metavar="TOOL",
                    help="nudge until TOOL has been called")
    ap.add_argument("--bind", action="append", default=[],
                    metavar="KEY=VALUE",
                    help="pin a tool argument (path/model/config/out/work/"
                         "snapshot); wrong values are corrected")
    ap.add_argument("--model-mcp", default=str(DEFAULT_MODEL_MCP),
                    help="longboat-model MCP server, or 'off'")
    ap.add_argument("--backend", default="jotnar",
                    choices=["jotnar", "ollama"],
                    help="model lane: jotnar (native token runtime) or "
                         "ollama (chat-level, e.g. qwen4)")
    ap.add_argument("--ollama-host", default=os.environ.get(
        "OLLAMA_HOST", "http://127.0.0.1:11434"))
    ap.add_argument("--ollama-model", default=os.environ.get(
        "OLLAMA_MODEL", "qwen4:35b-a3b"))
    ap.add_argument("--num-ctx", type=int, default=0,
                    help="ollama num_ctx (0 = server default)")
    ap.add_argument("--think", action="store_true",
                    help="let the ollama model use its thinking channel")
    ap.add_argument("--root", default=str(DEFAULT_ROOT))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--published", default=str(DEFAULT_PUB))
    ap.add_argument("--memory", default=str(DEFAULT_MEMORY))
    ap.add_argument("--n", type=int, default=384)
    ap.add_argument("--steps", type=int, default=10)
    a = ap.parse_args()
    if not a.task and not a.suite:
        ap.error("--task or --suite is required")

    work = Path(a.work).expanduser()
    # The 7B artifacts were built with /tmp/opencode/llm_hip baked into their
    # IPC path; keep that legacy path resolvable after the move to ~/.cache.
    if "llm_qwen2_7b" in str(work):
        legacy = Path("/tmp/opencode/llm_hip")
        if not legacy.exists() and not legacy.is_symlink():
            legacy.parent.mkdir(parents=True, exist_ok=True)
            legacy.symlink_to(work, target_is_directory=True)
    os.environ.update({
        "JOTNAR_LLM_WORK": str(work),
        "JOTNAR_RUN_ROOT": str(work / "runs"),
        "JOTNAR_RUN": str(work / "runs" / "agent-jotnar"),
        "JOTNAR_IO": str(work / "decode_io"),
        "JOTNAR_DECODE": str(work / "decode_io"),
        "JOTNAR_EMB": str(work / "embed_f32.npy"),
        "JOTNAR_PREFILL": str(work / "runs" / "agent-prefill"),
        "JOTNAR_PREFILL_1024": str(work / "runs" / "agent-prefill-1024"),
        "JOTNAR_PREFILL_IO_1024": str(work / "prefill1024_io"),
        "JOTNAR_PREFILL_IO_2048": str(work / "decode_io"),
        "JOTNAR_IPC": str(work / "jotnar_ipc.txt"),
        "JOTNAR_TMAX": "4096",
        "JOTNAR_GEOM": str(work / "manifest.json"),
        "JOTNAR_SNAP": str(Path(a.snap).expanduser()),
        "QWEN_BACKEND": "jotnar",
    })
    os.environ.pop("JOTNAR_SOCKET", None)

    mcp = MCPClient(Path(a.mcp).expanduser(), Path(a.root).expanduser(),
                    Path(a.out).expanduser(), Path(a.published).expanduser())
    info, tools = mcp.init()
    print("MCP", info.get("serverInfo"), "tools", len(tools),
          "instructions", len(mcp.instructions), flush=True)

    model = None
    if str(a.model_mcp).lower() != "off":
        mp = Path(a.model_mcp).expanduser()
        if mp.exists():
            model = MCPClient(mp, Path(a.root).expanduser(),
                              Path(a.out).expanduser(),
                              Path(a.published).expanduser())
            minfo, mtools = model.init()
            print("MODEL MCP", minfo.get("serverInfo"), "tools", len(mtools),
                  "[" + ", ".join(sorted(model.tool_names)) + "]", flush=True)
        else:
            print("model MCP not found at", mp, "(disabled)", flush=True)

    # Ollama needs no local weights, tokenizer, or env wiring; skip the whole
    # jotnar import so the harness runs on a box with no torch and no model
    # cache. The gate is unchanged either way: it lives in the MCP server.
    tok = None
    if a.backend == "ollama":
        from qwen4_backend import OllamaBackend
        backend = OllamaBackend(host=a.ollama_host, model=a.ollama_model,
                                num_ctx=(a.num_ctx or None), think=a.think)
        print("model " + backend.describe(), flush=True)
        if not backend._info:
            print("WARNING: /api/show returned nothing for",
                  a.ollama_model, "- is it pulled on that host?", flush=True)
    else:
        from jotnar_backend import JotnarBackend
        from model_paths import SNAP
        from transformers import AutoTokenizer
        backend = JotnarBackend()
        print("model warmup %.1fs hidden %d vocab %d layers %d" %
              (backend.warmup_s, backend.hidden, backend.vocab,
               backend.layers), flush=True)
        tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)

    if a.suite:
        run_suite(a, backend, tok, mcp)
    else:
        system = SYSTEM
        bindings = dict(x.split("=", 1) for x in a.bind if "=" in x)
        if bindings:
            system += ("\nExact paths, copy verbatim: " +
                       "; ".join(f"{k}={v}" for k, v in bindings.items()) +
                       "\n")
        final, calls = run_model_loop(backend, tok, mcp, system, a.task,
                                      a.n, a.steps, model=model,
                                      bindings=bindings,
                                      required=a.require)
        print("\nFINAL:", final, flush=True)

    backend.close()
    mcp.close()
    if model is not None:
        model.close()


if __name__ == "__main__":
    main()
