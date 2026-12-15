#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Longboat agent core: the model loop and the MCP client, with no CLI.

This is the reusable half of longboat.py. A caller supplies an already-built
backend (token lane: JotnarBackend; chat lane: OllamaBackend), a booted MCP
client, and the prompts; `run_model_loop` drives the CALL protocol and returns
the final text plus every tool call that was made.

Nothing here knows about argv, default paths, or a task suite. That keeps the
same loop usable from a CLI and from the server in llm/server/server.py.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

SYSTEM = """You are Longboat, the Jotnar developer agent. You author and gate Jotnar listings, and you can onboard a model with the model server.

To call a server, output exactly one line:
CALL {"name":"jotnar","args":{"tool":"<tool>","arguments":{...}}}
CALL {"name":"model","args":{"tool":"<tool>","arguments":{...}}}

jotnar tools (the gate): scope, help, declare, check, verify, run, certify, publish.
model tools (prepare): model_probe, model_plan, model_convert, model_build, model_smoke.

Rule: model tools prepare a work dir and a listing; only jotnar check/verify/certify decide. A model refusal is a result: read blocked/refusals, supply what it asks for (usually a config path), and probe again.

Examples:
CALL {"name":"model","args":{"tool":"model_probe","arguments":{"path":"/models/x.gguf"}}}
CALL {"name":"model","args":{"tool":"model_probe","arguments":{"path":"/models/x.gguf","config":"/models/config.json"}}}
CALL {"name":"model","args":{"tool":"model_convert","arguments":{"model":"/m/x.gguf","out":"/m/out","config":"/m/c.json","dry_run":true}}}
CALL {"name":"jotnar","args":{"tool":"check","arguments":{"listing_path":"/work/listings/decode.asm"}}}
"""

SUITE_SYSTEM = """You are Longboat, the Jotnar developer agent. The host already called scope and help. Your job is to gate a known listing with the MCP.

The exact listing path is in the system message. Use that exact string; never write <path> or any placeholder.

Output exactly one CALL line at a time:
CALL {"name":"jotnar","args":{"tool":"check","arguments":{"listing_path":"THE_EXACT_PATH_FROM_THE_SYSTEM_MESSAGE"}}}
CALL {"name":"jotnar","args":{"tool":"verify","arguments":{"listing_path":"THE_EXACT_PATH_FROM_THE_SYSTEM_MESSAGE"}}}

Call check first, then verify. Both check and verify are mandatory; a successful check does not replace verify. Do not call declare, certify, run, or publish. After both tools, answer in one or two sentences with the gate results.
"""


class MCPClient:
    def __init__(self, binary, root, out, published):
        self.tool_names = set()
        self.server = ""
        self.server_version = ""
        env = os.environ.copy()
        env.update(JOTNAR_ROOT=str(root), JOTNAR_OUT=str(out),
                   JOTNAR_PUBLISHED=str(published),
                   JOTNAR_TARGETS="nonfpu,rust")
        Path(out).mkdir(parents=True, exist_ok=True)
        Path(published).mkdir(parents=True, exist_ok=True)
        # A pipe nobody drains can block the server once it fills (smoke and
        # transformers print a lot). Send stderr to a log next to the runs.
        log = Path(out) / f"mcp-{Path(binary).name}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        self._log = open(log, "w")
        self.p = subprocess.Popen(
            [str(binary)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=self._log, text=True, bufsize=1,
            cwd=str(root), env=env)
        self.n = 0
        self.instructions = ""

    def _send(self, obj):
        self.p.stdin.write(json.dumps(obj) + "\n")
        self.p.stdin.flush()

    def _read(self):
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError("MCP closed")
            try:
                return json.loads(line)
            except Exception:
                continue

    def request(self, method, params=None):
        self.n += 1
        ident = self.n
        msg = {"jsonrpc": "2.0", "id": ident, "method": method}
        if params is not None:
            msg["params"] = params
        self._send(msg)
        while True:
            m = self._read()
            if m.get("id") == ident:
                return m

    def notify(self, method):
        self._send({"jsonrpc": "2.0", "method": method})

    def init(self):
        res = self.request("initialize", {
            "protocolVersion": "2024-11-05",
            "capabilities": {},
            "clientInfo": {"name": "longboat", "version": "0"},
        }).get("result", {})
        self.instructions = res.get("instructions") or ""
        self.notify("notifications/initialized")
        tools = self.request("tools/list").get("result", {}).get("tools", [])
        self.tool_names = {t.get("name") for t in tools if isinstance(t, dict)}
        info = res.get("serverInfo") or {}
        self.server = info.get("name", "")
        self.server_version = info.get("version", "")
        return res, tools

    def call(self, name, args):
        r = self.request("tools/call", {"name": name, "arguments": args})
        res = r.get("result", {})
        content = res.get("content") or []
        text = "\n".join(c.get("text", "") for c in content
                         if isinstance(c, dict))
        return {"isError": bool(res.get("isError")), "text": text}

    def close(self):
        try:
            self.p.terminate()
            self.p.wait(timeout=3)
        except Exception:
            self.p.kill()
        try:
            self._log.close()
        except Exception:
            pass


def parse_call(text):
    i = text.find("CALL")
    if i < 0:
        return None
    j = text.find("{", i)
    if j < 0:
        return None
    depth = 0
    in_str = False
    esc = False
    for k in range(j, len(text)):
        c = text[k]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
        else:
            if c == '"':
                in_str = True
            elif c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[j:k + 1])
                    except Exception:
                        return None
    return None


def count_calls(text):
    """How many CALL lines a response attempted.

    The loop executes exactly one per step; a model that batches them would
    otherwise have the extras dropped with no trace, which corrupts an eval
    record. Keep the semantics (one call/step) but make the loss visible.
    """
    n = 0
    i = 0
    while True:
        i = text.find("CALL", i)
        if i < 0:
            return n
        n += 1
        i += 4


def parse_ok(text):
    try:
        j = json.loads(text)
        return j.get("ok")
    except Exception:
        return None


def load_memory(path):
    try:
        return json.loads(Path(path).read_text())
    except Exception:
        return []


def save_memory(path, mem):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(mem[-20:], indent=1) + "\n")


def memory_note(mem):
    if not mem:
        return ""
    rows = []
    for m in mem[-4:]:
        rows.append(f"- {m['id']}: host_ok={m['host_ok']} "
                    f"model_ok={m['model_ok']} "
                    f"tools={','.join(m.get('model_tools') or [])}")
    return "Previous tasks:\n" + "\n".join(rows)


def run_model_loop(backend, tok, mcp, system, user, n, steps, required=None,
                   expected_path=None, model=None, bindings=None):
    msgs = [{"role": "system", "content": system},
            {"role": "user", "content": user}]
    calls = []
    raw = ""
    # A chat-level backend (Ollama) takes the message list directly and has no
    # local tokenizer. The token lane keeps rendering the template itself.
    chat = hasattr(backend, "generate_chat")
    budget = getattr(backend, "context_chars", 0)
    for step in range(steps):
        if chat:
            while budget and len(json.dumps(msgs)) > budget and len(msgs) > 4:
                del msgs[2:4]
            raw = backend.generate_chat(msgs, n=n)
            think = getattr(backend, "last_thinking", "")
            if think:
                print(f"--- step {step} thinking ---\n{think[:1200]}",
                      flush=True)
        else:
            prompt = tok.apply_chat_template(msgs, tokenize=False,
                                             add_generation_prompt=True)
            ids = tok(prompt)["input_ids"]
            while len(ids) > 1900 and len(msgs) > 4:
                del msgs[2:4]
                prompt = tok.apply_chat_template(msgs, tokenize=False,
                                                 add_generation_prompt=True)
                ids = tok(prompt)["input_ids"]
            toks = backend.generate_tokens(prompt, n=n, tok=tok,
                                           stop_ids=[tok.eos_token_id])
            raw = tok.decode(toks, skip_special_tokens=True)
        print(f"\n--- step {step} ---\n{raw}", flush=True)
        call = parse_call(raw)
        ncalls = count_calls(raw)
        if ncalls > 1:
            print(f"MULTI_CALL n={ncalls}: executing the first only "
                  f"(one call per step)", flush=True)
        if not call:
            missing = [t for t in (required or [])
                       if not any(c["tool"] == t for c in calls)]
            if missing:
                msgs.append({"role": "assistant", "content": raw})
                use_path = set(missing) <= {"check", "verify"}
                msgs.append({"role": "user",
                             "content": "The required tool(s) " +
                             ", ".join(missing) +
                             " have not been called. Call " +
                             " then ".join(missing) + " now" +
                             (" using the same listing_path"
                              if use_path else "") +
                             ". Do not answer yet."})
                continue
            break
        name = call.get("name")
        ns = "jotnar"
        if name in ("jotnar", "model"):
            ns = name
            args0 = call.get("args") or {}
            tool = args0.get("tool")
            arguments = args0.get("arguments") or {}
        else:
            tool = name
            arguments = call.get("args") or {}
            if model is not None and tool in model.tool_names:
                ns = "model"
            elif mcp is not None and tool in mcp.tool_names:
                ns = "jotnar"
        if not tool or not isinstance(arguments, dict):
            print("BAD CALL:", call, flush=True)
            break
        if bindings:
            for k in ("path", "model", "config", "out", "work", "snapshot"):
                if k in bindings and k in arguments and \
                        str(arguments[k]) != bindings[k]:
                    print(f"BIND_FIX {k}: {arguments[k]} -> {bindings[k]}",
                          flush=True)
                    arguments = dict(arguments)
                    arguments[k] = bindings[k]
        if (expected_path and ns == "jotnar" and tool in ("check", "verify")
                and "listing_path" in arguments
                and arguments["listing_path"] != expected_path):
            print(f"PATH_FIX {arguments['listing_path']} -> {expected_path}",
                  flush=True)
            arguments = dict(arguments)
            arguments["listing_path"] = expected_path
        client = model if ns == "model" else mcp
        if client is None:
            res = {"isError": True,
                   "text": f"{ns} server is not configured"}
        else:
            res = client.call(tool, arguments)
        calls.append({"tool": tool, "server": ns, "arguments": arguments,
                      "isError": res["isError"], "text": res["text"]})
        print(f"\nMCP {ns}.{tool} isError={res['isError']}\n"
              f"{res['text'][:2500]}", flush=True)
        msgs.append({"role": "assistant", "content": raw})
        hint = ""
        if required:
            done = {c["tool"] for c in calls}
            missing = [t for t in required if t not in done]
            if missing:
                use_path = set(missing) <= {"check", "verify"}
                hint = ("\n\nNow call " + " then ".join(missing) +
                        (" with the same listing_path"
                         if use_path else "") +
                        ". Do not call " + tool + " again.")
        msgs.append({"role": "user",
                     "content": "TOOL_RESULT " + res["text"][:4000] + hint})
    return raw, calls
