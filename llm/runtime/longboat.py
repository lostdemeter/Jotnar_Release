#!/usr/bin/env python3
"""Longboat: the Qwen2-7B Jotnar developer agent, speaking MCP to jotnar-mcp-v2.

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

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "llm" / "runtime"))
sys.path.insert(0, str(REPO / "llm" / "gen"))

HOME = Path.home()
DEFAULT_WORK = HOME / ".cache" / "jotnar" / "llm_qwen2_7b"
DEFAULT_SNAP = HOME / ".cache" / "huggingface" / "hub" / \
    "models--Qwen--Qwen2-7B-Instruct" / "snapshots" / \
    "f2826a00ceef68f0f2b946d945ecc0477ce4450c"
DEFAULT_MCP = HOME / "longboat" / "bin" / "jotnar-mcp-v2"
DEFAULT_MODEL_MCP = HOME / "longboat" / "bin" / "longboat-model"
DEFAULT_ROOT = HOME / "longboat" / "jotnar-root"
DEFAULT_OUT = HOME / "longboat" / "runs"
DEFAULT_PUB = HOME / "longboat" / "published"
DEFAULT_MEMORY = HOME / "longboat" / "memory.json"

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
        self.server = (res.get("serverInfo") or {}).get("name", "")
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
    for step in range(steps):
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
        "JOTNAR_REPO": str(REPO),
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

    from jotnar_backend import JotnarBackend
    from model_paths import SNAP
    from transformers import AutoTokenizer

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

    backend = JotnarBackend()
    print("model warmup %.1fs hidden %d vocab %d layers %d" %
          (backend.warmup_s, backend.hidden, backend.vocab, backend.layers),
          flush=True)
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
