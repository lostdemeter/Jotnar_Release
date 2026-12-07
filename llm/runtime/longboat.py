#!/usr/bin/env python3
"""Longboat: the Qwen2-7B Jotnar developer agent, speaking MCP to jotnar-mcp-v2.

The model is the Jotnar Qwen2-7B lane; the host is the MCP stdio client. The
model never freehands a number: it proposes a listing and the MCP gates it.
"""
import argparse
import json
import os
import re
import subprocess
import sys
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
DEFAULT_ROOT = HOME / "longboat" / "jotnar-root"
DEFAULT_OUT = HOME / "longboat" / "runs"
DEFAULT_PUB = HOME / "longboat" / "published"

SYSTEM = """You are Longboat, the Jotnar developer agent. You do not answer with numbers; you author Jotnar listings and gate them with the MCP.

To call the MCP, output exactly one line:
CALL {"name":"jotnar","args":{"tool":"<tool>","arguments":{...}}}

Tools: scope, help, declare, numeric_model, ops, explain, check, verify, run, run_values, emit, certify, identify, publish.
Workflow: scope -> help -> ops/explain -> check -> verify -> run -> certify -> publish.
Always call scope first. A refusal is a result; repair the listing, do not skip the gate.

Examples:
CALL {"name":"jotnar","args":{"tool":"scope","arguments":{"verdict":"jotnar","request":"add two F32 vectors","reason":"map task","shape":"map"}}}
CALL {"name":"jotnar","args":{"tool":"help","arguments":{}}}
CALL {"name":"jotnar","args":{"tool":"check","arguments":{"listing":"IN A AS F:[2]\\nIN B AS F:[2]\\nC = ADD(A,B)"}}}
"""


class MCPClient:
    def __init__(self, binary, root, out, published):
        env = os.environ.copy()
        env.update(JOTNAR_ROOT=str(root), JOTNAR_OUT=str(out),
                   JOTNAR_PUBLISHED=str(published),
                   JOTNAR_TARGETS="nonfpu,rust")
        Path(out).mkdir(parents=True, exist_ok=True)
        Path(published).mkdir(parents=True, exist_ok=True)
        self.p = subprocess.Popen(
            [str(binary)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True, bufsize=1,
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--work", default=str(DEFAULT_WORK))
    ap.add_argument("--snap", default=str(DEFAULT_SNAP))
    ap.add_argument("--mcp", default=str(DEFAULT_MCP))
    ap.add_argument("--root", default=str(DEFAULT_ROOT))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--published", default=str(DEFAULT_PUB))
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--steps", type=int, default=8)
    a = ap.parse_args()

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

    backend = JotnarBackend()
    print("model warmup %.1fs hidden %d vocab %d layers %d" %
          (backend.warmup_s, backend.hidden, backend.vocab, backend.layers),
          flush=True)
    tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)

    msgs = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": a.task}]
    for step in range(a.steps):
        prompt = tok.apply_chat_template(msgs, tokenize=False,
                                         add_generation_prompt=True)
        ids = tok(prompt)["input_ids"]
        while len(ids) > 1900 and len(msgs) > 4:
            del msgs[2:4]
            prompt = tok.apply_chat_template(msgs, tokenize=False,
                                             add_generation_prompt=True)
            ids = tok(prompt)["input_ids"]
        toks = backend.generate_tokens(prompt, n=a.n, tok=tok,
                                       stop_ids=[tok.eos_token_id])
        raw = tok.decode(toks, skip_special_tokens=True)
        print(f"\n--- step {step} ---\n{raw}", flush=True)
        call = parse_call(raw)
        if not call:
            print("\nFINAL:", raw, flush=True)
            break
        name = call.get("name")
        if name == "jotnar":
            args0 = call.get("args") or {}
            tool = args0.get("tool")
            arguments = args0.get("arguments") or {}
        else:
            tool = name
            arguments = call.get("args") or {}
        if not tool or not isinstance(arguments, dict):
            print("BAD CALL:", call, flush=True)
            break
        res = mcp.call(tool, arguments)
        print(f"\nMCP {tool} isError={res['isError']}\n{res['text'][:2500]}",
              flush=True)
        msgs.append({"role": "assistant", "content": raw})
        msgs.append({"role": "user",
                     "content": "TOOL_RESULT " + res["text"][:4000]})

    backend.close()
    mcp.close()


if __name__ == "__main__":
    main()
