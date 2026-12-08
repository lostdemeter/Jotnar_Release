#!/usr/bin/env python3
"""longboat-model: a stdio MCP server for the model onboarding pipeline.

Tools (flat names, one namespace):

  model_probe    read-only   geometry + evidence + unresolved + refusals
  model_plan     read-only   the conversion policy (never writes)
  model_convert  writes      plan-driven conversion + stream checks
  model_build    writes      listings + Jotnar artifacts + local verify
  model_smoke    runs GPU    warmup, determinism, expectations, path agreement

This server is **not** the Jotnar gate. It produces a work dir and a listing;
`jotnar-mcp-v2` is still the only thing that can check/verify/certify that
listing. A blocked plan is returned as data (isError false, blocked true), not
as a failure: a refusal is a result.

Protocol: newline-delimited JSON-RPC 2.0 over stdio, the same shape as
jotnar-mcp-v2. Tool code and its subprocesses print; to keep the protocol
clean, fd 1 is duplicated for JSON-RPC and the original stdout is pointed at
stderr before anything runs.

Run:
    python llm/runtime/longboat_model_mcp.py
"""
import json
import os
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "llm" / "tools"))

VERSION = "0.1.0"

# JSON-RPC owns this fd. Everything else (prints, gen/build output, HIP tools)
# goes to stderr so a stray print can never corrupt the protocol stream.
PROTO = os.dup(1)
os.dup2(2, 1)

INSTRUCTIONS = """You are talking to longboat-model, the model onboarding
server. It is not the Jotnar gate.

Pipeline: model_probe -> model_plan -> model_convert -> model_build ->
model_smoke.

- probe and plan are read-only and cheap. A blocked plan (blocked=true, with
  refusals) is a result: report it, do not retry blindly.
- convert refuses before writing when the plan is blocked. It writes the
  streams, manifest.plan.json and plan.json, then checks every expected
  stream. Use dry_run=true to see the command first.
- build regenerates listings and builds the three artifacts; a local verify is
  a preflight only.
- smoke warms the backend and returns generations plus objective checks. It
  does not judge quality unless you pass expected substrings.

The generated listing must still be gated with the Jotnar MCP (check/verify),
which is a different server. Never describe a smoke pass as certification."""


def send(obj):
    data = (json.dumps(obj) + "\n").encode()
    os.write(PROTO, data)


def result(mid, payload):
    send({"jsonrpc": "2.0", "id": mid, "result": payload})


def error(mid, code, message, data=None):
    err = {"code": code, "message": message}
    if data is not None:
        err["data"] = data
    send({"jsonrpc": "2.0", "id": mid, "error": err})


# ---------------------------------------------------------------------------
# Tool schemas
# ---------------------------------------------------------------------------

PROBE_PROPS = {
    "path": {"type": "string",
             "description": ".gguf, snapshot dir, or config.json"},
    "config": {"type": "string",
               "description": "HF config.json override (authoritative for "
                              "rope scaling)"},
    "tmax": {"type": "integer", "default": 4096},
}

CONVERT_PROPS = {
    "model": {"type": "string"},
    "out": {"type": "string", "description": "work directory"},
    "config": {"type": "string"},
    "tmax": {"type": "integer", "default": 4096},
    "target": {"type": "string", "enum": ["hip", "cuda"], "default": "hip"},
    "layers": {"type": "string", "default": "all"},
    "force": {"type": "boolean", "default": False},
    "dry_run": {"type": "boolean", "default": False},
    "no_head": {"type": "boolean", "default": False},
    "no_merge": {"type": "boolean", "default": False},
    "no_per_layer": {"type": "boolean", "default": False},
}

BUILD_PROPS = {
    "work": {"type": "string"},
    "snapshot": {"type": "string",
                 "description": "tokenizer snapshot (GGUF) or model snapshot"},
    "target": {"type": "string", "enum": ["hip", "cuda"], "default": "hip"},
    "tmax": {"type": "integer", "default": 4096},
    "fused": {"type": "boolean", "default": False,
              "description": "QWEN_LAYER fused decode (Qwen2-7B only)"},
    "verify": {"type": "boolean", "default": True},
}

SMOKE_PROPS = {
    "work": {"type": "string"},
    "snapshot": {"type": "string"},
    "target": {"type": "string", "enum": ["hip", "cuda"], "default": "hip"},
    "tmax": {"type": "integer"},
    "n": {"type": "integer", "default": 24},
    "fused": {"type": "boolean", "default": False},
    "paths": {"type": "boolean", "default": False,
              "description": "compare batched-prefill and token-by-token "
                             "next token on the first prompt"},
    "expect": {"type": "object",
               "additionalProperties": {"type": "string"},
               "description": "prompt -> expected substring"},
    "prompts": {"type": "array", "items": {"type": "object"}},
}

TOOLS = [
    {"name": "model_probe",
     "description": "Read-only. Geometry with the key each value came from, "
                    "defaults, unresolved facts, refusals, and the plan. "
                    "Writes nothing.",
     "inputSchema": {"type": "object", "properties": PROBE_PROPS,
                     "required": ["path"]}},
    {"name": "model_plan",
     "description": "Read-only. The conversion policy: qk_permute rule, rope "
                    "CONFIG lines, head tie, bias state, KV dtype, manifest, "
                    "setup_model argv, smoke prompts.",
     "inputSchema": {"type": "object",
                     "properties": dict(PROBE_PROPS,
                                        target={"type": "string",
                                                "enum": ["hip", "cuda"],
                                                "default": "hip"}),
                     "required": ["path"]}},
    {"name": "model_convert",
     "description": "Convert to the Jotnar stream layout. Refuses before "
                    "writing when the plan is blocked. Checks every expected "
                    "stream. dry_run prints the command and writes nothing.",
     "inputSchema": {"type": "object", "properties": CONVERT_PROPS,
                     "required": ["model", "out"]}},
    {"name": "model_build",
     "description": "Generate decode/prefill listings, build the three "
                    "Jotnar artifacts, and run a local verify preflight.",
     "inputSchema": {"type": "object", "properties": BUILD_PROPS,
                     "required": ["work", "snapshot"]}},
    {"name": "model_smoke",
     "description": "Warm the backend and run objective checks: determinism, "
                    "optional expected substrings, optional prefill-vs-decode "
                    "agreement. Not a certificate.",
     "inputSchema": {"type": "object", "properties": SMOKE_PROPS,
                     "required": ["work", "snapshot"]}},
]


# ---------------------------------------------------------------------------
# Receipts
# ---------------------------------------------------------------------------

def receipt(tool, args, payload):
    path = os.environ.get("LONGBOAT_MODEL_RECEIPTS")
    if not path:
        return
    try:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        rec = {"ts": int(time.time()), "tool": tool,
               "args": {k: v for k, v in args.items() if k != "prompts"},
               "ok": payload.get("ok"),
               "blocked": bool(payload.get("blocked")),
               "refused": bool(payload.get("refused"))}
        with open(p, "a") as f:
            f.write(json.dumps(rec) + "\n")
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Tool handlers
# ---------------------------------------------------------------------------

def t_probe(a):
    if not a.get("path"):
        raise ValueError("path is required")
    from model_probe import plan, probe
    p = probe(a["path"], config=a.get("config") or None,
              tmax=int(a.get("tmax", 4096)))
    q = plan(p, target=a.get("target", "hip"))
    return {"probe": p, "plan": q, "blocked": q["blocked"]}


def t_plan(a):
    out = t_probe(a)
    return {"plan": out["plan"], "blocked": out["blocked"]}


def t_convert(a):
    if not a.get("model") or not a.get("out"):
        raise ValueError("model and out are required")
    from model_convert import convert
    return convert(a["model"], a["out"], config=a.get("config") or None,
                   tmax=int(a.get("tmax", 4096)),
                   target=a.get("target", "hip"),
                   layers=str(a.get("layers", "all")),
                   no_head=bool(a.get("no_head")),
                   no_merge=bool(a.get("no_merge")),
                   no_per_layer=bool(a.get("no_per_layer")),
                   force=bool(a.get("force")),
                   dry_run=bool(a.get("dry_run")))


def t_build(a):
    if not a.get("work") or not a.get("snapshot"):
        raise ValueError("work and snapshot are required")
    from model_build import build
    return build(a["work"], a["snapshot"], target=a.get("target", "hip"),
                 tmax=int(a.get("tmax", 4096)),
                 fused=bool(a.get("fused")),
                 verify=bool(a.get("verify", True)))


def t_smoke(a):
    if not a.get("work") or not a.get("snapshot"):
        raise ValueError("work and snapshot are required")
    from model_smoke import smoke
    tmax = a.get("tmax")
    return smoke(a["work"], a["snapshot"], target=a.get("target", "hip"),
                 tmax=int(tmax) if tmax is not None else None,
                 n=int(a.get("n", 24)), fused=bool(a.get("fused")),
                 expect=a.get("expect") or None,
                 paths=bool(a.get("paths")),
                 prompts=a.get("prompts") or None)


HANDLERS = {
    "model_probe": t_probe,
    "model_plan": t_plan,
    "model_convert": t_convert,
    "model_build": t_build,
    "model_smoke": t_smoke,
}


# ---------------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------------

def handle(msg):
    mid = msg.get("id")
    method = msg.get("method")
    params = msg.get("params") or {}
    if method == "initialize":
        result(mid, {
            "protocolVersion": "2024-11-05",
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "longboat-model", "version": VERSION},
            "instructions": INSTRUCTIONS,
        })
    elif method == "notifications/initialized":
        pass
    elif method == "notifications/cancelled":
        pass
    elif method == "ping":
        result(mid, {})
    elif method == "tools/list":
        result(mid, {"tools": TOOLS})
    elif method == "tools/call":
        name = params.get("name")
        args = params.get("arguments") or {}
        fn = HANDLERS.get(name)
        if fn is None:
            error(mid, -32602, f"unknown tool '{name}'")
            return
        try:
            payload = fn(args)
            receipt(name, args, payload if isinstance(payload, dict) else {})
            result(mid, {"content": [{"type": "text",
                                      "text": json.dumps(payload)}],
                         "isError": False})
        except Exception as e:
            tb = traceback.format_exc()
            print(tb, file=sys.stderr, flush=True)
            result(mid, {"content": [{"type": "text",
                                      "text": json.dumps(
                                          {"error": str(e),
                                           "trace": tb[-2000:]})}],
                         "isError": True})
    elif mid is not None:
        error(mid, -32601, f"unknown method '{method}'")


def main():
    print(f"longboat-model v{VERSION} ready", file=sys.stderr, flush=True)
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except Exception:
            error(None, -32700, "parse error")
            continue
        try:
            handle(msg)
        except Exception:
            traceback.print_exc(file=sys.stderr)
            if msg.get("id") is not None:
                error(msg["id"], -32603, "internal error")
    return 0


if __name__ == "__main__":
    sys.exit(main())
