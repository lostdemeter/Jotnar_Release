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
- graph returns the canonical architecture (ops, shapes, constants, hash) and
  can diff two models. Same hash means the same graph; the model is weights.
- conformance compares greedy continuations against transformers on the same
  weights. The gate is first-token agreement plus no early divergence.
- logits serves the f32 LOGITS stream and compares the distribution: top-1,
  top-k overlap, max/mean abs, KL. This is the numerical instrument.
- sensitivity perturbs a weight scope by eps*RMS, restarts the probe, and
  reports KL/top-k against the unperturbed model. It backs up and restores the
  work dir; shapes never change.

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
    "verbose": {"type": "boolean", "default": False,
                "description": "return the full record instead of the agent summary"},
    "path": {"type": "string",
             "description": ".gguf, snapshot dir, or config.json"},
    "config": {"type": "string",
               "description": "HF config.json override (authoritative for "
                              "rope scaling)"},
    "tmax": {"type": "integer", "default": 4096},
}

CONVERT_PROPS = {
    "verbose": {"type": "boolean", "default": False,
                "description": "return the full record instead of the agent summary"},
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
    "no_per_layer": {"type": "boolean", "default": True,
                     "description": "lean layout (default); set false for "
                                    "the legacy per-layer cache"},
}

BUILD_PROPS = {
    "verbose": {"type": "boolean", "default": False,
                "description": "return the full record instead of the agent summary"},
    "work": {"type": "string"},
    "snapshot": {"type": "string",
                 "description": "tokenizer snapshot (GGUF) or model snapshot"},
    "target": {"type": "string", "enum": ["hip", "cuda"], "default": "hip"},
    "tmax": {"type": "integer", "default": 4096},
    "fused": {"type": "boolean", "default": False,
              "description": "QWEN_LAYER fused decode (Qwen2-7B only)"},
    "verify": {"type": "boolean", "default": True},
}

GRAPH_PROPS = {
    "target": {"type": "string",
               "description": "work dir or model path"},
    "diff": {"type": "string",
             "description": "second work dir or model path to diff against"},
    "verbose": {"type": "boolean", "default": False,
                "description": "return the full graph instead of the summary"},
}

CONF_PROPS = {
    "work": {"type": "string"},
    "snapshot": {"type": "string",
                 "description": "HF checkpoint (safetensors dir or a dir with "
                                "a .gguf)"},
    "tokens": {"type": "integer", "default": 8},
    "device": {"type": "string", "enum": ["cpu", "cuda"], "default": "cpu"},
    "dtype": {"type": "string", "default": "bfloat16"},
    "min_agreement": {"type": "number", "default": 0.75},
    "early_window": {"type": "integer", "default": 4},
    "verbose": {"type": "boolean", "default": False},
}

LOGITS_PROPS = {
    "work": {"type": "string"},
    "snapshot": {"type": "string"},
    "prompts": {"type": "array", "items": {"type": "string"}},
    "topk": {"type": "integer", "default": 5},
    "device": {"type": "string", "enum": ["cpu", "cuda"], "default": "cpu"},
    "dtype": {"type": "string", "enum": ["float32", "bfloat16"],
              "default": "float32"},
    "max_abs": {"type": "number", "default": 0.02},
    "max_kl": {"type": "number", "default": 0.01},
    "rebuild": {"type": "boolean", "default": False},
    "verbose": {"type": "boolean", "default": False},
}

SENS_PROPS = {
    "work": {"type": "string"},
    "snapshot": {"type": "string"},
    "scope": {"type": "string", "default": "head",
              "description": "head | layer:N | attn:N | mlp:N | all"},
    "eps": {"type": "string", "default": "0.001,0.003,0.01,0.03,0.1",
            "description": "comma-separated RMS-relative perturbations"},
    "prompts": {"type": "array", "items": {"type": "string"}},
    "seed": {"type": "integer", "default": 0},
    "topk": {"type": "integer", "default": 5},
    "restore": {"type": "boolean", "default": False,
                "description": "restore a leftover backup and exit"},
    "verbose": {"type": "boolean", "default": False},
}

SMOKE_PROPS = {
    "verbose": {"type": "boolean", "default": False,
                "description": "return the full record instead of the agent summary"},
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
    "grade": {"type": "string", "default": "auto",
              "description": "grading profile JSON, 'auto' (match the "
                             "manifest), or 'none'"},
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
    {"name": "model_graph",
     "description": "Canonical, fusion-independent layer DAG: ops, shapes, "
                    "constants, a hash, and a diff against another model. "
                    "Read-only.",
     "inputSchema": {"type": "object", "properties": GRAPH_PROPS,
                     "required": ["target"]}},
    {"name": "model_conformance",
     "description": "Token-level conformance against transformers on the same "
                    "weights. Runs our backend, closes it, then HF. Gate: no "
                    "divergence in the first N tokens. Not a certificate.",
     "inputSchema": {"type": "object", "properties": CONF_PROPS,
                     "required": ["work", "snapshot"]}},
    {"name": "model_logits",
     "description": "Logit-level conformance: serves f32 LOGITS from a prefill "
                    "artifact and compares top-1/top-k, max/mean abs, and "
                    "KL(HF||ours) against transformers on the same weights. "
                    "Builds the logits artifact once. Not a certificate.",
     "inputSchema": {"type": "object", "properties": LOGITS_PROPS,
                     "required": ["work", "snapshot"]}},
    {"name": "model_sensitivity",
     "description": "Weight sensitivity sweep: perturb a scope by eps*RMS, "
                    "restart the logits probe, and compare KL/top-k with the "
                    "unperturbed model. Backs up and restores the work dir. "
                    "Architecture is unchanged.",
     "inputSchema": {"type": "object", "properties": SENS_PROPS,
                     "required": ["work", "snapshot"]}},
    {"name": "model_smoke",
     "description": "Warm the backend and run objective checks: determinism, "
                    "optional expected substrings, an optional grading "
                    "profile (hard/soft), and prefill-vs-decode agreement. "
                    "Not a certificate.",
     "inputSchema": {"type": "object", "properties": SMOKE_PROPS,
                     "required": ["work", "snapshot"]}},
]


# ---------------------------------------------------------------------------
# Agent-facing trimming
#
# The full probe/plan record is a few KB; a 7B agent does not need every
# manifest field to decide what to do next. Default to the essentials and let
# a caller ask for the whole record with verbose.
# ---------------------------------------------------------------------------

def _summary_line(p, q):
    g = p.get("geometry") or {}
    s = (f"{p.get('arch')} {p.get('source')} "
         f"{g.get('hidden')}/{g.get('n_head')}/{g.get('n_kv')}/"
         f"{g.get('head_dim')} I={g.get('intermediate')} "
         f"V={g.get('vocab')} L={g.get('layers')}")
    if q.get("blocked"):
        s += " BLOCKED " + ",".join(r["code"] for r in q.get("refusals") or [])
    else:
        s += " ready"
    return s


def _plan_core(q):
    return {k: q.get(k) for k in
            ("target", "layout", "rope", "norm", "head", "bias", "kv",
             "fused_layer", "tmax", "notes")}


def trim(tool, payload, verbose):
    if verbose or not isinstance(payload, dict):
        return payload
    if tool == "model_probe":
        p, q = payload["probe"], payload["plan"]
        return {"summary": _summary_line(p, q),
                "blocked": q.get("blocked"),
                "geometry_sig": p.get("geometry_sig"),
                "arch": p.get("arch"), "source": p.get("source"),
                "geometry": p.get("geometry"),
                "defaulted": p.get("defaulted"),
                "unresolved": p.get("unresolved"),
                "refusals": q.get("refusals"),
                "warnings": p.get("warnings"),
                "plan": _plan_core(q)}
    if tool == "model_plan":
        q = payload["plan"]
        return {"blocked": q.get("blocked"),
                "signature": q.get("signature"),
                "refusals": q.get("refusals"),
                "plan": _plan_core(q)}
    if tool == "model_convert":
        return {k: payload.get(k) for k in
                ("model", "out", "ok", "refused", "dry_run", "reason",
                 "elapsed_s", "rc", "checks", "command")}
    if tool == "model_build":
        return {"work": payload.get("work"), "target": payload.get("target"),
                "ok": payload.get("ok"), "reason": payload.get("reason"),
                "elapsed_s": payload.get("elapsed_s"),
                "listings": [{"name": x.get("name"), "lines": x.get("lines"),
                              "built": x.get("built"),
                              "verify": (x.get("verify") or {}).get("ok")}
                             for x in payload.get("listings") or []],
                "artifacts": len(payload.get("artifacts") or [])}
    if tool == "model_graph":
        if "same_graph" in payload:      # a diff
            return payload
        return {"signature": payload.get("signature"),
                "graph_hash": payload.get("graph_hash"),
                "layers": payload.get("layers"),
                "constants": payload.get("constants"),
                "shapes": payload.get("shapes"),
                "template": payload.get("template"),
                "head": payload.get("head")}
    if tool == "model_conformance":
        return {"work": payload.get("work"),
                "ok": payload.get("ok"),
                "agreement": payload.get("agreement"),
                "first_token_agreement": payload.get("first_token_agreement"),
                "early_window": payload.get("early_window"),
                "early_ok": payload.get("early_ok"),
                "min_agreement": payload.get("min_agreement"),
                "exact_prompts": payload.get("exact_prompts"),
                "prompts": payload.get("prompts"),
                "elapsed_s": payload.get("elapsed_s"),
                "warmup_s": payload.get("warmup_s"),
                "note": payload.get("note"),
                "rows": [{k: x.get(k) for k in
                          ("prompt", "ours_text", "hf_text", "matched",
                           "compared", "first_divergence")}
                         for x in payload.get("rows") or []]}
    if tool == "model_sensitivity":
        if payload.get("restored"):
            return payload
        return {"work": payload.get("work"), "ok": payload.get("ok"),
                "scope": payload.get("scope"),
                "streams": len(payload.get("streams") or []),
                "params": payload.get("params"), "seed": payload.get("seed"),
                "prompts": payload.get("prompts"),
                "eps": payload.get("eps"),
                "table": [{k: r.get(k) for k in
                           ("eps", "top1_agreement", "mean_topk_overlap",
                            "worst_max_abs", "mean_abs", "mean_kl")}
                          for r in payload.get("table") or []]}
    if tool == "model_logits":
        return {"work": payload.get("work"), "ok": payload.get("ok"),
                "reason": payload.get("reason"),
                "top1_agreement": payload.get("top1_agreement"),
                "mean_topk_overlap": payload.get("mean_topk_overlap"),
                "worst_max_abs": payload.get("worst_max_abs"),
                "mean_abs": payload.get("mean_abs"),
                "mean_kl": payload.get("mean_kl"),
                "limits": payload.get("limits"),
                "elapsed_s": payload.get("elapsed_s"),
                "note": payload.get("note"),
                "rows": [{k: x.get(k) for k in
                          ("prompt", "top1_text_ours", "top1_text_hf",
                           "top1_match", "topk_overlap", "topk",
                           "max_abs", "mean_abs", "kl_hf_ours")}
                         for x in payload.get("rows") or []]}
    if tool == "model_smoke":
        return {"work": payload.get("work"), "ok": payload.get("ok"),
                "reason": payload.get("reason"),
                "graded": payload.get("graded"),
                "grade": payload.get("grade"),
                "grade_reason": payload.get("grade_reason"),
                "soft_failures": payload.get("soft_failures"),
                "warmup_s": payload.get("warmup_s"),
                "hidden": payload.get("hidden"), "vocab": payload.get("vocab"),
                "layers": payload.get("layers"),
                "elapsed_s": payload.get("elapsed_s"),
                "paths": payload.get("paths"),
                "prompts": [{k: x.get(k) for k in
                             ("kind", "prompt", "text", "deterministic",
                              "nonempty", "expect", "expect_ok", "hard",
                              "soft_fail")}
                            for x in payload.get("prompts") or []]}
    return payload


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
    path = a.get("path") or a.get("model")
    if not path:
        raise ValueError("path is required (alias: model)")
    from model_probe import plan, probe
    p = probe(path, config=a.get("config") or None,
              tmax=int(a.get("tmax", 4096)))
    q = plan(p, target=a.get("target", "hip"))
    return {"probe": p, "plan": q, "blocked": q["blocked"]}


def t_plan(a):
    out = t_probe(a)
    return {"plan": out["plan"], "blocked": out["blocked"]}


def t_convert(a):
    model = a.get("model") or a.get("path")
    out = a.get("out") or a.get("output")
    if not model or not out:
        raise ValueError("model and out are required (aliases: path, output)")
    from model_convert import convert
    return convert(model, out, config=a.get("config") or None,
                   tmax=int(a.get("tmax", 4096)),
                   target=a.get("target", "hip"),
                   layers=str(a.get("layers", "all")),
                   no_head=bool(a.get("no_head")),
                   no_merge=bool(a.get("no_merge")),
                   no_per_layer=bool(a.get("no_per_layer", True)),
                   force=bool(a.get("force")),
                   dry_run=bool(a.get("dry_run")))


def t_build(a):
    work = a.get("work") or a.get("out") or a.get("path")
    snap = a.get("snapshot") or a.get("tokenizer")
    if not work or not snap:
        raise ValueError("work and snapshot are required")
    from model_build import build
    return build(work, snap, target=a.get("target", "hip"),
                 tmax=int(a.get("tmax", 4096)),
                 fused=bool(a.get("fused")),
                 verify=bool(a.get("verify", True)))


def t_smoke(a):
    work = a.get("work") or a.get("out") or a.get("path")
    snap = a.get("snapshot") or a.get("tokenizer")
    if not work or not snap:
        raise ValueError("work and snapshot are required")
    from model_smoke import smoke
    tmax = a.get("tmax")
    return smoke(work, snap, target=a.get("target", "hip"),
                 tmax=int(tmax) if tmax is not None else None,
                 n=int(a.get("n", 24)), fused=bool(a.get("fused")),
                 expect=a.get("expect") or None,
                 paths=bool(a.get("paths")),
                 prompts=a.get("prompts") or None,
                 grade=a.get("grade") or "auto")


def t_graph(a):
    target = a.get("target") or a.get("work") or a.get("path")
    if not target:
        raise ValueError("target is required")
    from model_graph import diff, load_graph
    g = load_graph(target)
    if a.get("diff"):
        return diff(g, load_graph(a["diff"]))
    return g


def t_conformance(a):
    work = a.get("work") or a.get("path")
    snap = a.get("snapshot")
    if not work or not snap:
        raise ValueError("work and snapshot are required")
    from model_conformance import conformance
    return conformance(work, snap, tokens=int(a.get("tokens", 8)),
                       device=a.get("device", "cpu"),
                       dtype=a.get("dtype", "bfloat16"),
                       min_agreement=float(a.get("min_agreement", 0.75)),
                       early_window=int(a.get("early_window", 4)))


def t_logits(a):
    work = a.get("work") or a.get("path")
    snap = a.get("snapshot")
    if not work or not snap:
        raise ValueError("work and snapshot are required")
    from model_logits import logits_conformance
    return logits_conformance(work, snap,
                              prompts=a.get("prompts") or None,
                              topk=int(a.get("topk", 5)),
                              device=a.get("device", "cpu"),
                              dtype=a.get("dtype", "float32"),
                              max_abs=float(a.get("max_abs", 0.02)),
                              max_kl=float(a.get("max_kl", 0.01)),
                              rebuild=bool(a.get("rebuild")))


def t_sensitivity(a):
    work = a.get("work") or a.get("path")
    snap = a.get("snapshot")
    if not work or not snap:
        raise ValueError("work and snapshot are required")
    from model_sensitivity import sweep
    eps = [float(x) for x in str(a.get("eps", "")).split(",") if x.strip()]
    return sweep(work, snap, scope=a.get("scope", "head"),
                 eps_list=eps or None,
                 prompts=a.get("prompts") or None,
                 seed=int(a.get("seed", 0)),
                 topk=int(a.get("topk", 5)),
                 restore_only=bool(a.get("restore")))


HANDLERS = {
    "model_probe": t_probe,
    "model_plan": t_plan,
    "model_convert": t_convert,
    "model_build": t_build,
    "model_smoke": t_smoke,
    "model_graph": t_graph,
    "model_conformance": t_conformance,
    "model_logits": t_logits,
    "model_sensitivity": t_sensitivity,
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
            payload = trim(name, payload, bool(args.get("verbose")))
            # A policy refusal is data. An attempt that failed is an error,
            # otherwise a small model reads ok=false as success.
            err = False
            if isinstance(payload, dict):
                if name in ("model_build", "model_smoke",
                            "model_conformance", "model_logits"):
                    err = not bool(payload.get("ok"))
                elif name == "model_convert":
                    err = (not payload.get("ok")
                           and not payload.get("refused"))
            receipt(name, args, payload if isinstance(payload, dict) else {})
            result(mid, {"content": [{"type": "text",
                                      "text": json.dumps(payload)}],
                         "isError": err})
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
