#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Longboat server: an OpenAI-shaped endpoint over the Jotnar agent loop.

Shape follows bridge/qwen7b-l0-mlp/qwen_http.py (the W3 two-lane endpoint):

  GET  /health
  GET  /v1/models
  POST /v1/chat/completions      OpenAI-shaped, plus a `jotnar` extension
  GET  /jotnar/turns/<id>        the full record for one turn

The honesty rule is the point of this server, so it is enforced in code, not
in prose:

  * the verdict is derived from the gate's own JSON (ok fields), never from the
    model's words;
  * a turn that calls no gate tool is `unverified`, always;
  * `mode=passthrough` is `unverified` by construction;
  * a failing gate returns HTTP 422 with the gate's text, not a smoothed answer.

Stdlib only (http.server + urllib), because the deploy target has no pip.

Concurrency: the MCP is stdio JSON-RPC, one process per client, so requests
borrow from a fixed pool. Ollama backends are stateless HTTP and are shared;
the resident Jotnar backend is not thread-safe and is serialised behind a lock.
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import sys
import threading
import time
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .agent import SYSTEM, MCPClient, parse_ok, run_model_loop

GATE_TOOLS = {"check", "verify", "run", "certify"}
WRITE_TOOLS = {"certify", "publish"}

MODES = ("passthrough", "agent", "exact")


# --------------------------------------------------------------------------
# verdict derivation
# --------------------------------------------------------------------------
def derive_verdict(calls):
    """Return (verdict, reason) from gate output only.

    `unverified` is the default and the honest answer whenever the evidence is
    absent or unparseable. The model's prose is never consulted.
    """
    gate = [c for c in calls
            if c.get("server") == "jotnar" and c.get("tool") in GATE_TOOLS]
    if not gate:
        return "unverified", "no gate tool was called"

    oks = [(c["tool"], parse_ok(c.get("text") or "")) for c in gate]
    if any(o is False for _, o in oks):
        failed = [t for t, o in oks if o is False]
        return "fail", "gate returned ok=false for: " + ", ".join(failed)
    if all(o is True for _, o in oks):
        ran = ", ".join(t for t, _ in oks)
        return "pass", "every gate call returned ok=true: " + ran
    return "unverified", "gate output was not parseable"


def derive_tools(calls):
    return [{"server": c.get("server"), "tool": c.get("tool"),
             "isError": bool(c.get("isError")),
             "ok": parse_ok(c.get("text") or "")}
            for c in calls]


# --------------------------------------------------------------------------
# MCP pool
# --------------------------------------------------------------------------
class MCPPool:
    """A bounded pool of stdio MCP clients.

    Each borrow is exclusive: the client is a process with a request counter and
    a single stdout, so two threads on one client would interleave replies.
    """

    def __init__(self, binary, root, out, published, max_workers=2):
        self.args = (str(binary), str(root), str(out), str(published))
        self.max_workers = max(1, int(max_workers))
        self._idle = queue.Queue()
        self._created = 0
        self._lock = threading.Lock()
        self._all = []
        self.instructions = ""

    def _new(self):
        client = MCPClient(*self.args)
        info, tools = client.init()
        if not self.instructions:
            self.instructions = client.instructions or ""
        self._all.append(client)
        return client, info, tools

    def warm(self, n=1):
        with self._lock:
            while self._created < min(n, self.max_workers):
                client, info, tools = self._new()
                self._created += 1
                self._idle.put(client)
        return self

    def borrow(self):
        try:
            return self._idle.get_nowait()
        except queue.Empty:
            pass
        with self._lock:
            if self._created < self.max_workers:
                client, _, _ = self._new()
                self._created += 1
                return client
        # saturated: wait for one to come back
        return self._idle.get(timeout=600)

    def give_back(self, client):
        self._idle.put(client)

    def tool_names(self):
        client = self.borrow()
        try:
            return sorted(client.tool_names)
        finally:
            self.give_back(client)

    def close(self):
        for c in self._all:
            try:
                c.close()
            except Exception:
                pass


# --------------------------------------------------------------------------
# backends
# --------------------------------------------------------------------------
def make_backend(cfg):
    from .backends import create
    return create(cfg)


class Server:
    def __init__(self, cfg):
        self.cfg = cfg
        self.backend = make_backend(cfg)
        self.backend_lock = threading.Lock()
        self.pool = MCPPool(cfg.mcp, cfg.root, cfg.out, cfg.published,
                            cfg.max_workers).warm(1)
        self.workspace = Path(cfg.workspace).expanduser()
        (self.workspace / "turns").mkdir(parents=True, exist_ok=True)
        self.started = time.time()
        self.model_id = self._model_id(cfg)
        self.turns = {}
        self.profile = getattr(cfg, "profile_obj", None)

    def _model_id(self, cfg):
        if cfg.backend == "ollama":
            return cfg.ollama_model
        return "jotnar-native"

    # -- one turn ---------------------------------------------------------
    def run_turn(self, body):
        mode = (body.get("mode") or self.cfg.mode or "agent").lower()
        if mode not in MODES:
            return 400, {"error": f"unknown mode {mode!r}", "modes": list(MODES)}

        messages = body.get("messages") or []
        if not messages and isinstance(body.get("prompt"), str):
            messages = [{"role": "user", "content": body["prompt"]}]
        # exact mode is driven by a caller-supplied graph, not by chat turns
        if mode != "exact" and not messages:
            return 400, {"error": "messages[] or prompt is required"}

        user = ""
        for m in reversed(messages):
            if m.get("role") == "user":
                user = m.get("content") or ""
                break
        n = int(body.get("max_tokens") or self.cfg.n)
        steps = int(body.get("steps") or self.cfg.steps)

        turn_id = "turn-" + uuid.uuid4().hex[:10]
        rec = {"id": turn_id, "mode": mode, "created": int(time.time()),
               "model": self.model_id, "request": body, "calls": []}

        try:
            if mode == "exact" and not body.get("listing_path"):
                rec["verdict"] = "unverified"
                rec["reason"] = ("mode=exact needs an explicit listing_path; "
                                 "the server will not synthesise a graph")
                return 400, {"error": rec["reason"],
                             "hint": "send listing_path (and payload_path) or "
                                     "use mode=agent"}

            if mode == "passthrough":
                text = self._chat(messages, n)
                verdict, reason, calls = "unverified", "passthrough: no gate ran", []
            elif mode == "exact":
                text, verdict, reason, calls = self._exact(body, n)
            else:
                text, calls = self._agent(user, n, steps,
                                          body.get("require") or [])
                verdict, reason = derive_verdict(calls)

        except Exception as e:  # noqa: BLE001
            rec.update(verdict="unverified", reason=f"server error: {e!r}",
                       traceback=traceback.format_exc())
            self._save(rec)
            return 503, {"error": repr(e)}

        rec.update(content=text, verdict=verdict, reason=reason,
                   tools=derive_tools(calls))
        self._save(rec)

        payload = {
            "id": "chatcmpl-" + turn_id,
            "object": "chat.completion",
            "created": rec["created"],
            "model": f"{self.model_id}@{mode}",
            "choices": [{"index": 0,
                         "message": {"role": "assistant", "content": text},
                         "finish_reason": "stop"}],
            "jotnar": {"mode": mode, "turn": turn_id, "verdict": verdict,
                       "reason": reason, "tools": rec["tools"],
                       "record": f"/jotnar/turns/{turn_id}"},
        }
        # 422 for a gate that said no: the caller must not read it as success.
        status = 422 if (mode != "passthrough" and verdict == "fail") else 200
        return status, payload

    def _chat(self, messages, n):
        if hasattr(self.backend, "generate_chat"):
            return self.backend.generate_chat(messages, n=n)
        # token lane: render a template-free prompt from the messages
        prompt = "\n\n".join(f"{m.get('role')}: {m.get('content')}"
                             for m in messages)
        with self.backend_lock:
            toks = self.backend.generate_tokens(prompt, n=n)
            return self._decode(toks)

    def _decode(self, toks):
        tok = getattr(self.backend, "tok", None)
        if tok is not None:
            return tok.decode(toks, skip_special_tokens=True)
        return " ".join(str(t) for t in toks)

    def _agent(self, user, n, steps, require):
        client = self.pool.borrow()
        try:
            system = SYSTEM
            final, calls = run_model_loop(self.backend, None, client, system,
                                          user, n, steps,
                                          required=list(require) or None,
                                          model=None, bindings=None)
            return final, calls
        finally:
            self.pool.give_back(client)

    def _exact(self, body, n):
        """Caller supplied the graph: gate it and report the gate's verdict."""
        client = self.pool.borrow()
        try:
            args = {"listing_path": body["listing_path"]}
            if body.get("payload_path"):
                args["payload_path"] = body["payload_path"]
            if body.get("outputs"):
                args["outputs"] = body["outputs"]
            tool = body.get("gate_tool") or ("run" if body.get("payload_path")
                                             else "verify")
            res = client.call(tool, args)
            calls = [{"server": "jotnar", "tool": tool,
                      "isError": res["isError"], "text": res["text"]}]
            verdict, reason = derive_verdict(calls)
            return res["text"], verdict, reason, calls
        finally:
            self.pool.give_back(client)

    def _save(self, rec):
        self.turns[rec["id"]] = rec
        p = self.workspace / "turns" / f"{rec['id']}.json"
        p.write_text(json.dumps(rec, indent=1) + "\n")


# --------------------------------------------------------------------------
# HTTP
# --------------------------------------------------------------------------
def make_handler(server, cfg):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            print("HTTP", self.address_string(), fmt % args, flush=True)

        def _json(self, code, obj):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(body)

        def _sse(self, payload):
            # A streaming chunk carries `delta`, not `message`. Emitting the
            # completion body here would parse as delta=None in the OpenAI SDK:
            # valid SSE, but not a valid stream chunk.
            ch = payload["choices"][0]
            chunk = {
                "id": payload["id"],
                "object": "chat.completion.chunk",
                "created": payload["created"],
                "model": payload["model"],
                "choices": [{"index": 0,
                             "delta": {"role": "assistant",
                                       "content": ch["message"]["content"]},
                             "finish_reason": ch.get("finish_reason") or "stop"}],
            }
            if "jotnar" in payload:
                chunk["jotnar"] = payload["jotnar"]
            body = ("data: " + json.dumps(chunk) + "\n\n").encode()
            end = b"data: [DONE]\n\n"
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Content-Length", str(len(body) + len(end)))
            self.end_headers()
            self.wfile.write(body)
            self.wfile.write(end)

        def do_OPTIONS(self):
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Headers", "*")
            self.send_header("Access-Control-Allow-Methods", "POST, GET, OPTIONS")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self):
            if self.path == "/health":
                body = {
                    "status": "ok",
                    "uptime_s": round(time.time() - server.started, 1),
                    "backend": cfg.backend,
                    "model": server.model_id,
                    "toolchain": {
                        "mcp": str(cfg.mcp),
                        "registry_note": "call explain/ops for the live table",
                    },
                }
                if server.profile:
                    conf = server.profile.get("conformance") or {}
                    body["profile"] = {"name": server.profile.get("name"),
                                       "conformance": conf.get("score"),
                                       "measured": conf.get("measured")}
                return self._json(200, body)
            if self.path == "/v1/models":
                now = int(time.time())
                data = [{"id": f"{server.model_id}@{m}", "object": "model",
                         "created": now, "owned_by": "longboat/mode=" + m,
                         "jotnar": {"mode": m,
                                    "verdict": ("unverified" if m == "passthrough"
                                                else "gate-derived")}}
                        for m in MODES]
                return self._json(200, {"object": "list", "data": data})
            if self.path.startswith("/jotnar/turns/"):
                tid = self.path.rsplit("/", 1)[-1]
                rec = server.turns.get(tid)
                if rec is None:
                    p = server.workspace / "turns" / f"{tid}.json"
                    if p.exists():
                        rec = json.loads(p.read_text())
                if rec is None:
                    return self._json(404, {"error": "no such turn", "id": tid})
                return self._json(200, rec)
            return self._json(404, {"error": "not found", "path": self.path})

        def do_POST(self):
            n = int(self.headers.get("Content-Length", "0") or 0)
            raw = self.rfile.read(n) if n else b"{}"
            try:
                body = json.loads(raw or b"{}")
            except Exception:
                return self._json(400, {"error": "bad json"})

            if self.path != "/v1/chat/completions":
                return self._json(404, {"error": "not found", "path": self.path})

            status, payload = server.run_turn(body)
            if body.get("stream") and status == 200:
                # one-chunk SSE: valid for clients that default to streaming
                return self._sse(payload)
            return self._json(status, payload)

    return H


def main():
    ap = argparse.ArgumentParser(description="Longboat: OpenAI-shaped Jotnar agent")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--backend", default="ollama", choices=["ollama", "jotnar"])
    ap.add_argument("--ollama-host", default=os.environ.get(
        "OLLAMA_HOST", "http://127.0.0.1:11434"))
    ap.add_argument("--ollama-model", default=os.environ.get(
        "OLLAMA_MODEL", "qwen4:35b-a3b"))
    ap.add_argument("--num-ctx", type=int, default=0)
    ap.add_argument("--think", action="store_true")
    ap.add_argument("--mcp", default=str(Path.home() / "longboat/bin/jotnar-mcp-v2"))
    ap.add_argument("--root", default=str(Path.home() / "longboat/jotnar-root"))
    ap.add_argument("--out", default=str(Path.home() / "longboat/runs"))
    ap.add_argument("--published", default=str(Path.home() / "longboat/published"))
    ap.add_argument("--workspace", default=str(Path.home() / "longboat/server"))
    ap.add_argument("--max-workers", type=int, default=2)
    ap.add_argument("--mode", default="agent", choices=list(MODES))
    ap.add_argument("--profile", default="",
                    help="load model settings and the measured conformance "
                         "record from a profile (name or path)")
    ap.add_argument("--n", type=int, default=384)
    ap.add_argument("--steps", type=int, default=8)
    cfg = ap.parse_args()

    profile = None
    if cfg.profile:
        from . import profiles
        profile, ppath = profiles.resolve(cfg.profile)
        profiles.as_config(profile, cfg)
        conf = profile.get("conformance") or {}
        print(f"profile: {profile.get('name')} ({ppath}) "
              f"conformance={conf.get('score')}", flush=True)
        probs = profiles.problems(profile)
        if probs:
            print("  WARNING: profile is incomplete: " + "; ".join(probs),
                  flush=True)
    cfg.profile_obj = profile

    server = Server(cfg)
    print(f"longboat server: backend={cfg.backend} model={server.model_id} "
          f"mcp={cfg.mcp} mode={cfg.mode}", flush=True)
    print(f"  listening on http://{cfg.host}:{cfg.port}", flush=True)
    httpd = ThreadingHTTPServer((cfg.host, cfg.port), make_handler(server, cfg))
    httpd.daemon_threads = True
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.pool.close()


if __name__ == "__main__":
    main()
