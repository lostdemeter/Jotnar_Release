#!/usr/bin/env python3
"""HTTP endpoint for the persistent exact Qwen2-7B worker.

The service is spawned once and stays up. Endpoints:
  GET  /health
  GET  /v1/models
  GET  /v1/jotnar/state
  POST /v1/chat/completions      (synchronous, OpenAI-shaped)
  POST /v1/jotnar/jobs           (async; returns a job id)
  GET  /v1/jotnar/jobs/<id>

The exact lane is fixed at 5-token prepared prompts (p1-p8). Unknown prompt
texts are refused with 400 rather than silently padded.
"""
import argparse
import json
import os
import signal
import subprocess
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
SERVICE = os.path.join(HERE, "qwen_service.py")
SNAP = os.path.expanduser(
    "~/.cache/huggingface/hub/models--Qwen--Qwen2-7B-Instruct/snapshots/"
    "f2826a00ceef68f0f2b946d945ecc0477ce4450c"
)
MODEL = "qwen2-7b-instruct-t2-exact"
PREPARED = {
    "p1": "The capital of France is",
    "p2": "The capital of Japan is",
    "p3": "The capital of Italy is",
    "p4": "The opposite of hot is",
    "p5": "The capital of Norway is",
    "p6": "The capital of Peru is",
    "p7": "The capital of Kenya is",
    "p8": "The capital of Egypt is",
}
TEXT2PID = {v: k for k, v in PREPARED.items()}
JOBS = {}
JOBS_LOCK = threading.Lock()
TOK = None
sys.path.insert(0, HERE)
import qwen_fast as fast  # noqa: E402
MODEL_FAST = "qwen2-7b-instruct-fp16-fast"


def resolve(text):
    t = (text or "").strip()
    if t in PREPARED:
        return t
    return TEXT2PID.get(t)


def clamp_n(v, default=8):
    try:
        n = int(v)
    except Exception:
        n = default
    return max(1, min(8, n))


class Client:
    def __init__(self):
        self.lock = threading.Lock()
        self.ready = threading.Event()
        self.proc = None
        self.log = None
        self.state = "starting"
        self.error = None
        self.last_progress = time.time()
        self.jobs = 0
        self.last_job = None
        self.last_verdict = None

    def start_async(self):
        threading.Thread(target=self._start, daemon=True).start()

    def _start(self):
        try:
            env = dict(os.environ, QWEN_BATCH="8")
            self.proc = subprocess.Popen(
                [sys.executable, SERVICE], stdin=subprocess.PIPE,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                text=True, bufsize=1, env=env, cwd=HERE)
            self.log = open("/tmp/opencode/qwen_http_service.log", "a")
            threading.Thread(target=self._drain, daemon=True).start()
            first = self.proc.stdout.readline().strip()
            if first != "READY":
                self.state = "failed"
                self.error = f"service not ready: {first!r}"
            else:
                self.state = "ready"
        except Exception as e:  # noqa: BLE001
            self.state = "failed"
            self.error = repr(e)
        finally:
            self.ready.set()

    def _drain(self):
        for line in self.proc.stderr:
            self.last_progress = time.time()
            if self.log:
                self.log.write(line)
                self.log.flush()

    def health(self):
        alive = self.proc is not None and self.proc.poll() is None
        return dict(state=self.state if alive else "dead",
                    pid=self.proc.pid if self.proc else None,
                    heartbeat_age_s=round(time.time() - self.last_progress, 1),
                    jobs=self.jobs, last_job=self.last_job,
                    last_verdict=self.last_verdict,
                    error=self.error)

    def request(self, prompt_ids, n, ref="full"):
        if not self.ready.wait(300):
            raise RuntimeError("service not ready within 300s")
        if self.state != "ready":
            raise RuntimeError(self.error or "service failed")
        with self.lock:
            jid = f"http-{uuid.uuid4().hex[:10]}"
            req = dict(id=jid, prompts=prompt_ids, n=n, ref=ref)
            self.proc.stdin.write(json.dumps(req) + "\n")
            self.proc.stdin.flush()
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError("service closed")
            resp = json.loads(line)
            man = json.load(open(f"/tmp/opencode/jobs/service/{jid}/manifest.json"))
            self.jobs += 1
            self.last_job = jid
            self.last_verdict = man.get("verdict")
            return jid, resp, man

    def stop(self):
        try:
            if self.proc and self.proc.poll() is None:
                self.proc.stdin.write('{"cmd":"stop"}\n')
                self.proc.stdin.flush()
                self.proc.wait(timeout=5)
        except Exception:
            pass
        try:
            if self.proc and self.proc.poll() is None:
                self.proc.kill()
        except Exception:
            pass


class FastLane:
    def __init__(self):
        self.lock = threading.Lock()
        self.loaded = threading.Event()
        self.state = "starting"
        self.error = None
        self.tok = None
        self.model = None

    def start_async(self):
        threading.Thread(target=self._load, daemon=True).start()

    def _load(self):
        try:
            self.tok, self.model = fast.load("fp16")
            self.state = "ready"
        except Exception as e:  # noqa: BLE001
            self.state = "failed"
            self.error = repr(e)
        finally:
            self.loaded.set()

    def health(self):
        return dict(state=self.state, error=self.error)

    def generate(self, text, n):
        if not self.loaded.wait(300):
            raise RuntimeError("fast lane not ready")
        if self.state != "ready":
            raise RuntimeError(self.error or "fast lane failed")
        with self.lock:
            return fast.generate(self.model, self.tok, text, n, "full")


FAST = FastLane()
CLIENT = Client()


def run_async_job(jid, pid, n):
    try:
        sjid, resp, man = CLIENT.request([pid] * 8, n, "full")
        out = f"/tmp/opencode/jobs/http/{jid}/manifest.json"
        os.makedirs(os.path.dirname(out), exist_ok=True)
        json.dump(man, open(out, "w"), indent=1)
        toks = man["prompts"]["s0"]["t2"]
        with JOBS_LOCK:
            JOBS[jid].update(state="done", verdict=man.get("verdict"),
                             tokens=toks, text=TOK.decode(toks),
                             manifest=out, service_job=sjid)
    except Exception as e:  # noqa: BLE001
        with JOBS_LOCK:
            JOBS[jid].update(state="failed", error=repr(e))


def run_async_fast(jid, text, n):
    try:
        pid = resolve(text)
        prompt_text = PREPARED[pid] if pid is not None else text
        toks, content = FAST.generate(prompt_text, n)
        refmatch = None
        ref = "none"
        if pid is not None and n <= 8:
            r = json.load(open(f"/tmp/opencode/hf_greedy_full_{pid}.json"))["generated"][5:5 + n]
            refmatch = toks == r
            ref = "HF f32 full forward"
        man = dict(lane="fast", state="done", dtype="fp16", protocol="full",
                   prompt=prompt_text, pid=pid, tokens=toks, text=content, n=n,
                   reference=ref, match=refmatch,
                   verdict=("pass" if refmatch else "unverified"))
        out = f"/tmp/opencode/jobs/http/{jid}/manifest.json"
        os.makedirs(os.path.dirname(out), exist_ok=True)
        json.dump(man, open(out, "w"), indent=1)
        with JOBS_LOCK:
            JOBS[jid].update(state="done", verdict=man["verdict"], tokens=toks,
                             text=content, manifest=out, match=refmatch)
    except Exception as e:  # noqa: BLE001
        with JOBS_LOCK:
            JOBS[jid].update(state="failed", error=repr(e))


class Handler(BaseHTTPRequestHandler):
    def _json(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass

    def do_GET(self):
        ex = CLIENT.health()
        fs = FAST.health()
        ready = ex["state"] == "ready" and fs["state"] == "ready"
        if self.path == "/health":
            return self._json(200 if ready else 503,
                              dict(status="ok" if ready else "starting",
                                   exact=ex, fast=fs))
        if self.path == "/v1/models":
            return self._json(200, dict(
                object="list",
                data=[dict(id=MODEL, object="model", owned_by="jotnar",
                           created=int(time.time())),
                      dict(id=MODEL_FAST, object="model", owned_by="jotnar",
                           created=int(time.time()))]))
        if self.path == "/v1/jotnar/state":
            return self._json(200, dict(exact=ex, fast=fs,
                                        prepared=sorted(PREPARED),
                                        jobs=len(JOBS)))
        if self.path.startswith("/v1/jotnar/jobs/"):
            jid = self.path.rsplit("/", 1)[-1]
            with JOBS_LOCK:
                job = JOBS.get(jid)
            if job is None:
                return self._json(404, dict(error="unknown job"))
            return self._json(200, job)
        return self._json(404, dict(error="not found"))

    def do_POST(self):
        n = int(self.headers.get("Content-Length", "0"))
        try:
            body = json.loads(self.rfile.read(n) or b"{}")
        except Exception:
            return self._json(400, dict(error="bad json"))
        if self.path == "/v1/jotnar/jobs":
            text = body.get("prompt", "")
            lane = body.get("lane", "fast")
            jid = f"job-{uuid.uuid4().hex[:10]}"
            if lane == "exact":
                pid = resolve(text)
                if pid is None:
                    return self._json(400, dict(
                        error="exact lane supports the prepared set",
                        prepared=sorted(PREPARED)))
                nn = clamp_n(body.get("n", body.get("max_tokens", 8)))
                with JOBS_LOCK:
                    JOBS[jid] = dict(id=jid, state="queued", lane="exact",
                                     prompt=pid, n=nn, created=int(time.time()))
                threading.Thread(target=run_async_job, args=(jid, pid, nn),
                                 daemon=True).start()
            else:
                try:
                    nn = max(1, min(32, int(body.get("n", body.get("max_tokens", 8)))))
                except Exception:
                    nn = 8
                with JOBS_LOCK:
                    JOBS[jid] = dict(id=jid, state="queued", lane="fast",
                                     prompt=text, n=nn, created=int(time.time()))
                threading.Thread(target=run_async_fast, args=(jid, text, nn),
                                 daemon=True).start()
            return self._json(202, dict(id=jid, state="queued",
                                        status_url=f"/v1/jotnar/jobs/{jid}"))
        if self.path == "/v1/chat/completions":
            if "messages" in body:
                text = body["messages"][-1].get("content", "")
            else:
                text = body.get("prompt", "")
            lane = body.get("lane", "fast")
            if lane == "exact":
                pid = resolve(text)
                if pid is None:
                    return self._json(400, dict(
                        error="exact lane supports the prepared set",
                        prepared=sorted(PREPARED)))
                nn = clamp_n(body.get("max_tokens", 8))
                try:
                    sjid, resp, man = CLIENT.request([pid] * 8, nn, "full")
                except Exception as e:  # noqa: BLE001
                    return self._json(503, dict(error=repr(e)))
                toks = man["prompts"]["s0"]["t2"]
                content = TOK.decode(toks)
                man_path = f"/tmp/opencode/jobs/service/{sjid}/manifest.json"
                return self._json(200, dict(
                    id=f"chatcmpl-{sjid}", object="chat.completion",
                    created=int(time.time()), model=MODEL,
                    choices=[dict(index=0,
                                  message=dict(role="assistant", content=content),
                                  finish_reason="stop")],
                    usage=dict(prompt_tokens=5, completion_tokens=len(toks),
                               total_tokens=5 + len(toks)),
                    jotnar=dict(lane="exact", job=sjid, tokens=toks,
                                verdict=man.get("verdict"), manifest=man_path)))
            try:
                nn = max(1, min(32, int(body.get("max_tokens", 8))))
            except Exception:
                nn = 8
            pid = resolve(text)
            prompt_text = PREPARED[pid] if pid is not None else text
            try:
                toks, content = FAST.generate(prompt_text, nn)
            except Exception as e:  # noqa: BLE001
                return self._json(503, dict(error=repr(e)))
            jid = f"fast-{uuid.uuid4().hex[:10]}"
            refmatch = None
            ref = "none"
            if pid is not None and nn <= 8:
                r = json.load(open(f"/tmp/opencode/hf_greedy_full_{pid}.json"))["generated"][5:5 + nn]
                refmatch = toks == r
                ref = "HF f32 full forward"
            man = dict(lane="fast", state="done", dtype="fp16", protocol="full",
                       prompt=prompt_text, pid=pid, tokens=toks, text=content, n=nn,
                       reference=ref, match=refmatch,
                       verdict=("pass" if refmatch else "unverified"))
            out = f"/tmp/opencode/jobs/http/{jid}/manifest.json"
            os.makedirs(os.path.dirname(out), exist_ok=True)
            json.dump(man, open(out, "w"), indent=1)
            ptoks = len(TOK.encode(prompt_text))
            return self._json(200, dict(
                id=f"chatcmpl-{jid}", object="chat.completion",
                created=int(time.time()), model=MODEL_FAST,
                choices=[dict(index=0,
                              message=dict(role="assistant", content=content),
                              finish_reason="stop")],
                usage=dict(prompt_tokens=ptoks, completion_tokens=len(toks),
                           total_tokens=ptoks + len(toks)),
                jotnar=dict(lane="fast", tokens=toks, match=refmatch,
                            verdict=man["verdict"], manifest=out)))
        return self._json(404, dict(error="not found"))


def main():
    global TOK
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8770)
    ap.add_argument("--host", default="127.0.0.1")
    a = ap.parse_args()
    from transformers import AutoTokenizer
    TOK = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)
    srv = ThreadingHTTPServer((a.host, a.port), Handler)
    CLIENT.start_async()
    FAST.start_async()

    def _sig(*_):
        CLIENT.stop()
        os._exit(0)
    signal.signal(signal.SIGTERM, _sig)
    signal.signal(signal.SIGINT, _sig)
    print(f"LISTEN {a.host}:{a.port}", flush=True)
    try:
        srv.serve_forever()
    finally:
        CLIENT.stop()
        srv.server_close()


if __name__ == "__main__":
    main()
