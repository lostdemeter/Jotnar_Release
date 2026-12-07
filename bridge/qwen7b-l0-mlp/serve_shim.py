#!/usr/bin/env python3
"""OpenAI-compatible endpoint over a Jotnar-emitted T2 artifact.

Serves the full-width Qwen2-7B layer-0 SwiGLU MLP block as a *deterministic
transform*. It is not a language model: attention/ROTARY/BATCH_MATMUL/ARGMAX
are still refused in T2 (see FINDINGS.md B-002..B-004). The point is the
interface + observability: every step returns an exact hash.

  GET  /health
  GET  /v1/models
  GET  /v1/jotnar/state
  POST /v1/chat/completions

Usage: python3 serve_shim.py --build DIR [--port 8765] [--host 0.0.0.0]
"""
import argparse, hashlib, json, math, os, shutil, subprocess, tempfile, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PHI = (1 + 5 ** 0.5) / 2
K, BIAS, NLVL, MB = 512, 32768, 65536, 24
MODEL_ID = "jotnar-qwen2-7b-l0mlp-t2"

ARGS = None
LOCK = threading.Lock()
STATE = {"runs": 0, "last_hash": None, "last_ms": None, "artifact_sha": None}

def encode(vals):
    s = []; e = []; m = []; z = []
    for v in vals:
        a = abs(float(v))
        if a == 0.0:
            s.append(1); e.append(BIAS); m.append(0); z.append(1); continue
        sign = 1 if v >= 0 else -1
        ev = int(round(K * math.log(a + 1e-15) / math.log(PHI))) + BIAS
        ev = max(0, min(NLVL - 1, ev))
        base = PHI ** ((ev - BIAS) / K)
        mm = int(round((a / base - 1.0) * (1 << MB)))
        mm = max(-(1 << MB), min((1 << MB) - 1, mm))
        s.append(sign); e.append(ev); m.append(mm); z.append(0)
    return s, e, m, z

def decode(s, e, m, z):
    return [0.0 if zz else ss * PHI ** ((ee - BIAS) / K) * (1.0 + mm / (1 << MB))
            for ss, ee, mm, zz in zip(s, e, m, z)]

def prompt_vector(prompt, n):
    out = []
    for i in range(n):
        h = hashlib.sha256(f"{prompt}\x00{i}".encode()).digest()
        u = int.from_bytes(h[:8], "big") / float(1 << 64)
        out.append(2.0 * u - 1.0)
    return out

def run_block(prompt):
    import time
    b = ARGS.build
    planes = os.path.join(b, "planes")
    exe = os.path.join(b, "qwen7b_l0_mlp_full")
    n = 3584
    xs, xe, xm, xz = encode(prompt_vector(prompt, n))
    with tempfile.TemporaryDirectory(dir=b) as td:
        # write properly via struct-free numpy-free little-endian
        import struct
        def wi8(p, a): open(p, "wb").write(struct.pack("<%db" % len(a), *a))
        def wi32(p, a): open(p, "wb").write(struct.pack("<%di" % len(a), *a))
        def wu8(p, a): open(p, "wb").write(bytes(a))
        wi8(os.path.join(td, "X.s.bin"), xs); wi32(os.path.join(td, "X.e.bin"), xe)
        wi32(os.path.join(td, "X.m.bin"), xm); wu8(os.path.join(td, "X.z.bin"), xz)
        argv = [exe]
        for nm, src in (("X", td), ("WUP", planes), ("WGATE", planes), ("WDOWN", planes)):
            for p in ("s", "e", "m", "z"):
                argv.append(os.path.join(src, f"{nm}.{p}.bin"))
        outs = {}
        for nm in ("OUT", "Y"):
            for p in ("s", "e", "m", "z"):
                fp = os.path.join(td, f"out_{nm}.{p}.bin"); argv.append(fp); outs[(nm, p)] = fp
        t0 = time.time()
        sub = subprocess.run(argv, capture_output=True)
        ms = int((time.time() - t0) * 1000)
        if sub.returncode != 0:
            raise RuntimeError(f"artifact rc={sub.returncode}: {sub.stderr[:200]!r}")
        import array
        def r8(p): a = array.array("b"); a.frombytes(open(p, "rb").read()); return a.tolist()
        def r32(p): a = array.array("i"); a.frombytes(open(p, "rb").read()); return a.tolist()
        def ru8(p): return list(open(p, "rb").read())
        ys, ye, ym, yz = (r8(outs[("Y", "s")]), r32(outs[("Y", "e")]),
                          r32(outs[("Y", "m")]), ru8(outs[("Y", "z")]))
        planes_bytes = b"".join(open(outs[("Y", p)], "rb").read() for p in ("s", "e", "m", "z"))
        step = hashlib.sha256(planes_bytes).hexdigest()
        yv = decode(ys, ye, ym, yz)
        return step, ms, yv

class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def _send(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def do_GET(self):
        if self.path == "/health":
            return self._send(200, {"status": "ok", "model": MODEL_ID,
                                    "artifact_sha256": STATE["artifact_sha"],
                                    "runs": STATE["runs"], "last_step": STATE["last_hash"],
                                    "last_ms": STATE["last_ms"], "mode": "t2-block"})
        if self.path == "/v1/models":
            return self._send(200, {"object": "list", "data": [
                {"id": MODEL_ID, "object": "model", "owned_by": "jotnar", "created": 0}]})
        if self.path == "/v1/jotnar/state":
            return self._send(200, dict(STATE))
        return self._send(404, {"error": {"message": "not found"}})
    def do_POST(self):
        if self.path.rstrip("/") not in ("/v1/chat/completions",):
            return self._send(404, {"error": {"message": "not found"}})
        ln = int(self.headers.get("Content-Length", 0) or 0)
        try:
            req = json.loads(self.rfile.read(ln) or b"{}")
        except Exception as e:
            return self._send(400, {"error": {"message": f"bad json: {e}"}})
        msgs = req.get("messages") or []
        prompt = "\n".join(m.get("content", "") if isinstance(m.get("content"), str) else
                           " ".join(p.get("text", "") for p in m.get("content", []) if isinstance(p, dict))
                           for m in msgs) or str(req.get("prompt", ""))
        with LOCK:
            try:
                step, ms, yv = run_block(prompt)
            except Exception as e:
                return self._send(500, {"error": {"message": str(e)}})
            STATE["runs"] += 1; STATE["last_hash"] = step; STATE["last_ms"] = ms
        text = (f"[jotnar-t2] artifact={STATE['artifact_sha'][:12]} step={step[:16]} "
                f"ms={ms} Y[0:4]={['%.5f' % v for v in yv[:4]]} "
                f"n=18944 neurons · deterministic transform, not a language model")
        resp = {
            "id": f"chatcmpl-{step[:16]}", "object": "chat.completion", "created": 0,
            "model": MODEL_ID,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                         "finish_reason": "stop"}],
            "usage": {"prompt_tokens": len(prompt.split()), "completion_tokens": 1,
                      "total_tokens": len(prompt.split()) + 1},
            "jotnar": {"step_hash": step, "artifact_sha256": STATE["artifact_sha"], "elapsed_ms": ms},
        }
        if req.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            chunk = {"id": resp["id"], "object": "chat.completion.chunk", "created": 0,
                     "model": MODEL_ID,
                     "choices": [{"index": 0, "delta": {"role": "assistant", "content": text},
                                  "finish_reason": None}]}
            done = {"id": resp["id"], "object": "chat.completion.chunk", "created": 0,
                    "model": MODEL_ID,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
            self.wfile.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")
            self.wfile.write(b"data: " + json.dumps(done).encode() + b"\n\n")
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            return
        return self._send(200, resp)

def main():
    global ARGS
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", required=True)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", default="0.0.0.0")
    ARGS = ap.parse_args()
    exe = os.path.join(ARGS.build, "qwen7b_l0_mlp_full")
    STATE["artifact_sha"] = hashlib.sha256(open(exe, "rb").read()).hexdigest()
    print(f"serving {MODEL_ID} on {ARGS.host}:{ARGS.port} artifact={STATE['artifact_sha'][:12]}", flush=True)
    ThreadingHTTPServer((ARGS.host, ARGS.port), H).serve_forever()

if __name__ == "__main__":
    main()
