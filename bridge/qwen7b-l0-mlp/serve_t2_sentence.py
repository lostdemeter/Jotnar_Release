#!/usr/bin/env python3
"""OpenAI-compatible endpoint over the compiled T2 sentence binary.

The tiny byte model (D=64, 2 blocks, 4 heads, context 16, vocab 256) is
non-causal; generation slides a 16-byte window and takes the argmax of the
last position's logits. This is a real end-to-end run of the T2 graph, not a
chat assistant.

  GET  /health
  GET  /v1/models
  POST /v1/chat/completions   (JSON or SSE)

Usage: python3 serve_t2_sentence.py [--port 8766] [--steps 24]
"""
import argparse, hashlib, json, math, subprocess, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import numpy as np

ROOT = Path("/home/balrog/Documents/OpenCode/jotnar_staging")
sys.path.insert(0, str(ROOT / "scripts"))
import model_common as mc

BASE = Path("/tmp/opencode/build_sentence")
EXE = BASE / "sentence_t2"
MAN = json.load(open(BASE / "sentence_t2.manifest.json"))
PL = Path("/tmp/opencode/decode/planes"); PL.mkdir(parents=True, exist_ok=True)
PHI = (1 + 5 ** 0.5) / 2; BIAS = 32768; K = 512; MB = 24; NLVL = 65536
MODEL_ID = "jotnar-t2-tiny-byte"
LOCK = threading.Lock()
STATE = {"runs": 0, "last_step": None, "last_ms": None, "artifact_sha": None}
ARGS = None

def encode(vals):
    s = []; e = []; m = []; z = []
    for v in np.asarray(vals, np.float64).reshape(-1):
        a = abs(float(v))
        if a == 0.0:
            s.append(1); e.append(BIAS); m.append(0); z.append(1); continue
        sign = 1 if v >= 0 else -1
        ev = int(math.floor(K * math.log(a + 1e-15) / math.log(PHI) + 0.5)) + BIAS
        ev = max(0, min(NLVL - 1, ev))
        base = PHI ** ((ev - BIAS) / K)
        mm = int(math.floor((a / base - 1.0) * (1 << MB) + 0.5))
        mm = max(-(1 << MB), min((1 << MB) - 1, mm))
        s.append(sign); e.append(ev); m.append(mm); z.append(0)
    return s, e, m, z

def wstream(name, vals, sub=""):
    s, e, m, z = encode(vals)
    for suf, arr, dt in (("s", s, np.int8), ("e", e, np.int32), ("m", m, np.int32), ("z", z, np.uint8)):
        np.asarray(arr, dt).tofile(str(PL / f"{sub}{name}.{suf}.bin"))

def read_logits():
    s = np.fromfile(PL / "out_LOGITS.s.bin", np.int8)
    e = np.fromfile(PL / "out_LOGITS.e.bin", np.int32)
    m = np.fromfile(PL / "out_LOGITS.m.bin", np.int32)
    z = np.fromfile(PL / "out_LOGITS.z.bin", np.uint8)
    v = s.astype(np.float64) * PHI ** ((e.astype(np.int64) - BIAS) / K) * (1.0 + m.astype(np.float64) / (2 ** MB))
    v = np.where(z != 0, 0.0, v)
    return v.reshape(16, 256)

def weights_ready(cp):
    def wv(name):
        b = name[1]; rest = name[2:]
        return cp["tensors"][f"block{b}.{rest}"]
    for name in MAN["inputs"]:
        if name == "X":
            continue
        vals = cp["tensors"]["final_norm"] if name == "FN" else (cp["tensors"]["head"] if name == "HEAD" else wv(name))
        wstream(name, vals)

def run_window(ctx, cp):
    X = cp["tensors"]["embedding"][ctx].astype(np.float64)
    pos = cp["tensors"].get("position_embedding")
    if pos is not None:
        X = X + pos[:16].astype(np.float64)
    wstream("X", X)
    argv = [str(EXE)]
    for name in MAN["inputs"]:
        for p in ("s", "e", "m", "z"):
            argv.append(str(PL / f"{name}.{p}.bin"))
    for p in ("s", "e", "m", "z"):
        argv.append(str(PL / f"out_LOGITS.{p}.bin"))
    t0 = time.time()
    r = subprocess.run(argv, capture_output=True)
    if r.returncode != 0:
        raise RuntimeError(f"binary rc={r.returncode}: {r.stderr[:200]}")
    lg = read_logits()
    planes = b"".join(open(PL / f"out_LOGITS.{p}.bin", "rb").read() for p in ("s", "e", "m", "z"))
    return lg, hashlib.sha256(planes).hexdigest(), int((time.time() - t0) * 1000)

def generate(prompt_bytes, steps, cp):
    ctx = list(prompt_bytes[-16:]) if prompt_bytes else [0]
    ctx = [0] * (16 - len(ctx)) + ctx
    out = []; hashes = []
    for _ in range(steps):
        lg, h, _ = run_window(ctx, cp)
        nxt = int(np.argmax(lg[-1]))
        out.append(nxt); hashes.append(h[:12]); ctx = (ctx + [nxt])[-16:]
    return out, hashes

class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def _send(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
    def do_GET(self):
        if self.path == "/health":
            return self._send(200, {"status": "ok", "model": MODEL_ID, "artifact_sha256": STATE["artifact_sha"],
                                    "runs": STATE["runs"], "last_step": STATE["last_step"], "last_ms": STATE["last_ms"]})
        if self.path == "/v1/models":
            return self._send(200, {"object": "list", "data": [{"id": MODEL_ID, "object": "model", "owned_by": "jotnar", "created": 0}]})
        return self._send(404, {"error": {"message": "not found"}})
    def do_POST(self):
        if self.path.rstrip("/") != "/v1/chat/completions":
            return self._send(404, {"error": {"message": "not found"}})
        ln = int(self.headers.get("Content-Length", 0) or 0)
        try:
            req = json.loads(self.rfile.read(ln) or b"{}")
        except Exception as e:
            return self._send(400, {"error": {"message": f"bad json: {e}"}})
        msgs = req.get("messages") or []
        text = "\n".join(m.get("content", "") for m in msgs if isinstance(m.get("content"), str)) or str(req.get("prompt", ""))
        pb = text.encode("latin-1", "replace")
        with LOCK:
            t0 = time.time()
            try:
                out, hashes = generate(pb, ARGS.steps, ARGS.cp)
            except Exception as e:
                return self._send(500, {"error": {"message": str(e)}})
            ms = int((time.time() - t0) * 1000)
            STATE["runs"] += 1; STATE["last_step"] = hashes[-1] if hashes else None; STATE["last_ms"] = ms
        reply = bytes(out).decode("latin-1")
        payload = {"id": f"chatcmpl-{STATE['runs']}", "object": "chat.completion", "created": 0, "model": MODEL_ID,
                   "choices": [{"index": 0, "message": {"role": "assistant", "content": reply}, "finish_reason": "stop"}],
                   "usage": {"prompt_tokens": len(pb), "completion_tokens": len(out), "total_tokens": len(pb) + len(out)},
                   "jotnar": {"artifact_sha256": STATE["artifact_sha"], "steps": hashes, "elapsed_ms": ms}}
        if req.get("stream"):
            self.send_response(200); self.send_header("Content-Type", "text/event-stream")
            self.send_header("Connection", "close"); self.end_headers()
            chunk = {"id": payload["id"], "object": "chat.completion.chunk", "created": 0, "model": MODEL_ID,
                     "choices": [{"index": 0, "delta": {"role": "assistant", "content": reply}, "finish_reason": None}]}
            self.wfile.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")
            self.wfile.write(b"data: [DONE]\n\n"); self.wfile.flush(); return
        return self._send(200, payload)

def main():
    global ARGS
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8766)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--steps", type=int, default=24)
    ARGS = ap.parse_args()
    ARGS.cp = mc.load_checkpoint(ROOT / "demos/model-block/trained")
    weights_ready(ARGS.cp)
    STATE["artifact_sha"] = hashlib.sha256(EXE.read_bytes()).hexdigest()
    print(f"serving {MODEL_ID} on {ARGS.host}:{ARGS.port} artifact={STATE['artifact_sha'][:12]}", flush=True)
    ThreadingHTTPServer((ARGS.host, ARGS.port), H).serve_forever()

if __name__ == "__main__":
    main()
