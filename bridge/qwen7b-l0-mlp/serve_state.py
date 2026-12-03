#!/usr/bin/env python3
"""Read-only status endpoint for a running model job (Hermes hook).

  GET /v1/jotnar/state   status.json + last trace records + manifest (if sealed)
  GET /v1/jotnar/trace   full per-layer trace
  GET /health            compact liveness
"""
import argparse, json, os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

JOB = "/tmp/opencode/jobs/chain"

def read(p):
    try:
        with open(p) as f: return json.load(f)
    except Exception:
        return None

def tail_lines(p, n):
    try:
        with open(p) as f: lines = f.readlines()
        return [json.loads(x) for x in lines[-n:] if x.strip()]
    except Exception:
        return []

class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def send(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        status = read(os.path.join(JOB, "status.json"))
        if self.path == "/v1/jotnar/state":
            return self.send(200, {"status": status,
                                   "trace_tail": tail_lines(os.path.join(JOB, "trace.jsonl"), 5),
                                   "manifest": read(os.path.join(JOB, "manifest.json"))})
        if self.path == "/v1/jotnar/trace":
            return self.send(200, {"trace": tail_lines(os.path.join(JOB, "trace.jsonl"), 1000)})
        if self.path == "/health":
            st = status or {}
            return self.send(200, {"state": st.get("state"), "layer": st.get("layer"),
                                   "heartbeat_at": st.get("heartbeat_at"),
                                   "last_hash": st.get("last_hash"), "verdict": st.get("verdict")})
        return self.send(404, {"error": "not found"})

def main():
    global JOB
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8768)
    ap.add_argument("--job", default=JOB)
    ap.add_argument("--host", default="0.0.0.0")
    a = ap.parse_args(); JOB = a.job
    print(f"state endpoint on {a.host}:{a.port} job={JOB}", flush=True)
    ThreadingHTTPServer((a.host, a.port), H).serve_forever()

if __name__ == "__main__":
    main()
