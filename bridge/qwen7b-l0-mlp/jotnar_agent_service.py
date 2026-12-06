#!/usr/bin/env python3
"""Resident Jotnar agent service: one warm model for the whole task suite."""
import argparse
import json
import os
import signal
import socket
import sys
from pathlib import Path

from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from precision_probe import SNAP  # noqa: E402
from jotnar_backend import JotnarBackend  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--socket", required=True)
    ap.add_argument("--stats", default="/tmp/opencode/jobs/jotnar_agent_stats.json")
    ap.add_argument("--run", default="")
    ap.add_argument("--io", default="")
    ap.add_argument("--tmax", type=int, default=4096)
    ap.add_argument("--prefill", default="")
    ap.add_argument("--prefill-1024", default="")
    ap.add_argument("--prefill-2048", default="")
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)
    be = JotnarBackend(run=a.run or None, io=a.io or None, tmax=a.tmax, tok=tok,
                       prefill=a.prefill or None,
                       prefill_1024=a.prefill_1024 or None,
                       prefill_2048=a.prefill_2048 or None)
    written = [False]

    def write_stats():
        if written[0]:
            return
        written[0] = True
        Path(a.stats).parent.mkdir(parents=True, exist_ok=True)
        Path(a.stats).write_text(json.dumps(be.stats(), indent=1) + "\n")

    def stop(*_):
        write_stats()
        try:
            os.unlink(a.socket)
        except OSError:
            pass
        sys.exit(0)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)

    try:
        os.unlink(a.socket)
    except FileNotFoundError:
        pass
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.bind(a.socket)
    s.listen(8)
    print(f"READY {a.socket} warmup={be.warmup_s:.2f}s tmax={be.tmax}", flush=True)
    try:
        while True:
            conn, _ = s.accept()
            try:
                data = b""
                while not data.endswith(b"\n"):
                    chunk = conn.recv(65536)
                    if not chunk:
                        break
                    data += chunk
                req = json.loads(data.decode())
                toks = be.generate_tokens(
                    req.get("prompt", ""), int(req.get("n", 64)),
                    req.get("stops", []))
                conn.sendall((json.dumps({"tokens": toks, "stats": be.stats()})
                              + "\n").encode())
            except Exception as e:
                try:
                    conn.sendall((json.dumps({"error": str(e)}) + "\n").encode())
                except Exception:
                    pass
            finally:
                conn.close()
    finally:
        write_stats()
        try:
            s.close()
        except Exception:
            pass
        be.close()


if __name__ == "__main__":
    main()
