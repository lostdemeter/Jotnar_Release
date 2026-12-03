#!/usr/bin/env python3
"""Persistent Qwen2-7B exact batch service.

Loads the resident MLP/attention/head weights once, then serves jobs from
stdin as JSON lines:

  {"id": "j1", "prompts": ["p1",...,"p8"], "n": 8, "ref": "full"}
  {"cmd": "stop"}

Responses are JSON lines on stdout; progress goes to stderr. The first job
prefills and caches the per-prompt states; later jobs reuse them.
"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import kv_generate_batch as eng  # noqa: E402


def main():
    batch = int(os.environ.get("QWEN_BATCH", "8"))
    eng.setup_batch(batch)
    real_stdout = sys.stdout
    sys.stdout = sys.stderr
    try:
        eng.preload_tmpfs()
        eng.load_mlp_ram()
    finally:
        sys.stdout = real_stdout
    print("READY", flush=True)
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req = json.loads(line)
        if req.get("cmd") == "stop":
            break
        prompts = req["prompts"]
        n = int(req.get("n", 8))
        ref = req.get("ref", "full")
        job = req.get("id", f"job{int(time.time())}")
        out = f"/tmp/opencode/jobs/service/{job}/manifest.json"
        t0 = time.time()
        sys.stdout = sys.stderr
        try:
            man = eng.run_batch(prompts, n, ref, out, use_split=True,
                                load_cache=True, quiet=False)
        finally:
            sys.stdout = real_stdout
        resp = dict(id=job, verdict=man["verdict"],
                    elapsed_s=round(time.time() - t0, 1),
                    tokens={s: d["t2"] for s, d in man["prompts"].items()},
                    manifest=out)
        print(json.dumps(resp), flush=True)
    print("STOP", flush=True)


if __name__ == "__main__":
    main()
