#!/usr/bin/env python3
"""Broader stability set: exact T2 horizon vs HF f32, one manifest per prompt."""
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = "/tmp/opencode"
JOBS = os.path.join(ROOT, "jobs", "stability")
os.makedirs(JOBS, exist_ok=True)
PROMPTS = ["p1", "p2", "p3", "p4"]
N = 8


def write(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1)


def result(pid):
    path = os.path.join(ROOT, f"kv_horizon_{pid}.json")
    if pid == "p1" and not os.path.exists(path):
        path = os.path.join(ROOT, "kv_horizon.json")
    return json.load(open(path))


set_st = {"job": "stability-set", "state": "running", "prompts": PROMPTS,
          "horizon": N, "started_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
write(os.path.join(JOBS, "set", "status.json"), set_st)

all_ok = True
for pid in PROMPTS:
    print(f"[{pid}] start", flush=True)
    if pid != "p1":
        cmd = [sys.executable, os.path.join(HERE, "kv_generate_n.py"),
               "--prompt", pid, "--n", str(N),
               "--hf", os.path.join(ROOT, f"hf_greedy_{pid}.json"),
               "--out", os.path.join(ROOT, f"kv_horizon_{pid}.json")]
        r = subprocess.run(cmd)
        if r.returncode != 0:
            print(f"[{pid}] generation FAILED rc={r.returncode}", flush=True)
            res = {"prompt": pid, "match": False, "t2": [], "hf": [], "horizon": N}
            all_ok = False
        else:
            res = result(pid)
    else:
        res = result(pid)
    ok = bool(res.get("match"))
    all_ok = all_ok and ok
    st = {"job": "stability-horizon", "prompt": pid, "state": "done",
          "verdict": "pass" if ok else "fail", "match": ok,
          "horizon": res.get("horizon", N), "tokens": res.get("t2"),
          "hf": res.get("hf"), "elapsed_s": res.get("elapsed_s"),
          "settled_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
          "completion_rule": "complete iff state=done and verdict=pass; the next job starts only on that seal"}
    write(os.path.join(JOBS, pid, "status.json"), st)
    write(os.path.join(JOBS, pid, "manifest.json"), st)
    print(f"[{pid}] {'PASS' if ok else 'FAIL'} horizon={st['horizon']}", flush=True)

set_st.update(state="done", verdict="pass" if all_ok else "fail",
              all_match=all_ok, settled_at=time.strftime("%Y-%m-%dT%H:%M:%S"))
write(os.path.join(JOBS, "set", "status.json"), set_st)
write(os.path.join(JOBS, "set", "manifest.json"), set_st)
print("SET", set_st["verdict"], flush=True)
