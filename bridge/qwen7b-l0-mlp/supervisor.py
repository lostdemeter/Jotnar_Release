#!/usr/bin/env python3
"""Completion-driven supervisor: no cron, no timers.

Runs a queue of model jobs. A job is "done" when its manifest is sealed
(state=done, verdict=pass). Only then does the supervisor start the next one.
It polls each job's status.json the way Hermes would, and compares exact output
hashes across jobs to assert determinism.
"""
import json, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
JOBS = sys.argv[1:] or ["jobA", "jobB"]
ROOT = "/tmp/opencode/jobs"

def read(p):
    try:
        with open(p) as f: return json.load(f)
    except Exception:
        return None

def main():
    hashes = []
    for i, job in enumerate(JOBS):
        out = os.path.join(ROOT, job)
        os.makedirs(out, exist_ok=True)
        status = os.path.join(out, "status.json")
        print(f"supervisor: job {job} -> start", flush=True)
        p = subprocess.Popen([sys.executable, os.path.join(HERE, "job_runner.py"),
                              "--name", job, "--outdir", out])
        seen = False
        while p.poll() is None:
            st = read(status)
            if st and st.get("state") == "running" and not seen:
                print(f"  status: running pid={st['pid']} heartbeat={st.get('heartbeat_at')}", flush=True)
                seen = True
            time.sleep(0.5)
        p.wait()
        man = read(os.path.join(out, "manifest.json"))
        if not man or man.get("state") != "done" or man.get("verdict") != "pass":
            print(f"supervisor: job {job} FAILED ({man}); stopping", flush=True)
            return 1
        h = man["exact"]["output_sha256"]; hashes.append((out, h))
        det = (h == hashes[0][1])
        print(f"supervisor: job {job} sealed  sha={h[:12]}  deterministic={det}  -> next", flush=True)
        if not det:
            print("supervisor: NON-DETERMINISTIC output across jobs; stopping", flush=True)
            return 2
    for out, h in hashes:
        man = read(os.path.join(out, "manifest.json"))
        man["exact"]["deterministic"] = True
        with open(os.path.join(out, "manifest.json"), "w") as f: json.dump(man, f, indent=1)
    print(f"supervisor: queue complete ({len(JOBS)} jobs, identical exact hash across runs)", flush=True)
    return 0

if __name__ == "__main__":
    sys.exit(main())
