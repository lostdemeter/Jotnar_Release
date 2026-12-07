#!/usr/bin/env python3
"""Auto-enqueue pipeline: chain28 → logits.

Each step runs only after the previous step's manifest is sealed (state=done,
verdict=pass). Writes a single pipeline status/manifest that Hermes can watch,
so one completion event covers the whole forward.
"""
import json, os, subprocess, sys, threading, time

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = "/tmp/opencode/jobs/pipeline"; os.makedirs(OUT, exist_ok=True)
STATUS = os.path.join(OUT, "status.json"); MANIFEST = os.path.join(OUT, "manifest.json")
WLOCK = threading.Lock()

STEPS = [
    {"name": "chain28", "jobdir": "/tmp/opencode/jobs/chain",
     "cmd": [sys.executable, os.path.join(HERE, "chain_job.py")]},
    {"name": "logits",
     "jobdir": "/tmp/opencode/jobs/logits",
     "cmd": [sys.executable, os.path.join(HERE, "job_runner.py"),
             "--name", "logits", "--outdir", "/tmp/opencode/jobs/logits",
             "--x-from", "/tmp/opencode/build_qwen_l0/planes"]},
]

def read(p):
    try:
        with open(p) as f: return json.load(f)
    except Exception:
        return None

def write(path, obj):
    with WLOCK:
        tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
        with open(tmp, "w") as f: json.dump(obj, f, indent=1)
        os.replace(tmp, path)

def main():
    st = {"pipeline": "qwen2-7b-forward", "state": "running", "step": None,
          "heartbeat_at": time.time(), "started_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    write(STATUS, st)
    stop = threading.Event()
    def beat():
        while not stop.is_set():
            st["heartbeat_at"] = time.time(); write(STATUS, st); stop.wait(1.0)
    th = threading.Thread(target=beat, daemon=True); th.start()

    sealed = []
    for step in STEPS:
        name = step["name"]; jobdir = step["jobdir"]; status_p = os.path.join(jobdir, "status.json")
        st.update(step=name, step_state="starting", layer=None, last_hash=None); write(STATUS, st)
        print(f"pipeline: {name} -> start", flush=True)
        p = subprocess.Popen(step["cmd"])
        while p.poll() is None:
            js = read(status_p)
            if js:
                st.update(step=name, step_state=js.get("state"), layer=js.get("layer"),
                          last_hash=js.get("last_hash"), last_rel=js.get("last_rel"))
                write(STATUS, st)
            time.sleep(0.5)
        p.wait()
        man = read(os.path.join(jobdir, "manifest.json"))
        if not man or man.get("state") != "done" or man.get("verdict") != "pass":
            st.update(state="failed", error=f"step {name} failed")
            write(STATUS, st)
            print(f"pipeline: {name} FAILED; stopping", flush=True)
            return 1
        sealed.append({"name": name, "manifest": man})
        print(f"pipeline: {name} sealed -> auto-enqueue next", flush=True)

    stop.set(); th.join(timeout=2)
    chain = sealed[0]["manifest"]; head = sealed[1]["manifest"]
    man = {
        "pipeline": "qwen2-7b-forward", "state": "done", "rc": 0,
        "steps": [s["name"] for s in sealed],
        "exact": {"chain_pre_norm_sha256": chain["exact"]["output_sha256"],
                  "logits_sha256": head["exact"]["output_sha256"]},
        "acceptance": {"chain_pre_norm_rel": chain["acceptance"]["final_pre_norm_rel"],
                       "logits_rel": head["acceptance"]["rel_max"],
                       "logits_bound": head["acceptance"]["bound"],
                       "argmax_match": head["acceptance"]["argmax_match"]},
        "verdict": "pass",
        "elapsed_s": None,
    }
    write(MANIFEST, man)
    st.update(state="done", verdict="pass", step_state="done", heartbeat_at=time.time())
    write(STATUS, st)
    print(f"pipeline: DONE  chain={man['exact']['chain_pre_norm_sha256'][:12]} "
          f"logits={man['exact']['logits_sha256'][:12]} argmax={man['acceptance']['argmax_match']}", flush=True)
    return 0

if __name__ == "__main__":
    sys.exit(main())
