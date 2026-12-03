#!/usr/bin/env python3
"""Prompt queue: run N prompts end to end, each chain28 -> logits, completion-driven.

For each prompt, the next step starts only when the previous step's manifest is
sealed. A single queue status/manifest is what Hermes watches.
"""
import json, os, subprocess, sys, threading, time

HERE = os.path.dirname(os.path.abspath(__file__))
PROMPTS = sys.argv[1:] or ["p1", "p2"]
QDIR = "/tmp/opencode/jobs/queue"; os.makedirs(QDIR, exist_ok=True)
STATUS = os.path.join(QDIR, "status.json"); MANIFEST = os.path.join(QDIR, "manifest.json")
WLOCK = threading.Lock()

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

def run_step(cmd, status_path, st, prompt, step):
    st.update(prompt=prompt, step=step, step_state="starting", layer=None, last_hash=None)
    write(STATUS, st)
    print(f"queue: [{prompt}] {step} -> start", flush=True)
    p = subprocess.Popen(cmd)
    while p.poll() is None:
        js = read(status_path)
        if js:
            st.update(step=step, step_state=js.get("state"), layer=js.get("layer"),
                      last_hash=js.get("last_hash"), last_rel=js.get("last_rel"))
            write(STATUS, st)
        time.sleep(0.5)
    p.wait()
    return p.returncode == 0

def main():
    st = {"queue": "qwen2-7b-prompts", "state": "running", "prompt": None, "step": None,
          "heartbeat_at": time.time(), "started_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    write(STATUS, st)
    stop = threading.Event()
    def beat():
        while not stop.is_set():
            st["heartbeat_at"] = time.time(); write(STATUS, st); stop.wait(1.0)
    th = threading.Thread(target=beat, daemon=True); th.start()

    results = []
    for pid in PROMPTS:
        data = f"/tmp/opencode/prompts/{pid}"
        chain_out = f"/tmp/opencode/jobs/{pid}/chain"
        logits_dir = f"/tmp/opencode/jobs/{pid}/logits"
        os.makedirs(chain_out, exist_ok=True); os.makedirs(logits_dir, exist_ok=True)
        ok = run_step([sys.executable, os.path.join(HERE, "chain_job.py"),
                       "--data-dir", data, "--outdir", chain_out],
                      os.path.join(chain_out, "status.json"), st, pid, "chain28")
        chain = read(os.path.join(chain_out, "manifest.json"))
        if not ok or not chain or chain.get("verdict") != "pass":
            st.update(state="failed", error=f"{pid} chain failed"); write(STATUS, st)
            print(f"queue: [{pid}] chain FAILED; stopping", flush=True); return 1
        print(f"queue: [{pid}] chain28 sealed -> auto-enqueue logits", flush=True)

        ok = run_step([sys.executable, os.path.join(HERE, "job_runner.py"),
                       "--name", "logits", "--outdir", logits_dir,
                       "--data-dir", data, "--x-from", "/tmp/opencode/build_qwen_l0/planes"],
                      os.path.join(logits_dir, "status.json"), st, pid, "logits")
        head = read(os.path.join(logits_dir, "manifest.json"))
        if not ok or not head or head.get("verdict") != "pass":
            st.update(state="failed", error=f"{pid} logits failed"); write(STATUS, st)
            print(f"queue: [{pid}] logits FAILED; stopping", flush=True); return 1

        meta = read(os.path.join(data, "meta.json"))
        pm = {
            "prompt": pid, "text": meta.get("text") if meta else None,
            "exact": {"chain_pre_norm_sha256": chain["exact"]["output_sha256"],
                      "logits_sha256": head["exact"]["output_sha256"]},
            "acceptance": {"chain_pre_norm_rel": chain["acceptance"]["final_pre_norm_rel"],
                           "logits_rel": head["acceptance"]["rel_max"],
                           "logits_bound": head["acceptance"]["bound"],
                           "argmax_match": head["acceptance"]["argmax_match"]},
            "verdict": "pass",
        }
        write(os.path.join(f"/tmp/opencode/jobs/{pid}", "manifest.json"), pm)
        results.append(pm)
        print(f"queue: [{pid}] DONE chain={pm['exact']['chain_pre_norm_sha256'][:12]} "
              f"logits={pm['exact']['logits_sha256'][:12]} argmax={pm['acceptance']['argmax_match']}", flush=True)

    stop.set(); th.join(timeout=2)
    man = {"queue": "qwen2-7b-prompts", "state": "done", "rc": 0,
           "prompts": results, "verdict": "pass"}
    write(MANIFEST, man)
    st.update(state="done", verdict="pass", step_state="done", heartbeat_at=time.time())
    write(STATUS, st)
    print(f"queue: COMPLETE {len(results)} prompts", flush=True)
    return 0

if __name__ == "__main__":
    sys.exit(main())
