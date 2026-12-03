#!/usr/bin/env python3
"""Run one model job, expose live status, and seal a two-lane manifest.

Status file (polled by Hermes): state = running | done | failed, pid, heartbeat.
Manifest: exact lane (output plane hash, deterministic) + acceptance lane
(agreement vs float32, pre-registered bound).
"""
import argparse, hashlib, json, os, shutil, subprocess, sys, threading, time
import numpy as np

BASE = "/tmp/opencode/build_qwen_head"; PL = "/tmp/opencode/qwen_cache/head"
MAN = json.load(open(os.path.join(BASE, "qwen_head_t2.manifest.json")))
EXE = os.path.join(BASE, "qwen_head_t2")
REF = "/tmp/opencode/qwen_full/ref_logits_f32.npy"
PHI = (1 + 5 ** 0.5) / 2; BIAS = 32768; K = 512; MB = 30
S, V = 5, 152064
BOUND = 1.0e-2  # pre-registered acceptance bound for the 28-layer T2 chain

def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()

def write(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f: json.dump(obj, f, indent=1)
    os.replace(tmp, path)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--x-from", default=None, help="copy X planes from this chain output dir first")
    ap.add_argument("--data-dir", default="/tmp/opencode/qwen_full")
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    os.makedirs(PL, exist_ok=True)
    if a.x_from:
        for p in ("s", "e", "m", "z"):
            shutil.copy(os.path.join(a.x_from, f"X.{p}.bin"), os.path.join(PL, f"X.{p}.bin"))
    status_path = os.path.join(a.outdir, "status.json")
    t0 = time.time()
    st = {"job": a.name, "state": "running", "pid": os.getpid(),
          "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
          "heartbeat_at": time.time(), "artifact_sha256": sha(EXE)}
    write(status_path, st)
    stop = threading.Event()
    def beat():
        while not stop.is_set():
            st["heartbeat_at"] = time.time(); write(status_path, st); stop.wait(1.0)
    th = threading.Thread(target=beat, daemon=True); th.start()

    argv = [EXE]
    for name in MAN["inputs"]:
        for p in ("s", "e", "m", "z"): argv.append(os.path.join(PL, f"{name}.{p}.bin"))
    outs = [os.path.join(a.outdir, f"out_LOGITS.{p}.bin") for p in ("s", "e", "m", "z")]
    argv += outs
    r = subprocess.run(argv, capture_output=True)
    stop.set(); th.join(timeout=2)
    if r.returncode != 0:
        st.update(state="failed", rc=r.returncode, error=r.stderr.decode("utf-8", "replace")[:400])
        write(status_path, st)
        write(os.path.join(a.outdir, "manifest.json"),
              {"job": a.name, "state": "failed", "rc": r.returncode, "verdict": "fail"})
        sys.exit(1)

    h = hashlib.sha256()
    for p in outs:
        with open(p, "rb") as f: h.update(f.read())
    output_sha = h.hexdigest()

    s = np.fromfile(outs[0], np.int8); e = np.fromfile(outs[1], np.int32)
    m = np.fromfile(outs[2], np.int32); z = np.fromfile(outs[3], np.uint8)
    got = s.astype(np.float64) * PHI ** ((e.astype(np.int64) - BIAS) / K) * (1.0 + m.astype(np.float64) / (2 ** MB))
    got = np.where(z != 0, 0.0, got).reshape(S, V)
    ref = np.load(os.path.join(a.data_dir, "ref_logits_f32.npy"))
    d = np.abs(got - ref)
    max_abs = float(d.max()); rel = float(d.max() / np.abs(ref).max())
    argmax = int((got.argmax(-1) == ref.argmax(-1)).sum())

    manifest = {
        "job": a.name,
        "state": "done",
        "rc": 0,
        "artifact_sha256": st["artifact_sha256"],
        "listing_inputs_sha256": {n: sha(os.path.join(PL, f"{n}.s.bin")) for n in MAN["inputs"]},
        "exact": {"lane": "exact", "output_stream": "LOGITS", "output_sha256": output_sha,
                  "deterministic": None},
        "acceptance": {"lane": "acceptance", "reference": "HF float32",
                       "max_abs": max_abs, "rel_max": rel, "bound": BOUND,
                       "bound_source": "pre-registered for the 28-layer T2 chain (observed ~2.4e-3)",
                       "argmax_match": f"{argmax}/{S}",
                       "verdict": "pass" if rel <= BOUND else "fail"},
        "elapsed_s": round(time.time() - t0, 2),
    }
    manifest["verdict"] = manifest["acceptance"]["verdict"]
    write(os.path.join(a.outdir, "manifest.json"), manifest)
    st.update(state="done", rc=0, output_sha256=output_sha, verdict=manifest["verdict"])
    write(status_path, st)
    print(f"{a.name}: {output_sha[:12]} rel={rel:.3e} argmax={argmax}/{S} verdict={manifest['verdict']}", flush=True)

if __name__ == "__main__":
    main()
