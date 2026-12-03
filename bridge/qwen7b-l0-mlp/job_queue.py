#!/usr/bin/env python3
"""Dependency-sealed job queue + watchdog for qwen_service.py.

A job starts only when every dependency has a sealed manifest
(state=done, verdict=pass). A failure or a stale service heartbeat stops the
queue and seals a fail manifest. Completion is the manifest, not a schedule.
"""
import argparse
import json
import os
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OUT = "/tmp/opencode/jobs/queue"
SERVICE = os.path.join(HERE, "qwen_service.py")
TIMEOUT = 300.0


def write(path, obj):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def read(path):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return None


class Watch:
    def __init__(self):
        self.lock = threading.Lock()
        self.last = time.time()
        self.error = None
        self.proc = None
        self.state = "starting"
        self.job = None
        self.verdict = None
        self.stop = threading.Event()

    def beat(self):
        with self.lock:
            self.last = time.time()

    def snapshot(self):
        with self.lock:
            return dict(state=self.state, job=self.job, last_verdict=self.verdict,
                        heartbeat_at=time.time(),
                        service_pid=self.proc.pid if self.proc else None,
                        failure=self.error)

    def watchdog(self):
        while not self.stop.is_set():
            time.sleep(5)
            with self.lock:
                stale = time.time() - self.last > TIMEOUT
                proc = self.proc
            if stale or (proc is not None and proc.poll() is not None):
                with self.lock:
                    self.error = (f"stale heartbeat {time.time()-self.last:.0f}s"
                                  if stale else f"service exited rc={proc.returncode}")
                    self.state = "failed"
                if proc is not None and proc.poll() is None:
                    proc.kill()
                return


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", default=os.path.join(HERE, "queue.json"))
    ap.add_argument("--out", default=DEFAULT_OUT)
    a = ap.parse_args()
    spec = json.load(open(a.jobs))
    jobs = spec["jobs"]
    queue_name = spec.get("queue", "qwen")
    batch = int(spec.get("batch", 8))
    os.makedirs(a.out, exist_ok=True)
    status_path = os.path.join(a.out, "status.json")
    manifest_path = os.path.join(a.out, "manifest.json")
    log = open(os.path.join(a.out, "service.log"), "w")
    w = Watch()
    wt = threading.Thread(target=w.watchdog, daemon=True)
    wt.start()
    started = time.strftime("%Y-%m-%dT%H:%M:%S")
    t0 = time.time()
    sealed = []
    writer_thread = None

    def fail(msg):
        w.stop.set()
        with w.lock:
            w.state = "failed"
            w.error = msg
        if writer_thread is not None:
            writer_thread.join(2)
        s = w.snapshot()
        s.update(queue=queue_name, started_at=started)
        write(status_path, s)
        man = dict(queue=queue_name, state="done", verdict="fail", jobs=sealed,
                   failure=msg, elapsed_s=round(time.time() - t0, 1))
        write(manifest_path, man)
        if proc.poll() is None:
            proc.kill()
        print("QUEUE FAIL:", msg)
        return 1

    env = dict(os.environ, QWEN_BATCH=str(batch))
    proc = subprocess.Popen([sys.executable, SERVICE], stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, bufsize=1, env=env, cwd=HERE)
    with w.lock:
        w.proc = proc

    def drain():
        for line in proc.stderr:
            w.beat()
            log.write(line)
            log.flush()
    threading.Thread(target=drain, daemon=True).start()

    def writer():
        while not w.stop.is_set():
            s = w.snapshot()
            s.update(queue=queue_name, started_at=started)
            write(status_path, s)
            time.sleep(1)
    writer_thread = threading.Thread(target=writer, daemon=True)
    writer_thread.start()

    print("waiting for service READY ...", flush=True)
    first = proc.stdout.readline().strip()
    if first != "READY":
        return fail(f"service not ready: {first!r}")
    with w.lock:
        w.state = "running"
    print("service READY", flush=True)

    for job in jobs:
        jid = job["id"]
        for dep in job.get("deps", []):
            m = read(os.path.join(a.out, dep, "manifest.json"))
            if not (m and m.get("state") == "done" and m.get("verdict") == "pass"):
                return fail(f"dependency {dep} not sealed for {jid}")
        with w.lock:
            w.job = jid
        w.beat()
        req = dict(id=jid, prompts=job["prompts"], n=int(job.get("n", 8)),
                   ref=job.get("ref", "full"))
        print(f"job {jid}: start", flush=True)
        proc.stdin.write(json.dumps(req) + "\n")
        proc.stdin.flush()
        line = proc.stdout.readline()
        if not line:
            return fail(w.error or f"service closed during {jid}")
        resp = json.loads(line)
        man = read(f"/tmp/opencode/jobs/service/{jid}/manifest.json")
        if man is None:
            return fail(f"missing service manifest for {jid}")
        jm = dict(man, queue_job=jid, deps=job.get("deps", []))
        write(os.path.join(a.out, jid, "manifest.json"), jm)
        sealed.append(jid)
        with w.lock:
            w.verdict = man.get("verdict")
        print(f"job {jid}: {man.get('verdict')} ({resp.get('elapsed_s')}s)", flush=True)
        if man.get("verdict") != "pass":
            return fail(f"job {jid} failed the gate")

    w.stop.set()
    with w.lock:
        w.state = "done"
        w.proc = None
    if writer_thread is not None:
        writer_thread.join(2)
    s = w.snapshot()
    s.update(queue=queue_name, started_at=started)
    write(status_path, s)
    man = dict(queue=queue_name, state="done", verdict="pass", jobs=sealed,
               failure=None, elapsed_s=round(time.time() - t0, 1))
    write(manifest_path, man)
    try:
        proc.stdin.write('{"cmd":"stop"}\n')
        proc.stdin.flush()
    except Exception:
        pass
    print("QUEUE PASS", sealed, man["elapsed_s"], flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
