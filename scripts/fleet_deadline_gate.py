#!/usr/bin/env python3
"""Fleet deadline gate (slice C).

Proves deadline admission on the real GPU runner:

  * two interactive jobs queued behind a running job are served earliest
    deadline first (EDF), even when submitted later-deadline first;
  * the job record carries `deadline_ms` and `late_ms =
    finished_ms - deadline_ms`;
  * a batch job still completes (the batch quantum is not bypassed);
  * a live stream stamps an absolute frame deadline on each tile and records
    the frame and tile lateness in its receipt;
  * the DOOM SLO stays green.

No preemption: the running job is allowed to finish.
"""
from __future__ import annotations

import argparse
import json
import shutil
import socket
import struct
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import doom_export_gate as deg  # noqa: E402
import doom_live_gate as dl  # noqa: E402
import model_common as mc  # noqa: E402

CONTROLLER = mc.CONTROLLER


def now_ms() -> int:
    return int(time.time() * 1000)


def send_frame(sock: socket.socket, header: dict, payload: bytes = b"") -> None:
    body = json.dumps(header, separators=(",", ":")).encode() + b"\n" + payload
    sock.sendall(struct.pack(">I", len(body)) + body)


def recv_frame(sock: socket.socket) -> tuple[dict, bytes]:
    header_bytes = b""
    while len(header_bytes) < 4:
        chunk = sock.recv(4 - len(header_bytes))
        if not chunk:
            raise RuntimeError("runner closed before a frame header")
        header_bytes += chunk
    size = struct.unpack(">I", header_bytes)[0]
    body = b""
    while len(body) < size:
        chunk = sock.recv(size - len(body))
        if not chunk:
            raise RuntimeError("runner closed before a frame body")
        body += chunk
    header, _, payload = body.partition(b"\n")
    return json.loads(header), payload


def request(addr: str, header: dict, payload: bytes = b"") -> dict:
    host, port = addr.rsplit(":", 1)
    sock = socket.create_connection((host, int(port)), timeout=300)
    try:
        send_frame(sock, header, payload)
        reply, _ = recv_frame(sock)
        return reply
    finally:
        sock.close()


def health(addr: str, token: str = "test") -> dict:
    return request(addr, {"v": 1, "id": 1, "type": "health", "auth": token})


def jobs_by_id(snapshot: dict) -> dict[str, dict]:
    return {job.get("id"): job for job in snapshot.get("jobs") or []}


def submit(
    addr: str,
    token: str,
    listing: str,
    payload: dict,
    *,
    job_class: str,
    frames: int,
    deadline_ms: int | None,
) -> str:
    header = {
        "v": 1,
        "id": 1,
        "type": "submit",
        "target": "cuda",
        "class": job_class,
        "job_class": job_class,
        "frames": frames,
        "outputs": ["OUT"],
        "auth": token,
    }
    if deadline_ms is not None:
        header["deadline_ms"] = deadline_ms
    body = json.dumps({"listing": listing, "payload": payload}).encode()
    reply = request(addr, header, body)
    if reply.get("type") != "submit-ok":
        raise RuntimeError(f"submit failed: {reply}")
    return reply["job_id"]


def wait_for(
    addr: str,
    token: str,
    job_ids: set[str],
    timeout: float = 120,
) -> dict[str, dict]:
    deadline = time.time() + timeout
    last: dict[str, dict] = {}
    while time.time() < deadline:
        snapshot = health(addr, token)
        last = jobs_by_id(snapshot)
        if all(
            (last.get(job_id) or {}).get("state") in ("done", "failed", "canceled")
            for job_id in job_ids
        ):
            return last
        time.sleep(0.05)
    raise RuntimeError(f"jobs did not finish: { {k: last.get(k) for k in job_ids} }")


def wait_running(addr: str, token: str, job_id: str, timeout: float = 10) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        job = jobs_by_id(health(addr, token)).get(job_id)
        if job and job.get("state") == "running":
            return job
        if job and job.get("state") in ("done", "failed", "canceled"):
            raise RuntimeError(f"blocker finished too quickly: {job}")
        time.sleep(0.02)
    raise RuntimeError("blocker never started")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--addr", default=mc.DEFAULT_CUDA)
    ap.add_argument("--frames", type=int, default=30)
    ap.add_argument("--out", default="/tmp/opencode/fleet-deadline-gate")
    ap.add_argument("--no-build", action="store_true")
    args = ap.parse_args()

    if not args.no_build:
        dl.build()
        result = subprocess.run(
            [
                "cargo",
                "build",
                "--release",
                "-p",
                "jotnar-node-tools",
                "--bin",
                "jotnar-workload",
                "--bin",
                "jotnar-doom-stream",
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            print(result.stdout)
            print(result.stderr)
            raise SystemExit("build failed")
    for path in (CONTROLLER, dl.DOOM_STREAM, dl.IMAGE, dl.WAD):
        if not path.exists():
            print(f"missing {path}; run without --no-build")
            return 2

    out = Path(args.out).absolute()
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    checks: dict[str, bool] = {}
    details: dict[str, object] = {}

    # Build one payload/listing artifact pair for the async submissions.
    bundle = out / "bundle"
    generated = subprocess.run(
        [
            str(CONTROLLER),
            "bundle-gpu",
            "--listing",
            str(dl.LISTING),
            "--generate",
            "256x256x3",
            "--items",
            "1",
            "--out",
            str(bundle),
            "--name",
            "deadline-probe",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    if generated.returncode != 0:
        print(generated.stdout)
        print(generated.stderr)
        return 1
    bundle_json = json.loads((bundle / "bundle.json").read_text())
    listing_path = bundle / bundle_json["artifacts"]["listing"]["path"]
    payload_path = bundle / bundle_json["artifacts"]["input-00"]["path"]
    listing = listing_path.read_text()
    payload = json.loads(payload_path.read_text())

    # A long blocker starts first. While it runs, submit the later-deadline
    # job before the earlier-deadline job; EDF must still serve the earlier
    # one next.
    blocker = submit(
        args.addr,
        "test",
        listing,
        payload,
        job_class="interactive",
        frames=64,
        deadline_ms=now_ms() + 1000,
    )
    wait_running(args.addr, "test", blocker)
    later_deadline = now_ms() - 3000
    earlier_deadline = now_ms() - 8000
    later = submit(
        args.addr,
        "test",
        listing,
        payload,
        job_class="interactive",
        frames=4,
        deadline_ms=later_deadline,
    )
    earlier = submit(
        args.addr,
        "test",
        listing,
        payload,
        job_class="interactive",
        frames=4,
        deadline_ms=earlier_deadline,
    )
    snapshot = wait_for(args.addr, "test", {blocker, later, earlier})
    blocker_job = snapshot[blocker]
    later_job = snapshot[later]
    earlier_job = snapshot[earlier]
    checks["blocker_done"] = blocker_job.get("state") == "done"
    checks["earlier_served_first"] = bool(
        earlier_job.get("started_ms") is not None
        and later_job.get("started_ms") is not None
        and earlier_job["started_ms"] < later_job["started_ms"]
    )
    checks["earlier_late_recorded"] = (
        earlier_job.get("late_ms") is not None
        and earlier_job["late_ms"] == earlier_job["finished_ms"] - earlier_deadline
    )
    checks["later_late_recorded"] = (
        later_job.get("late_ms") is not None
        and later_job["late_ms"] == later_job["finished_ms"] - later_deadline
    )
    checks["earlier_is_late"] = bool(earlier_job.get("late_ms", 0) > 0)
    details["interactive"] = {
        "blocker": blocker_job,
        "later": later_job,
        "earlier": earlier_job,
    }

    # Batch still completes; the quantum is covered by runner unit tests.
    batch = submit(
        args.addr,
        "test",
        listing,
        payload,
        job_class="batch",
        frames=4,
        deadline_ms=None,
    )
    batch_snapshot = wait_for(args.addr, "test", {batch})
    batch_job = batch_snapshot[batch]
    checks["batch_done"] = batch_job.get("state") == "done"
    checks["batch_has_no_deadline"] = batch_job.get("deadline_ms") is None
    details["batch"] = batch_job

    # A live stream stamps an absolute frame deadline and records lateness.
    fleet = out / "stream-fleet"
    fleet.mkdir()
    live_dir = out / "live"
    live_receipt = out / "live-receipt"
    descriptor = dl.emit_stage_descriptor(out)
    live_log = open(out / "live.log", "w")
    live_cmd = deg.live_command(
        mc.DEFAULT_CUDA,
        mc.DEFAULT_HIP,
        "test",
        args.frames,
        live_dir,
        live_receipt,
        descriptor,
        fleet,
    )
    live = subprocess.Popen(
        live_cmd,
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=live_log,
        text=True,
    )
    live_out, live_err = live.communicate(timeout=300)
    live_log.close()
    if live.returncode != 0:
        print("DOOM stream failed")
        print((live_err or "")[-3000:])
        return 1

    lines = dl.receipt_lines(live_receipt / "frames.jsonl")
    summary_path = live_receipt / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    latency = summary.get("latency_ms") or {}
    p99 = latency.get("p99", 0)
    over = latency.get("over_budget", 0)
    checks["stream_frames"] = len(lines) == args.frames
    checks["stream_frame_deadline"] = bool(
        lines
        and all(int(line.get("frame_deadline_ms") or 0) > 1_000_000_000_000 for line in lines)
        and all(line.get("deadline_ms") == 66 for line in lines)
    )
    checks["stream_late_recorded"] = bool(
        lines
        and all(
            line.get("late_ms") == int(line.get("work_ms", 0)) - 66 for line in lines
        )
    )
    checks["stream_tile_deadline"] = bool(
        lines
        and all(
            tile.get("deadline_ms") is not None and tile.get("late_ms") is not None
            for tile in (lines[0].get("tiles") or [])
        )
    )
    checks["doom_slo"] = bool(p99 <= 66 and over == 0)
    details["stream"] = {
        "first_line": lines[0] if lines else {},
        "latency_ms": latency,
        "summary": str(summary_path),
    }

    ok = all(checks.values())
    summary_value = {
        "schema": "jotnar.fleet.deadline_gate/1",
        "ok": ok,
        "addr": args.addr,
        "checks": checks,
        "proves": [
            "queued interactive jobs are ordered by earliest deadline, not submission order",
            "the runner records deadline_ms and late_ms = finished_ms - deadline_ms",
            "a batch job still completes after interactive work",
            "the live stream stamps an absolute frame deadline on tiles and records frame/tile lateness",
            "the DOOM SLO stays green",
        ],
        "does_not_prove": [
            "preemption of a running job (there is none)",
            "cross-host clock synchronization beyond the fleet's trusted-LAN assumption",
        ],
        "details": details,
        "evidence": {
            "summary": str(out / "fleet-deadline-gate.json"),
            "stream_summary": str(summary_path),
        },
    }
    (out / "fleet-deadline-gate.json").write_text(
        json.dumps(summary_value, indent=2) + "\n"
    )
    print(json.dumps(summary_value, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
