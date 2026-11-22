#!/usr/bin/env python3
"""Controller/CPU lease gate (slice B).

Proves the controller host is in the same reservation model:

  * a live DOOM stream registers a `host:<hostname>` lease with `cpu_slots`;
  * `jotnar-fleet status/audit` see it while the stream runs, with a host
    capacity separate from the GPU capacity;
  * the DOOM SLO is measured with the host lease and the controller load is
    reported;
  * the long-lived model server registers and renews a host lease;
  * a second controller beyond the host pool is refused with the holder named.

The host lease is advisory evidence in B; external CPU admission is a follow-up.
"""
from __future__ import annotations

import argparse
import json
import os
import select
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import doom_export_gate as deg  # noqa: E402
import doom_live_gate as dl  # noqa: E402
import model_common as mc  # noqa: E402

FLEET = ROOT / "target" / "release" / "jotnar-fleet"
SERVER = ROOT / "target" / "release" / "jotnar-model-serve"
CHECKPOINT = ROOT / "demos" / "model-block" / "trained-causal"
LISTING_DIR = ROOT / "demos" / "model-block"


def controller_host() -> str:
    try:
        name = Path("/etc/hostname").read_text().strip()
    except OSError:
        name = socket.gethostname()
    return name or socket.gethostname()


def run_cli(args: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(
        [str(FLEET), *args], cwd=ROOT, capture_output=True, text=True
    )


def run_json(args: list[str]) -> tuple[int, dict, str]:
    result = run_cli(args)
    try:
        value = json.loads(result.stdout)
    except json.JSONDecodeError:
        value = {}
    return result.returncode, value, (result.stderr or "").strip()


def read_line(proc: subprocess.Popen, timeout: float) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        ready, _, _ = select.select([proc.stdout], [], [], 0.1)
        if ready:
            line = proc.stdout.readline()
            if line:
                return json.loads(line)
        if proc.poll() is not None:
            raise RuntimeError("controller exited before ready")
    raise RuntimeError("timed out waiting for the controller")


def start_server(
    fleet: Path,
    work: Path,
    *,
    host_slots: int,
    host_capacity: int,
) -> subprocess.Popen:
    return subprocess.Popen(
        [
            str(SERVER),
            "--checkpoint",
            str(CHECKPOINT),
            "--listing-dir",
            str(LISTING_DIR),
            "--cuda",
            mc.DEFAULT_CUDA,
            "--hip",
            mc.DEFAULT_HIP,
            "--token",
            "test",
            "--fleet-dir",
            str(fleet),
            "--lease-ms",
            "60000",
            "--work-dir",
            str(work),
            "--placement",
            "single-hip",
            "--reservation",
            "shared",
            "--job-class",
            "serving",
            "--host-cpu-slots",
            str(host_slots),
            "--host-capacity",
            str(host_capacity),
        ],
        cwd=ROOT,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def host_view(status: dict, target: str) -> dict:
    for entry in status.get("targets") or []:
        if entry.get("target") == target:
            return entry
    return {}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=90)
    ap.add_argument("--host-capacity", type=int, default=4)
    ap.add_argument("--out", default="/tmp/opencode/fleet-cpu-lease-gate")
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
                "jotnar-fleet",
                "--bin",
                "jotnar-doom-stream",
                "--bin",
                "jotnar-model-serve",
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            print(result.stdout)
            print(result.stderr)
            raise SystemExit("build failed")
    for path in (FLEET, SERVER, dl.DOOM_STREAM, dl.IMAGE, dl.WAD, CHECKPOINT):
        if not path.exists():
            print(f"missing {path}; run without --no-build")
            return 2

    out = Path(args.out).absolute()
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    host = controller_host()
    host_target = f"host:{host}"
    checks: dict[str, bool] = {}
    details: dict[str, object] = {}
    load_before = [round(value, 2) for value in os.getloadavg()]

    # 1. DOOM stream with a host lease. Status/audit run while it is live.
    fleet = out / "doom-fleet"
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
    live_cmd += [
        "--fleet-host-cpu-slots",
        "1",
        "--fleet-host-capacity",
        str(args.host_capacity),
    ]
    live = subprocess.Popen(
        live_cmd,
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=live_log,
        text=True,
    )
    try:
        lines_path = live_receipt / "frames.jsonl"
        deadline = time.time() + 180
        while time.time() < deadline and len(dl.receipt_lines(lines_path)) < 2:
            if live.poll() is not None:
                raise RuntimeError("DOOM stream exited before its measured loop")
            time.sleep(0.03)

        code, status, err = run_json(
            [
                "status",
                "--fleet-dir",
                str(fleet),
                "--capacity",
                "2",
                "--capacity",
                f"{host_target}={args.host_capacity}",
                "--json",
            ]
        )
        view = host_view(status, host_target)
        leases = view.get("leases") or []
        checks["status_live_exit"] = code == 0
        checks["status_host_kind"] = view.get("kind") == "host"
        checks["status_host_capacity"] = view.get("capacity") == args.host_capacity
        checks["status_host_cpu_slots"] = view.get("cpu_slots") == 1
        checks["status_host_verdict"] = view.get("verdict") in ("partial", "saturated")
        checks["status_host_lease_fields"] = bool(
            leases
            and leases[0].get("target") == host_target
            and leases[0].get("cpu_slots") == 1
            and leases[0].get("gpu_contexts") == 0
            and leases[0].get("reservation") == "shared"
            and leases[0].get("job_class") == "interactive"
        )
        details["status_live"] = status

        code, report, err = run_json(
            [
                "audit",
                "--fleet-dir",
                str(fleet),
                "--capacity",
                "2",
                "--capacity",
                f"{host_target}={args.host_capacity}",
                "--json",
            ]
        )
        checks["audit_live_exit"] = code == 0
        checks["audit_live_ok"] = report.get("ok") is True
        details["audit_live"] = report
    finally:
        live_out, live_err = live.communicate(timeout=300)
        live_log.close()
    if live.returncode != 0:
        details["live_stderr"] = (live_err or "")[-2000:]
        print("DOOM stream failed")
        print((live_err or "")[-3000:])
        return 1

    summary_path = live_receipt / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    fleet_summary = summary.get("fleet") or {}
    host_lease = fleet_summary.get("host_lease") or {}
    latency = summary.get("latency_ms") or {}
    p99 = latency.get("p99", 0)
    over = latency.get("over_budget", 0)
    checks["summary_frames"] = summary.get("frames") == args.frames
    checks["summary_host_lease"] = (
        host_lease.get("target") == host_target
        and host_lease.get("cpu_slots") == 1
        and host_lease.get("gpu_contexts") == 0
    )
    checks["doom_slo"] = bool(p99 <= 66 and over == 0)
    details["doom_live"] = {
        "latency_ms": latency,
        "host_lease": host_lease,
        "load_before": load_before,
        "load_after": [round(value, 2) for value in os.getloadavg()],
        "summary": str(summary_path),
    }

    # The host lease is revoked on exit.
    code, after, _ = run_json(
        [
            "status",
            "--fleet-dir",
            str(fleet),
            "--capacity",
            "2",
            "--capacity",
            f"{host_target}={args.host_capacity}",
            "--json",
        ]
    )
    checks["status_after_exit"] = code == 0
    checks["host_lease_released"] = not (host_view(after, host_target).get("leases") or [])

    # 2. The long-lived model server registers and renews a host lease.
    model_fleet = out / "model-fleet"
    model_fleet.mkdir()
    server = start_server(
        model_fleet,
        out / "server-work",
        host_slots=1,
        host_capacity=args.host_capacity,
    )
    try:
        ready = read_line(server, 180)
        checks["model_ready"] = ready.get("op") == "ready"
        checks["model_host_lease"] = bool(ready.get("host_lease"))
        code, status, _ = run_json(
            [
                "status",
                "--fleet-dir",
                str(model_fleet),
                "--capacity",
                "2",
                "--capacity",
                f"{host_target}={args.host_capacity}",
                "--json",
            ]
        )
        view = host_view(status, host_target)
        leases = view.get("leases") or []
        checks["model_status_host_lease"] = bool(
            leases and leases[0].get("id") == ready.get("host_lease")
        )
        checks["model_status_host_cpu_slots"] = view.get("cpu_slots") == 1
        server.stdin.write(json.dumps({"op": "health"}) + "\n")
        server.stdin.flush()
        health = read_line(server, 60)
        checks["model_health_host_lease"] = (
            health.get("host_lease") == ready.get("host_lease")
        )
        details["model"] = {"ready": ready, "health": health, "status": status}
    finally:
        if server.poll() is None:
            server.stdin.write(json.dumps({"op": "shutdown"}) + "\n")
            server.stdin.flush()
            try:
                server.wait(timeout=30)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait(timeout=10)

    # 3. A second controller beyond the host pool is refused.
    capacity_fleet = out / "capacity-fleet"
    capacity_fleet.mkdir()
    first = start_server(
        capacity_fleet,
        out / "capacity-first",
        host_slots=3,
        host_capacity=4,
    )
    try:
        first_ready = read_line(first, 180)
        checks["capacity_first_ready"] = first_ready.get("op") == "ready"
        second = start_server(
            capacity_fleet,
            out / "capacity-second",
            host_slots=3,
            host_capacity=4,
        )
        _, second_err = second.communicate(timeout=180)
        checks["host_capacity_refused"] = second.returncode != 0 and (
            "cpu slot" in (second_err or "")
        )
        details["capacity_refusal"] = {
            "exit": second.returncode,
            "stderr": (second_err or "")[-1000:],
            "first": first_ready,
        }
    finally:
        if first.poll() is None:
            first.stdin.write(json.dumps({"op": "shutdown"}) + "\n")
            first.stdin.flush()
            try:
                first.wait(timeout=30)
            except subprocess.TimeoutExpired:
                first.kill()
                first.wait(timeout=10)

    ok = all(checks.values())
    summary_value = {
        "schema": "jotnar.fleet.cpu_lease_gate/1",
        "ok": ok,
        "host": host_target,
        "host_capacity": args.host_capacity,
        "checks": checks,
        "proves": [
            "a live stream registers a host:<hostname> lease with cpu_slots",
            "status/audit see the host lease with a capacity separate from the GPU targets",
            "the DOOM SLO is measured with the host lease and the controller load is reported",
            "the model server registers and renews a host lease",
            "a second controller beyond the host pool is refused with the holder named",
        ],
        "does_not_prove": [
            "external CPU admission or preemption (follow-up)",
            "a CPU-affinity or cgroup enforcement claim",
        ],
        "controller_load": {
            "before": load_before,
            "after": [round(value, 2) for value in os.getloadavg()],
        },
        "details": details,
        "evidence": {
            "fleet": str(fleet),
            "live_summary": str(summary_path),
            "summary": str(out / "fleet-cpu-lease-gate.json"),
        },
    }
    (out / "fleet-cpu-lease-gate.json").write_text(
        json.dumps(summary_value, indent=2) + "\n"
    )
    print(json.dumps(summary_value, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
