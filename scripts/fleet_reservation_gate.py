#!/usr/bin/env python3
"""Fleet reservation gate (slice A).

Proves the lease v2 split between reservation and job class on a real fleet
directory:

  * a second exclusive lease on the same target is refused with the holder;
  * a shared lease behind an exclusive one is refused;
  * a batch admission on an exclusively reserved target defers and rejects
    with the exclusive lease named in the admission record;
  * after the exclusive lease is released, the same batch run admits.

The controller-side test does not generate; it only loads the checkpoint and
registers leases. The batch leg runs one tiny generated GPU bundle.
"""
from __future__ import annotations

import argparse
import json
import select
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import model_common as mc  # noqa: E402

FLEET = ROOT / "target" / "release" / "jotnar-fleet"
SERVER = ROOT / "target" / "release" / "jotnar-model-serve"
CONTROLLER = mc.CONTROLLER
CHECKPOINT = ROOT / "demos" / "model-block" / "trained-causal"
LISTING_DIR = ROOT / "demos" / "model-block"
LISTING = ROOT / "demos" / "doom-two-nodes" / "upscale-half.asm"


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
    fleet: Path, work: Path, reservation: str, job_class: str = "serving"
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
            reservation,
            "--job-class",
            job_class,
        ],
        cwd=ROOT,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def batch_command(bundle: Path, ledger: Path, fleet: Path, wait_ms: int) -> list[str]:
    return [
        str(CONTROLLER),
        "--token",
        "test",
        "run",
        "--bundle",
        str(bundle),
        "--ledger",
        str(ledger),
        "--gpu-executor",
        f"cuda={mc.DEFAULT_CUDA}",
        "--gpu-executor",
        f"hip={mc.DEFAULT_HIP}",
        "--place",
        f"gpu-a-00={mc.DEFAULT_CUDA}",
        "--place",
        f"gpu-b-00={mc.DEFAULT_HIP}",
        "--fleet-dir",
        str(fleet),
        "--fleet-slots",
        "2",
        "--fleet-max-wait-ms",
        str(wait_ms),
    ]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/opencode/fleet-reservation-gate")
    ap.add_argument("--no-build", action="store_true")
    args = ap.parse_args()

    if not args.no_build:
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
                "jotnar-model-serve",
                "--bin",
                "jotnar-workload",
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            print(result.stdout)
            print(result.stderr)
            raise SystemExit("build failed")
    for path in (FLEET, SERVER, CONTROLLER, CHECKPOINT, LISTING):
        if not path.exists():
            print(f"missing {path}; run without --no-build")
            return 2

    out = Path(args.out).absolute()
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    fleet = out / "fleet"
    fleet.mkdir()
    bundle = out / "bundle"

    checks: dict[str, bool] = {}
    details: dict[str, object] = {}

    # One exclusive serving lease on HIP.
    first = start_server(fleet, out / "server-first", "exclusive", "serving")
    try:
        ready = read_line(first, 180)
        checks["first_ready"] = ready.get("op") == "ready"
        checks["first_reservation"] = ready.get("reservation") == "exclusive"
        checks["first_job_class"] = ready.get("job_class") == "serving"
        first_leases = ready.get("leases") or []
        checks["first_hip_lease"] = len(first_leases) == 1 and "-hip-" in first_leases[0]
        details["first_ready"] = ready

        # A second exclusive lease is refused.
        second = start_server(fleet, out / "server-second", "exclusive", "serving")
        _, second_err = second.communicate(timeout=180)
        checks["second_exclusive_refused"] = second.returncode != 0 and (
            "already reserved" in (second_err or "")
        )
        details["second_exclusive"] = {
            "exit": second.returncode,
            "stderr": (second_err or "")[-1000:],
        }

        # A shared lease behind the exclusive one is refused.
        shared = start_server(fleet, out / "server-shared", "shared", "serving")
        _, shared_err = shared.communicate(timeout=180)
        checks["shared_behind_exclusive_refused"] = shared.returncode != 0 and (
            "exclusively reserved" in (shared_err or "")
        )
        details["shared_behind_exclusive"] = {
            "exit": shared.returncode,
            "stderr": (shared_err or "")[-1000:],
        }

        # Status and audit show the exclusive reservation and the split fields.
        code, status, err = run_json(
            ["status", "--fleet-dir", str(fleet), "--capacity", "2", "--json"]
        )
        checks["status_exit"] = code == 0
        targets = {target.get("target"): target for target in status.get("targets") or []}
        hip = targets.get("hip") or {}
        leases = hip.get("leases") or []
        checks["status_exclusive"] = (
            hip.get("exclusive") == 1
            and hip.get("reserved_contexts") == 2
            and hip.get("available") == 0
            and hip.get("verdict") == "reserved"
        )
        checks["status_lease_fields"] = bool(
            leases
            and leases[0].get("schema") == "jotnar.lease/2"
            and leases[0].get("reservation") == "exclusive"
            and leases[0].get("job_class") == "serving"
            and leases[0].get("gpu_contexts") == 1
            and leases[0].get("cpu_slots") == 0
        )
        code, report, err = run_json(
            ["audit", "--fleet-dir", str(fleet), "--capacity", "2", "--json"]
        )
        checks["audit_exit"] = code == 0
        checks["audit_ok"] = report.get("ok") is True
        details["status"] = status
        details["audit"] = report

        # The tiny batch bundle places both stages on HIP, behind the exclusive
        # lease. A short wait turns the deferral into a recorded rejection.
        generated = subprocess.run(
            [
                str(CONTROLLER),
                "bundle-gpu",
                "--listing",
                str(LISTING),
                "--generate",
                "64x64x3",
                "--items",
                "1",
                "--out",
                str(bundle),
                "--name",
                "reservation-probe",
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        checks["bundle_generated"] = generated.returncode == 0
        if generated.returncode != 0:
            details["bundle_stderr"] = generated.stderr[-1000:]
        else:
            rejected_ledger = out / "rejected-run"
            rejected = subprocess.run(
                batch_command(bundle, rejected_ledger, fleet, 800),
                cwd=ROOT,
                capture_output=True,
                text=True,
            )
            receipt_path = rejected_ledger / "receipt.json"
            receipt = (
                json.loads(receipt_path.read_text()) if receipt_path.exists() else {}
            )
            stages = ((receipt.get("fleet") or {}).get("stages") or {}).values()
            rejections = []
            saw_exclusive = False
            for entry in stages:
                admission = entry.get("admission") or {}
                if admission.get("decision") == "rejected":
                    rejections.append(admission)
                for lease in admission.get("exclusive_leases") or []:
                    if lease.get("reservation") == "exclusive":
                        saw_exclusive = True
            checks["batch_rejected"] = rejected.returncode != 0 and bool(rejections)
            checks["batch_reason_names_exclusive"] = bool(
                rejections and "exclusively reserved" in (rejections[0].get("reason") or "")
            )
            checks["batch_saw_exclusive_lease"] = saw_exclusive
            details["batch_rejection"] = {
                "exit": rejected.returncode,
                "admissions": rejections,
                "stderr": (rejected.stderr or "")[-1000:],
            }
    finally:
        if first.poll() is None and first.stdin is not None:
            first.stdin.write(json.dumps({"op": "shutdown"}) + "\n")
            first.stdin.flush()
            try:
                first.wait(timeout=30)
            except subprocess.TimeoutExpired:
                first.kill()
                first.wait(timeout=10)

    # After the exclusive lease is released, the same batch run admits.
    code, status, _ = run_json(
        ["status", "--fleet-dir", str(fleet), "--capacity", "2", "--json"]
    )
    checks["released_status_exit"] = code == 0
    checks["released_no_leases"] = all(
        not (target.get("leases") or []) for target in status.get("targets") or []
    )
    if checks.get("bundle_generated"):
        admitted_ledger = out / "admitted-run"
        admitted = subprocess.run(
            batch_command(bundle, admitted_ledger, fleet, 60_000),
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        admitted_receipt_path = admitted_ledger / "receipt.json"
        admitted_receipt = (
            json.loads(admitted_receipt_path.read_text())
            if admitted_receipt_path.exists()
            else {}
        )
        admitted_stages = (
            ((admitted_receipt.get("fleet") or {}).get("stages") or {}).values()
        )
        admitted_admissions = [
            entry.get("admission") or {}
            for entry in admitted_stages
            if (entry.get("admission") or {}).get("decision") == "admitted"
        ]
        checks["batch_admitted_after_release"] = admitted.returncode == 0 and bool(
            admitted_admissions
        )
        checks["batch_admitted_has_fields"] = all(
            admission.get("reservation") == "shared"
            and admission.get("job_class") == "batch"
            and admission.get("gpu_contexts") == 1
            for admission in admitted_admissions
        )
        details["after_release"] = {
            "exit": admitted.returncode,
            "status": status,
            "admissions": admitted_admissions,
            "stderr": (admitted.stderr or "")[-1000:],
        }
    else:
        checks["batch_admitted_after_release"] = False
        checks["batch_admitted_has_fields"] = False

    ok = all(checks.values())
    summary = {
        "schema": "jotnar.fleet.reservation_gate/1",
        "ok": ok,
        "checks": checks,
        "proves": [
            "a second exclusive lease on a target is refused with the holder",
            "a shared lease behind an exclusive lease is refused",
            "batch admission on an exclusively reserved target rejects with the exclusive lease named",
            "the lease carries reservation, job_class, gpu_contexts, and cpu_slots",
            "after release the same batch run admits and records the v2 fields",
        ],
        "does_not_prove": [
            "GPU preemption or context sharing",
            "controller/CPU leases (slice B)",
            "deadline ordering (slice C)",
        ],
        "details": details,
        "evidence": {
            "fleet": str(fleet),
            "summary": str(out / "fleet-reservation-gate.json"),
        },
    }
    (out / "fleet-reservation-gate.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
