#!/usr/bin/env python3
"""Fleet audit/status gate (slice F).

Builds a clean fleet directory, a crafted-bad directory for each invariant,
and asks a real controller (`jotnar-model-serve`) to register leases. The gate
checks that:

  * `status` reports the clean directory's leases/admissions/waiters and
    capacity math;
  * `status` sees the same lease ids a live controller reported in `ready`;
  * `audit` passes clean and exits 1 on malformed/schema/id/expiry/capacity
    anomalies;
  * `--reap` removes only expired artifacts and never malformed files.

It does not submit GPU work, so it is cheap and independent of the runner.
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
CHECKPOINT = ROOT / "demos" / "model-block" / "trained-causal"
LISTING_DIR = ROOT / "demos" / "model-block"

ANDROID = 4_000_000_000_000  # far-future Unix ms


def now_ms() -> int:
    return int(time.time() * 1000)


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")


def lease(
    id: str,
    target: str,
    *,
    owner: str = "test:1",
    cls: str = "interactive",
    slots: int = 1,
    schema: str = "jotnar.lease/1",
    expires_ms: int | None = None,
    created_ms: int | None = None,
) -> dict:
    now = now_ms()
    return {
        "schema": schema,
        "id": id,
        "owner": owner,
        "class": cls,
        "target": target,
        "slots": slots,
        "created_ms": created_ms if created_ms is not None else now - 1000,
        "renewed_ms": now,
        "expires_ms": expires_ms if expires_ms is not None else now + 60_000,
        "pid": 1,
    }


def lease_v2(
    id: str,
    target: str,
    *,
    owner: str = "test:1",
    reservation: str = "shared",
    job_class: str = "interactive",
    contexts: int = 1,
    expires_ms: int | None = None,
) -> dict:
    now = now_ms()
    return {
        "schema": "jotnar.lease/2",
        "id": id,
        "owner": owner,
        "reservation": reservation,
        "job_class": job_class,
        "target": target,
        "gpu_contexts": contexts,
        "cpu_slots": 0,
        "deadline_ms": None,
        "affinity": {},
        "created_ms": now - 1000,
        "renewed_ms": now,
        "expires_ms": expires_ms if expires_ms is not None else now + 60_000,
        "pid": 1,
    }


def admission(id: str, target: str, expires_ms: int | None = None) -> dict:
    now = now_ms()
    return {
        "schema": "jotnar.fleet.admission/1",
        "id": id,
        "owner": "test:1",
        "class": "batch",
        "target": target,
        "stage": "demo",
        "granted_ms": now,
        "expires_ms": expires_ms if expires_ms is not None else now + 60_000,
    }


def waiter(id: str, target: str, expires_ms: int | None = None) -> dict:
    now = now_ms()
    return {
        "schema": "jotnar.fleet.waiter/1",
        "id": id,
        "owner": "test:1",
        "target": target,
        "stage": "demo",
        "requested_ms": now,
        "seen_ms": now,
        "expires_ms": expires_ms if expires_ms is not None else now + 60_000,
    }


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


def clean_fleet(out: Path) -> Path:
    fleet = out / "clean-fleet"
    write_json(fleet / "leases" / "live-lease.json", lease("live-lease", "cuda"))
    write_json(
        fleet / "admissions" / "live-stage.json", admission("live-stage", "cuda")
    )
    write_json(fleet / "waiters" / "live-waiter.json", waiter("live-waiter", "hip"))
    return fleet


def bad_fleet(out: Path, name: str) -> Path:
    fleet = out / "bad" / name
    if name == "malformed":
        (fleet / "leases").mkdir(parents=True)
        (fleet / "leases" / "bad.json").write_text("{not json")
    elif name == "schema":
        write_json(
            fleet / "leases" / "bad-schema.json",
            lease("bad-schema", "cuda", schema="jotnar.lease/9"),
        )
    elif name == "duplicate":
        value = lease("dup", "cuda")
        write_json(fleet / "leases" / "first.json", value)
        write_json(fleet / "leases" / "second.json", value)
    elif name == "expired":
        write_json(
            fleet / "leases" / "expired.json",
            lease("expired", "cuda", expires_ms=now_ms() - 10_000),
        )
    elif name == "capacity":
        write_json(fleet / "leases" / "one.json", lease("one", "cuda"))
        write_json(fleet / "leases" / "two.json", lease("two", "cuda"))
    elif name == "owner":
        write_json(
            fleet / "leases" / "ownerless.json",
            lease("ownerless", "cuda", owner=""),
        )
    elif name == "exclusive":
        write_json(
            fleet / "leases" / "one.json",
            lease_v2("one", "cuda", owner="a", reservation="exclusive", job_class="serving"),
        )
        write_json(
            fleet / "leases" / "two.json",
            lease_v2("two", "cuda", owner="b", reservation="exclusive", job_class="serving"),
        )
    else:
        raise ValueError(name)
    return fleet


def real_controller(out: Path, cuda: str, hip: str) -> dict:
    fleet = out / "controller-fleet"
    fleet.mkdir(parents=True)
    log = open(out / "controller.log", "w")
    proc = subprocess.Popen(
        [
            str(SERVER),
            "--checkpoint",
            str(CHECKPOINT),
            "--listing-dir",
            str(LISTING_DIR),
            "--cuda",
            cuda,
            "--hip",
            hip,
            "--token",
            "test",
            "--fleet-dir",
            str(fleet),
            "--lease-ms",
            "60000",
            "--work-dir",
            str(out / "controller-work"),
            "--placement",
            "single-hip",
        ],
        cwd=ROOT,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=log,
        text=True,
    )
    try:
        ready = read_line(proc, 180)
        if ready.get("op") != "ready":
            raise RuntimeError(f"controller did not become ready: {ready}")
        ids = list(ready.get("leases") or [])
        code, status, err = run_json(
            ["status", "--fleet-dir", str(fleet), "--capacity", "2", "--json"]
        )
        if code != 0:
            raise RuntimeError(f"status failed: {err}")
        seen = {
            lease_value.get("id")
            for target in status.get("targets") or []
            for lease_value in target.get("leases") or []
        }
        missing = [lease_id for lease_id in ids if lease_id not in seen]
        if missing:
            raise RuntimeError(f"status did not see controller leases: {missing}")
        proc.stdin.write(json.dumps({"op": "shutdown"}) + "\n")
        proc.stdin.flush()
        proc.wait(timeout=30)
        code, after, err = run_json(
            ["status", "--fleet-dir", str(fleet), "--capacity", "2", "--json"]
        )
        if code != 0:
            raise RuntimeError(f"status after shutdown failed: {err}")
        remaining = {
            lease_value.get("id")
            for target in after.get("targets") or []
            for lease_value in target.get("leases") or []
        }
        leaked = [lease_id for lease_id in ids if lease_id in remaining]
        if leaked:
            raise RuntimeError(f"controller leases survived shutdown: {leaked}")
        return {"leases": ids, "status_after_shutdown": after}
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=10)
        log.close()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cuda", default=mc.DEFAULT_CUDA)
    ap.add_argument("--hip", default=mc.DEFAULT_HIP)
    ap.add_argument("--out", default="/tmp/opencode/fleet-audit-gate")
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
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            print(result.stdout)
            print(result.stderr)
            raise SystemExit("build failed")
    for path in (FLEET, SERVER, CHECKPOINT):
        if not path.exists():
            print(f"missing {path}; run without --no-build")
            return 2

    out = Path(args.out).absolute()
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    checks: dict[str, bool] = {}
    details: dict[str, object] = {}

    # 1. Clean directory.
    fleet = clean_fleet(out)
    code, status, err = run_json(
        ["status", "--fleet-dir", str(fleet), "--capacity", "2", "--json"]
    )
    checks["status_clean_exit"] = code == 0
    checks["status_clean_schema"] = status.get("schema") == "jotnar.fleet.status/1"
    checks["status_clean_verdict"] = status.get("verdict") == "clean"
    targets = {target.get("target"): target for target in status.get("targets") or []}
    cuda = targets.get("cuda") or {}
    hip = targets.get("hip") or {}
    checks["status_cuda_reserved"] = cuda.get("reserved_slots") == 1
    checks["status_cuda_admitted"] = len(cuda.get("admissions") or []) == 1
    checks["status_cuda_available"] = cuda.get("available") == 0
    checks["status_cuda_saturated"] = cuda.get("verdict") == "saturated"
    checks["status_hip_waiting"] = hip.get("verdict") == "waiting"
    checks["status_totals"] = (status.get("totals") or {}).get("leases") == 1

    code, report, err = run_json(
        ["audit", "--fleet-dir", str(fleet), "--capacity", "2", "--json"]
    )
    checks["audit_clean_exit"] = code == 0
    checks["audit_clean_ok"] = report.get("ok") is True
    checks["audit_clean_no_anomalies"] = report.get("anomalies") == []
    details["clean_status"] = status
    details["clean_audit"] = report

    # 1b. Lease v2: exclusive on one target, shared + admission on another.
    v2_fleet = out / "v2-fleet"
    write_json(
        v2_fleet / "leases" / "model-cuda.json",
        lease_v2("model-cuda", "cuda", reservation="exclusive", job_class="serving"),
    )
    write_json(
        v2_fleet / "leases" / "stream-hip.json",
        lease_v2("stream-hip", "hip", reservation="shared", job_class="interactive"),
    )
    write_json(v2_fleet / "admissions" / "batch-hip.json", admission("batch-hip", "hip"))
    code, status, err = run_json(
        ["status", "--fleet-dir", str(v2_fleet), "--capacity", "2", "--json"]
    )
    checks["status_v2_exit"] = code == 0
    targets = {target.get("target"): target for target in status.get("targets") or []}
    cuda = targets.get("cuda") or {}
    hip = targets.get("hip") or {}
    checks["status_v2_exclusive_reserved"] = (
        cuda.get("exclusive") == 1
        and cuda.get("reserved_contexts") == 2
        and cuda.get("available") == 0
        and cuda.get("verdict") == "reserved"
    )
    checks["status_v2_shared_saturated"] = (
        hip.get("shared_contexts") == 1
        and hip.get("exclusive") == 0
        and hip.get("available") == 0
        and hip.get("verdict") == "saturated"
    )
    code, report, err = run_json(
        ["audit", "--fleet-dir", str(v2_fleet), "--capacity", "2", "--json"]
    )
    checks["audit_v2_exit"] = code == 0
    checks["audit_v2_ok"] = report.get("ok") is True
    details["v2_status"] = status
    details["v2_audit"] = report

    # 2. A real controller registers leases and status sees them.
    controller = real_controller(out, args.cuda, args.hip)
    checks["controller_leases_registered"] = bool(controller["leases"])
    checks["controller_status_matched"] = True
    checks["controller_leases_released"] = True
    details["controller"] = controller

    # 3. Crafted-bad directories.
    expected = {
        "malformed": "invalid-json",
        "schema": "schema",
        "duplicate": "duplicate-id",
        "expired": "expired-lease",
        "capacity": "capacity-overflow",
        "owner": "owner-empty",
        "exclusive": "exclusive-conflict",
    }
    bad_results: dict[str, object] = {}
    for name, kind in expected.items():
        fleet = bad_fleet(out, name)
        code, report, err = run_json(
            ["audit", "--fleet-dir", str(fleet), "--capacity", "1", "--json"]
        )
        kinds = [anomaly.get("kind") for anomaly in report.get("anomalies") or []]
        bad_results[name] = {"exit": code, "kinds": kinds, "stderr": err}
        checks[f"bad_{name}_exit"] = code == 1
        checks[f"bad_{name}_kind"] = kind in kinds
    details["bad"] = bad_results

    # 4. Reap is explicit and only removes expired artifacts.
    reap_fleet = out / "reap-fleet"
    write_json(
        reap_fleet / "leases" / "expired.json",
        lease("expired", "cuda", expires_ms=now_ms() - 10_000),
    )
    write_json(reap_fleet / "leases" / "live.json", lease("live", "cuda"))
    (reap_fleet / "leases" / "bad.json").write_text("{not json")
    code, report, _ = run_json(
        ["audit", "--fleet-dir", str(reap_fleet), "--capacity", "1", "--json"]
    )
    checks["reap_not_implicit_exit"] = code == 1
    checks["reap_not_implicit_file"] = (reap_fleet / "leases" / "expired.json").exists()
    code, report, _ = run_json(
        [
            "audit",
            "--fleet-dir",
            str(reap_fleet),
            "--capacity",
            "1",
            "--json",
            "--reap",
        ]
    )
    checks["reap_exit_still_bad"] = code == 1
    checks["reap_removed_expired"] = not (reap_fleet / "leases" / "expired.json").exists()
    checks["reap_kept_live"] = (reap_fleet / "leases" / "live.json").exists()
    checks["reap_kept_malformed"] = (reap_fleet / "leases" / "bad.json").exists()
    checks["reap_count"] = len(report.get("reaped") or []) == 1
    details["reap"] = report

    # 5. A clean directory with capacity 1 and one lease is not an overflow.
    one_lease = out / "one-lease-fleet"
    write_json(one_lease / "leases" / "only.json", lease("only", "cuda"))
    code, report, _ = run_json(
        ["audit", "--fleet-dir", str(one_lease), "--capacity", "1", "--json"]
    )
    checks["clean_capacity_one_exit"] = code == 0
    checks["clean_capacity_one_ok"] = report.get("ok") is True

    ok = all(checks.values())
    summary = {
        "schema": "jotnar.fleet.audit_gate/1",
        "ok": ok,
        "fleet_cli": str(FLEET),
        "checks": checks,
        "proves": [
            "status reads leases, admissions, and waiters per target with capacity math",
            "status sees the lease ids a live controller registered and releases",
            "audit is clean on a clean directory and nonzero on crafted bad directories",
            "audit catches malformed JSON, wrong schema, duplicate ids, expiry, capacity overflow, empty owners, and exclusive conflicts",
            "audit never reaps without --reap and never removes malformed files",
        ],
        "does_not_prove": [
            "GPU admission or execution (this gate does not submit work)",
            "GPU scheduling under an exclusive reservation (the reservation gate covers that)",
        ],
        "details": details,
        "evidence": {
            "clean_fleet": str(out / "clean-fleet"),
            "bad_fleets": str(out / "bad"),
            "summary": str(out / "fleet-audit-gate.json"),
        },
    }
    (out / "fleet-audit-gate.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
