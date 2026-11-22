#!/usr/bin/env python3
"""Long-lived Rust model serving gate.

Runs three things on one fleet directory:

  * the live DOOM stream (interactive);
  * `jotnar-model-serve`, a long-lived controller that holds a lease, owns the
    per-session K/V cache, and answers JSONL requests;
  * a batch export that must defer while the interactive leases are live.

The model leg sends:
  new session prompt / decode 2;
  continuation decode 2;
  continuation decode 8 (crosses max context and evicts).

Every response is compared to the numpy reference. The eviction event is
checked at its reset window, not against the long conversation. The export
receipt must name the server lease, and the DOOM SLO must hold.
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

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import doom_export_gate as deg  # noqa: E402
import doom_gpu_contention_gate as batch_gate  # noqa: E402
import doom_live_gate as dl  # noqa: E402
import model_common as mc  # noqa: E402
import model_decode_gate as mdg  # noqa: E402

SERVER = ROOT / "target" / "release" / "jotnar-model-serve"
CONTROLLER = mc.CONTROLLER


def read_line(proc: subprocess.Popen, timeout: float) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        ready, _, _ = select.select([proc.stdout], [], [], 0.1)
        if ready:
            line = proc.stdout.readline()
            if line:
                return json.loads(line)
        if proc.poll() is not None:
            raise RuntimeError("server exited before a response")
    raise RuntimeError("timed out waiting for a server response")


def send(proc: subprocess.Popen, request: dict, timeout: float = 120) -> dict:
    proc.stdin.write(json.dumps(request) + "\n")
    proc.stdin.flush()
    response = read_line(proc, timeout)
    if response.get("op") == "error":
        raise RuntimeError(f"server error: {response.get('error')}")
    return response


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cuda", default=mc.DEFAULT_CUDA)
    ap.add_argument("--hip", default=mc.DEFAULT_HIP)
    ap.add_argument("--token", default="test")
    ap.add_argument("--checkpoint", default=str(ROOT / "demos" / "model-block" / "trained-causal"))
    ap.add_argument("--frames", type=int, default=60)
    ap.add_argument("--items", type=int, default=4)
    ap.add_argument("--size", default="64x64x3")
    ap.add_argument("--fleet-slots", type=int, default=2)
    ap.add_argument("--fleet-max-wait-ms", type=int, default=60000)
    ap.add_argument("--lease-ms", type=int, default=120000)
    ap.add_argument(
        "--server-placement",
        default="single-hip",
        choices=["pipeline", "single-hip", "single-cuda"],
        help="model placement; the reserved-slot gate uses single-hip",
    )
    ap.add_argument(
        "--doom-hip",
        default="127.0.0.1:1",
        help="DOOM HIP endpoint; the reserved-slot gate uses a dead port so DOOM runs on CUDA",
    )
    ap.add_argument("--out", default="/tmp/opencode/model-serve-gate")
    ap.add_argument("--no-build", action="store_true")
    args = ap.parse_args()

    for addr in (args.cuda, args.hip):
        if not mc.reachable(addr):
            print(f"GPU runner is not reachable at {addr}")
            return 2
    for path in (dl.IMAGE, dl.WAD):
        if not path.exists():
            print(f"missing {path}")
            return 2
    if not args.no_build:
        dl.build()
        for cmd in (
            ["cargo", "build", "--release", "-p", "jotnar-node-tools", "--bin", "jotnar-workload"],
            ["cargo", "build", "--release", "-p", "jotnar-node-tools", "--bin", "jotnar-model-serve"],
        ):
            r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
            if r.returncode != 0:
                print(r.stdout)
                print(r.stderr)
                raise SystemExit("build failed")
    for path in (CONTROLLER, SERVER, dl.DOOM_STREAM, dl.JOTNAR):
        if not path.exists():
            print(f"missing {path}; run without --no-build")
            return 2

    out = Path(args.out).absolute()
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    fleet = out / "fleet"
    fleet.mkdir()

    checkpoint_dir = Path(args.checkpoint).absolute()
    checkpoint = mc.load_checkpoint(checkpoint_dir)
    if not checkpoint["config"].get("causal"):
        print(f"{checkpoint_dir} is not a causal checkpoint")
        return 2
    prompt = list(checkpoint["tokens"])[:8]
    prompt_hex = bytes(prompt).hex()

    # Export bundle and a cold-free warmup before the live stream.
    export_bundle = out / "export-bundle"
    dl.run(
        [
            str(CONTROLLER),
            "bundle-gpu",
            "--listing",
            str(dl.LISTING),
            "--generate",
            args.size,
            "--items",
            str(args.items),
            "--out",
            str(export_bundle),
            "--name",
            "serve-export",
        ]
    )
    dl.run(
        batch_gate.pipeline_command(
            str(CONTROLLER),
            args.token,
            export_bundle,
            out / "export-warmup",
            args.cuda,
            args.hip,
            args.items,
            None,
        )
    )

    stage_descriptor = dl.emit_stage_descriptor(out)
    receipt = out / "serve-receipt.jsonl"
    server_log = open(out / "server.log", "w")
    server = subprocess.Popen(
        [
            "nice",
            "-n",
            "10",
            str(SERVER),
            "--checkpoint",
            str(checkpoint_dir),
            "--listing-dir",
            str(ROOT / "demos" / "model-block"),
            "--cuda",
            args.cuda,
            "--hip",
            args.hip,
            "--token",
            args.token,
            "--fleet-dir",
            str(fleet),
            "--lease-ms",
            str(args.lease_ms),
            "--work-dir",
            str(out / "server-work"),
            "--receipt",
            str(receipt),
            "--placement",
            args.server_placement,
            "--job-class",
            "serving",
            "--reservation",
            "exclusive",
        ],
        cwd=ROOT,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=server_log,
        text=True,
    )
    ready = read_line(server, 120)
    if ready.get("op") != "ready":
        print(f"server did not become ready: {ready}")
        return 1
    lease_ids = ready.get("leases") or []
    if len(lease_ids) < 1:
        print(f"server did not register leases: {ready}")
        return 1
    if ready.get("reservation") != "exclusive":
        print(f"server did not register an exclusive reservation: {ready}")
        return 1
    if ready.get("job_class") != "serving":
        print(f"server did not use the serving job class: {ready}")
        return 1
    if not any("-hip-" in lease_id for lease_id in lease_ids):
        print(f"server did not reserve HIP: {ready}")
        return 1

    # Warm the model path before the DOOM stream so a first-use build cannot
    # masquerade as an interactive-priority tail.
    send(server, {"op": "generate", "session": "warm", "prompt_hex": prompt_hex, "decode": 2})

    live_dir = out / "live"
    live_receipt = out / "live-receipt"
    live_log = open(out / "live.log", "w")
    live_cmd = deg.live_command(
        args.cuda,
        args.doom_hip,
        args.token,
        args.frames,
        live_dir,
        live_receipt,
        stage_descriptor,
        fleet,
    )
    live_cmd += ["--fleet-reservation", "exclusive", "--fleet-job-class", "interactive"]
    live = subprocess.Popen(
        live_cmd,
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=live_log,
        text=True,
    )
    lines_path = live_receipt / "frames.jsonl"
    deadline = time.time() + 180
    while time.time() < deadline and len(dl.receipt_lines(lines_path)) < 1:
        if live.poll() is not None:
            print("live stream exited before its frame loop")
            return 1
        time.sleep(0.03)

    export_ledger = out / "export-run"
    export = subprocess.Popen(
        batch_gate.pipeline_command(
            str(CONTROLLER),
            args.token,
            export_bundle,
            export_ledger,
            args.cuda,
            args.hip,
            args.items,
            None,
            fleet=fleet,
            fleet_slots=args.fleet_slots,
            fleet_max_wait_ms=args.fleet_max_wait_ms,
        ),
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    requests = []
    r1 = send(server, {"op": "generate", "session": "s1", "prompt_hex": prompt_hex, "decode": 2})
    requests.append(("new", r1))
    r2 = send(server, {"op": "generate", "session": "s1", "decode": 2})
    requests.append(("continue", r2))
    r3 = send(server, {"op": "generate", "session": "s1", "decode": 8})
    requests.append(("evict", r3))
    # Let DOOM finish first: its exclusive CUDA lease releases, the export's
    # CUDA stage admits, and its HIP stage then defers behind the model's
    # exclusive HIP lease. The deferral record names the server lease.
    live_out, _ = live.communicate(timeout=300)
    live_log.close()
    time.sleep(1.0)
    health = send(server, {"op": "health"})
    send(server, {"op": "shutdown"})
    server.wait(timeout=30)
    server_log.close()

    export_out, export_err = export.communicate(timeout=300)

    ref1 = mdg.numpy_reference(checkpoint, prompt, 2)
    ref2 = mdg.numpy_reference(checkpoint, prompt, 4)
    checks = {
        "new_sequence": r1["sequence_hex"] == bytes(ref1["sequence"]).hex(),
        "continuation_sequence": r2["sequence_hex"] == bytes(ref2["sequence"]).hex(),
        "continuation_no_prefill": r2.get("prefill") is False,
        "cache_history_grew": int(r2.get("history_len", 0)) > int(r1.get("history_len", 0)),
    }
    eviction = {}
    if r3.get("evicted"):
        event = (r3.get("events") or [{}])[0]
        evict_prompt = list(bytes.fromhex(event.get("prompt_hex", "")))
        evict_ref = mdg.numpy_reference(checkpoint, evict_prompt, 1)
        eviction["argmax_match"] = int(event.get("argmax", -1)) == int(evict_ref["sequence"][-1])
        steps = r3.get("steps") or []
        index = next(
            (i for i, step in enumerate(steps) if step.get("source") == "evict-prefill"),
            None,
        )
        if index is not None and index + 1 < len(steps):
            after = steps[index + 1]
            if after.get("logits_hex"):
                got = np.frombuffer(bytes.fromhex(after["logits_hex"]), dtype="<f4")
                next_ref = mdg.numpy_reference(
                    checkpoint, evict_prompt + [evict_ref["sequence"][-1]], 1
                )
                want = next_ref["steps"][0]["logits"][-1]
                eviction["post_evict_logits_max_abs"] = float(np.abs(got - want).max())
                eviction["post_evict_logits_ok"] = eviction["post_evict_logits_max_abs"] <= 1e-4
        eviction["ok"] = bool(
            eviction.get("argmax_match") and eviction.get("post_evict_logits_ok")
        )
    checks["eviction"] = bool(r3.get("evicted") and eviction.get("ok"))

    receipt_lines = [
        json.loads(line) for line in receipt.read_text().splitlines() if line.strip()
    ]
    checks["receipt_requests"] = len(receipt_lines) >= 3
    checks["receipt_leases"] = all(line.get("lease_ids") for line in receipt_lines)

    export_receipt_path = export_ledger / "receipt.json"
    export_receipt = (
        json.loads(export_receipt_path.read_text()) if export_receipt_path.exists() else {}
    )
    deferred = admitted = waited = 0
    saw_server_lease = False
    saw_exclusive = False
    for entry in ((export_receipt.get("fleet") or {}).get("stages") or {}).values():
        admission = entry.get("admission") or {}
        if admission.get("decision") == "deferred" or int(admission.get("deferrals") or 0) > 0:
            deferred += 1
        if admission.get("decision") == "admitted":
            admitted += 1
            waited = max(waited, int(admission.get("waited_ms") or 0))
        for lease in admission.get("interactive_leases") or []:
            if lease.get("id") in lease_ids:
                saw_server_lease = True
            if lease.get("reservation") == "exclusive":
                saw_exclusive = True
        for lease in admission.get("exclusive_leases") or []:
            if lease.get("reservation") == "exclusive":
                saw_exclusive = True
    checks["export_deferred"] = deferred > 0
    checks["export_admitted_after_wait"] = admitted > 0 and waited > 0
    checks["export_saw_server_lease"] = saw_server_lease
    checks["export_saw_exclusive"] = saw_exclusive

    live_summary_path = live_receipt / "summary.json"
    live_summary = (
        json.loads(live_summary_path.read_text()) if live_summary_path.exists() else {}
    )
    checks["doom_skipped_dead_hip"] = any(
        skip.get("target") == "hip"
        for skip in ((live_summary.get("fleet") or {}).get("skips") or [])
    )
    latency = live_summary.get("latency_ms") or {}
    p99 = latency.get("p99", 0)
    over = latency.get("over_budget", 0)
    checks["doom_slo"] = bool(
        live_summary.get("frames") == args.frames
        and (live_summary.get("source") or {}).get("kind") == "rv32im"
        and p99 <= 66
        and over == 0
    )
    checks["doom_failover_recorded"] = bool(live_summary.get("failovers", 0) > 0)
    ok = all(checks.values())
    summary = {
        "schema": "jotnar.model.serve_gate/1",
        "ok": ok,
        "cuda": args.cuda,
        "hip": args.hip,
        "checkpoint": {
            "path": str(checkpoint_dir),
            "name": checkpoint.get("name"),
            "sha256": checkpoint["sha256"],
        },
        "fleet": {"dir": str(fleet), "capacity": args.fleet_slots, "lease_ms": args.lease_ms},
        "reserved_slot": {
            "model": args.server_placement,
            "model_reservation": ready.get("reservation"),
            "model_job_class": ready.get("job_class"),
            "doom_reservation": "exclusive",
            "doom_job_class": "interactive",
            "doom_cuda": args.cuda,
            "doom_hip": args.doom_hip,
            "note": "the model holds the HIP slot; DOOM runs its split with the HIP endpoint dead and fails over to CUDA",
        },
        "server": {
            "ready": ready,
            "health": health,
            "lease_ids": lease_ids,
            "requests": [
                {
                    "kind": kind,
                    "sequence_hex": response.get("sequence_hex"),
                    "generated_hex": response.get("generated_hex"),
                    "prefill": response.get("prefill"),
                    "evicted": response.get("evicted"),
                    "history_len": response.get("history_len"),
                }
                for kind, response in requests
            ],
            "eviction": eviction,
            "receipt": str(receipt),
        },
        "export": {
            "deferred_stages": deferred,
            "admitted_stages": admitted,
            "max_waited_ms": waited,
            "saw_server_lease": saw_server_lease,
            "saw_exclusive": saw_exclusive,
            "receipt": str(export_receipt_path),
            "stderr_tail": (export_err or "")[-1000:],
        },
        "doom_live": {
            "frames": live_summary.get("frames"),
            "latency_ms": latency,
            "over_budget": over,
            "split": live_summary.get("split"),
            "summary": str(live_summary_path),
        },
        "checks": checks,
        "proves": [
            "the Rust server answered multiple JSONL requests from one long-lived process",
            "the server held an exclusive serving lease for its lifetime and the export receipt names it",
            "new-session and continuation outputs matched numpy exactly",
            "the max-context eviction re-prefilled the reset window and its next cached logits matched numpy",
            "with the model on an exclusive HIP slot and DOOM failing over to CUDA, the live DOOM stream kept p99 <= 66 ms with zero frames over budget",
        ],
        "does_not_prove": [
            "model quality or a chat workload",
            "multi-tenant fairness, request queues, or preemption",
            "a sliding-window cache; eviction is a recompute",
            "sharing one GPU with DOOM while holding the 66 ms SLO (the shared-context run showed 100-450 ms tails)",
            "TLS or caller identity (the token is trusted-LAN only)",
        ],
        "evidence": {
            "server_receipt": str(receipt),
            "export_receipt": str(export_receipt_path),
            "live_summary": str(live_summary_path),
            "summary": str(out / "model-serve-gate.json"),
        },
    }
    (out / "model-serve-gate.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
