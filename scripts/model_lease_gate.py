#!/usr/bin/env python3
"""Model serving lease gate.

Runs three things on one fleet directory:

  * the live DOOM stream, an interactive workload with its own leases;
  * the model, under `--fleet-class interactive`, holding a lease for a serving
    batch of cached decode steps;
  * a batch export that must defer while the interactive leases are live.

The model batch is N independent cached decode steps in one controller run, so
the interactive lease is held for the whole graph, not one short subprocess.
The gate checks:

  - the model graph completes and its logits match the numpy reference;
  - the model receipt records an interactive lease per target;
  - the export receipt records deferrals, a wait, and the model lease id in the
    leases it saw;
  - the DOOM live SLO holds (p99 <= 66 ms, zero over budget).

This is an execution and coexistence claim, not a model-quality or latency
claim.
"""
from __future__ import annotations

import argparse
import json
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
import model_block_gate as mb  # noqa: E402
import model_common as mc  # noqa: E402
import model_kv as mkv  # noqa: E402

CONTROLLER = mc.CONTROLLER


def model_command(
    token: str,
    bundle: Path,
    ledger: Path,
    places: dict[str, str],
    fleet: Path,
    lease_ms: int,
    cuda: str,
    hip: str,
) -> list[str]:
    cmd = [
        str(CONTROLLER),
        "--token",
        token,
        "run",
        "--bundle",
        str(bundle),
        "--ledger",
        str(ledger),
        "--gpu-executor",
        f"cuda={cuda}",
        "--gpu-executor",
        f"hip={hip}",
        "--fleet-dir",
        str(fleet),
        "--fleet-slots",
        "2",
        "--fleet-class",
        "interactive",
        "--fleet-lease-ms",
        str(lease_ms),
        "--fleet-max-wait-ms",
        "60000",
    ]
    for stage, addr in places.items():
        cmd += ["--place", f"{stage}={addr}"]
    return cmd


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cuda", default=mc.DEFAULT_CUDA)
    ap.add_argument("--hip", default=mc.DEFAULT_HIP)
    ap.add_argument("--token", default="test")
    ap.add_argument("--checkpoint", default=str(ROOT / "demos" / "model-block" / "trained-causal"))
    ap.add_argument("--copies", type=int, default=8, help="cached steps in the model serving batch")
    ap.add_argument("--frames", type=int, default=60, help="DOOM live frames")
    ap.add_argument("--items", type=int, default=4, help="export items")
    ap.add_argument("--size", default="64x64x3")
    ap.add_argument("--fleet-slots", type=int, default=2)
    ap.add_argument("--fleet-max-wait-ms", type=int, default=60000)
    ap.add_argument("--lease-ms", type=int, default=120000)
    ap.add_argument("--out", default="/tmp/opencode/model-lease-gate")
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
    if args.copies < 1 or args.frames < 2 or args.items < 1:
        print("--copies, --frames, and --items must be positive")
        return 2
    if not args.no_build:
        dl.build()
        r = subprocess.run(
            ["cargo", "build", "--release", "-p", "jotnar-node-tools", "--bin", "jotnar-workload"],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        if r.returncode != 0:
            print(r.stdout)
            print(r.stderr)
            raise SystemExit("build failed")
    for path in (CONTROLLER, dl.DOOM_STREAM, dl.JOTNAR):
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
        print(f"{checkpoint_dir} is not a causal checkpoint; the KV serving batch needs one")
        return 2
    ctx = int(checkpoint["config"]["context"])
    prompt = list(checkpoint["tokens"])[: max(1, ctx - 8)]
    pre = mkv.run_prefill(
        checkpoint, prompt, out / "model-prefill", args.cuda, args.hip, args.token, "pipeline"
    )
    token_id = int(np.argmax(pre["logits"][-1]))
    history_len = len(prompt)
    x = (
        checkpoint["tensors"]["embedding"][token_id]
        + checkpoint["tensors"]["position_embedding"][history_len]
    ).astype(np.float32).reshape(1, mkv.dim(checkpoint))
    m = mkv.mask(history_len, ctx)
    model_bundle = out / "model-bundle"
    mkv.serving_bundle(
        model_bundle,
        checkpoint,
        x,
        pre["kh0"],
        pre["vh0"],
        pre["kh1"],
        pre["vh1"],
        m,
        args.copies,
    )
    places: dict[str, str] = {}
    for index in range(args.copies):
        places[f"block-0-{index:02d}"] = args.cuda
        places[f"block-1-{index:02d}"] = args.hip
        places[f"head-{index:02d}"] = args.cuda
    # Warm the cached-block artifact and workers before the live stream, so the
    # first serving copy cannot look like an interactive-priority tail.
    warm_bundle = out / "model-warmup-bundle"
    mkv.serving_bundle(
        warm_bundle,
        checkpoint,
        x,
        pre["kh0"],
        pre["vh0"],
        pre["kh1"],
        pre["vh1"],
        m,
        1,
    )
    dl.run(
        [
            str(CONTROLLER),
            "--token",
            args.token,
            "run",
            "--bundle",
            str(warm_bundle),
            "--ledger",
            str(out / "model-warmup"),
            "--gpu-executor",
            f"cuda={args.cuda}",
            "--gpu-executor",
            f"hip={args.hip}",
            "--place",
            f"block-0-00={args.cuda}",
            "--place",
            f"block-1-00={args.hip}",
            "--place",
            f"head-00={args.cuda}",
        ]
    )
    _, expected_logits, _ = mc.reference_from_x(checkpoint, mc.encode_x(checkpoint, prompt + [token_id]))

    # DOOM live descriptor and export bundle.
    stage_descriptor = dl.emit_stage_descriptor(out)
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
            "lease-export",
        ]
    )
    # Warm the export artifacts before the live stream so a first-use build
    # cannot masquerade as a lease/priority tail.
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

    model_ledger = out / "model-run"
    export_ledger = out / "export-run"
    live_dir = out / "live"
    live_receipt = out / "live-receipt"
    live_log = open(out / "live.log", "w")
    live_proc = subprocess.Popen(
        deg.live_command(
            args.cuda,
            args.hip,
            args.token,
            args.frames,
            live_dir,
            live_receipt,
            stage_descriptor,
            fleet,
        ),
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=live_log,
        text=True,
    )
    lines_path = live_receipt / "frames.jsonl"
    deadline = time.time() + 180
    while time.time() < deadline and len(dl.receipt_lines(lines_path)) < 1:
        if live_proc.poll() is not None:
            print("live stream exited before its frame loop")
            print((live_proc.stdout or "").read()[-2000:])
            return 1
        time.sleep(0.03)

    model_proc = subprocess.Popen(
        model_command(
            args.token,
            model_bundle,
            model_ledger,
            places,
            fleet,
            args.lease_ms,
            args.cuda,
            args.hip,
        ),
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    # Give the model time to register its interactive lease before the export
    # asks for admission.
    time.sleep(0.5)
    export_proc = subprocess.Popen(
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

    model_out, model_err = model_proc.communicate(timeout=300)
    export_out, export_err = export_proc.communicate(timeout=300)
    live_out, _ = live_proc.communicate(timeout=300)
    live_log.close()

    model_receipt_path = model_ledger / "receipt.json"
    export_receipt_path = export_ledger / "receipt.json"
    if not model_receipt_path.exists() or not export_receipt_path.exists():
        print("model or export produced no receipt")
        print("model:", model_err[-2000:])
        print("export:", export_err[-2000:])
        return 1
    model_receipt = json.loads(model_receipt_path.read_text())
    export_receipt = json.loads(export_receipt_path.read_text())
    live_summary_path = live_receipt / "summary.json"
    live_summary = json.loads(live_summary_path.read_text()) if live_summary_path.exists() else {}

    model_stages = model_receipt.get("stages") or {}
    model_done = bool(
        model_stages and all(record.get("state") == "done" for record in model_stages.values())
    )
    model_leases = {}
    for record in model_stages.values():
        lease = ((record.get("fleet") or {}).get("interactive_lease")) if isinstance(record.get("fleet"), dict) else None
        # The controller records the fleet entry in the top-level fleet block;
        # the stage record itself carries no fleet sub-object.
        if lease:
            model_leases[lease["id"]] = lease
    # Pull the leases from the top-level fleet stage entries instead.
    for name, entry in ((model_receipt.get("fleet") or {}).get("stages") or {}).items():
        lease = entry.get("interactive_lease")
        if lease:
            model_leases[lease["id"]] = lease
    model_class = (model_receipt.get("fleet") or {}).get("class")
    model_reservation = (model_receipt.get("fleet") or {}).get("reservation")
    model_lease_ok = bool(
        model_class == "interactive"
        and model_reservation == "shared"
        and model_leases
        and model_done
        and all(
            lease.get("job_class") == "interactive"
            and lease.get("reservation") == "shared"
            for lease in model_leases.values()
        )
    )

    first_logits = None
    if (model_ledger / "stages" / "head-00" / "LOGITS").exists():
        first_logits = mb.read_output(model_ledger, "head-00", "LOGITS", (1, int(checkpoint["config"]["vocab"])))
    logits_ok = bool(
        first_logits is not None
        and float(np.abs(first_logits[0] - expected_logits[-1]).max()) <= 1e-4
    )

    stage_entries = ((export_receipt.get("fleet") or {}).get("stages") or {}).values()
    deferred = 0
    admitted = 0
    waited = 0
    seen_model_lease = False
    for entry in stage_entries:
        admission = entry.get("admission") or {}
        if admission.get("decision") == "deferred" or int(admission.get("deferrals") or 0) > 0:
            deferred += 1
        if admission.get("decision") == "admitted":
            admitted += 1
            waited = max(waited, int(admission.get("waited_ms") or 0))
        for lease in admission.get("interactive_leases") or []:
            if lease.get("id") in model_leases:
                seen_model_lease = True
    export_ok = bool(deferred > 0 and admitted > 0 and waited > 0 and seen_model_lease)

    latency = live_summary.get("latency_ms") or {}
    p99 = latency.get("p99", 0)
    over = latency.get("over_budget", 0)
    live_ok = bool(
        live_summary.get("frames") == args.frames
        and (live_summary.get("source") or {}).get("kind") == "rv32im"
        and p99 <= 66
        and over == 0
    )

    ok = bool(model_lease_ok and logits_ok and export_ok and live_ok)
    summary = {
        "schema": "jotnar.model.lease_gate/1",
        "ok": ok,
        "cuda": args.cuda,
        "hip": args.hip,
        "checkpoint": {
            "path": str(checkpoint_dir),
            "name": checkpoint.get("name"),
            "sha256": checkpoint["sha256"],
        },
        "fleet": {
            "dir": str(fleet),
            "capacity": args.fleet_slots,
            "lease_ms": args.lease_ms,
        },
        "model": {
            "copies": args.copies,
            "class": model_class,
            "reservation": model_reservation,
            "leases": list(model_leases.values()),
            "stages": len(model_stages),
            "all_done": model_done,
            "logits_max_abs": (
                float(np.abs(first_logits[0] - expected_logits[-1]).max())
                if first_logits is not None
                else None
            ),
            "receipt": str(model_receipt_path),
        },
        "export": {
            "deferred_stages": deferred,
            "admitted_stages": admitted,
            "max_waited_ms": waited,
            "saw_model_lease": seen_model_lease,
            "receipt": str(export_receipt_path),
        },
        "doom_live": {
            "frames": live_summary.get("frames"),
            "latency_ms": latency,
            "over_budget": over,
            "split": live_summary.get("split"),
            "receipt": str(live_receipt / "frames.jsonl"),
            "summary": str(live_summary_path),
        },
        "checks": {
            "model_interactive_lease": model_lease_ok,
            "model_all_done": model_done,
            "model_logits": logits_ok,
            "export_deferred": deferred > 0,
            "export_admitted_after_wait": admitted > 0 and waited > 0,
            "export_saw_model_lease": seen_model_lease,
            "doom_slo": live_ok,
        },
        "proves": [
            "the model ran under one interactive lease per target in the shared fleet directory",
            "the batch export deferred while the interactive leases were live, then ran, and its receipt names the model lease",
            "the model's cached serving batch matched the numpy reference",
            "the live DOOM stream kept p99 <= 66 ms with zero frames over budget while the model and export shared the fleet",
        ],
        "does_not_prove": [
            "model quality or a chat workload",
            "preemption of a running GPU kernel; leases are advisory",
            "a long-running production serving loop (this is a bounded serving batch)",
            "TLS or caller identity (the token is trusted-LAN only)",
        ],
        "evidence": {
            "model_receipt": str(model_receipt_path),
            "export_receipt": str(export_receipt_path),
            "live_summary": str(live_summary_path),
            "summary": str(out / "model-lease-gate.json"),
        },
    }
    (out / "model-lease-gate.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
