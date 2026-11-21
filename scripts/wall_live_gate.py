#!/usr/bin/env python3
"""Live camera wall gate (phase 2).

One command that proves the wall on the real camera source, not only on a
synthetic clip:

  1. live camera -> 2x2 tiled upscale on 1 CUDA + 3 HIP -> frames sink, while
     recording every source frame the controller consumed;
  2. replay that exact recorded source on one CUDA node and compare every live
     wall frame byte-for-byte;
  3. render the wall HUD head-lessly from the same source and check the bands
     without changing the wall region;
  4. a short failover leg with the HIP endpoint dead, still exact.

The SLO is a warm-worker SLO: three warm-up frames are excluded, and the gate
records that the first frame after a cold worker start is not measured. The
receipt is the source of truth; this script only orchestrates and compares.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import video_wall_gate as vw  # noqa: E402

HUD_TOP = 44
HUD_BOTTOM = 22
CAMERA = Path("/dev/video0")
CAMERA_DESCRIPTOR = ROOT / "demos" / "video-wall" / "camera-wall.json"
DEFAULT_CUDA = "192.168.1.116:9997"
DEFAULT_HIP = "192.168.1.195:9997"


def camera_descriptor(
    out: Path,
    stage_descriptor: Path,
    sink_dir: Path,
    receipt_dir: Path,
    deadline_ms: int,
    *,
    hud: bool = False,
) -> Path:
    value = json.loads(CAMERA_DESCRIPTOR.read_text())
    value["clock"]["deadline_ms"] = deadline_ms
    value["clock"]["fps"] = round(1000 / deadline_ms)
    value["stage"]["descriptor"] = str(stage_descriptor)
    value["placement"] = {"cuda": 1, "hip": 3}
    value["sink"] = {"kind": "frames", "dir": str(sink_dir), "hud": hud}
    value["receipt"] = {"kind": "every-frame", "dir": str(receipt_dir)}
    value.pop("tiles", None)
    path = out / ("camera-wall-hud.json" if hud else "camera-wall-live.json")
    path.write_text(json.dumps(value, indent=2) + "\n")
    return path


def frame_dir(path: Path, count: int) -> list[bytes]:
    return [(path / f"frame_{i:06}.rgb").read_bytes() for i in range(count)]


def compare_dirs(a: Path, b: Path, count: int) -> dict:
    matches = 0
    mismatches = []
    for i in range(count):
        left = (a / f"frame_{i:06}.rgb")
        right = (b / f"frame_{i:06}.rgb")
        if not left.is_file() or not right.is_file():
            mismatches.append({"frame": i, "reason": "missing"})
            continue
        if left.read_bytes() == right.read_bytes():
            matches += 1
        else:
            mismatches.append({"frame": i, "reason": "bytes differ"})
    return {"frames": count, "matches": matches, "mismatches": len(mismatches), "detail": mismatches}


def hud_leg(
    out: Path,
    source_dir: Path,
    reference_dir: Path,
    stage_descriptor: Path,
    cuda: str,
    hip: str,
    token: str,
    width: int,
    height: int,
    deadline_ms: int,
    frames: int,
) -> dict:
    hud_dir = out / "hud"
    hud_receipt = out / "hud-receipt"
    descriptor = vw.describe(
        out,
        source_dir,
        frames,
        width,
        height,
        deadline_ms,
        {"cuda": 1, "hip": 3},
        stage_descriptor,
        hud=True,
        sink_dir=hud_dir,
    )
    _, summary = vw.stream(
        descriptor,
        cuda,
        hip,
        token,
        source_dir,
        hud_dir,
        hud_receipt,
        frames,
    )
    wall_w = width * 2
    wall_h = height * 2
    expected = wall_w * (wall_h + HUD_TOP + HUD_BOTTOM) * 3
    rows = []
    for i in range(frames):
        raw = (hud_dir / f"frame_{i:06}.rgb").read_bytes()
        top = raw[: HUD_TOP * wall_w * 3]
        bottom = raw[(HUD_TOP + wall_h) * wall_w * 3 :]
        game = raw[HUD_TOP * wall_w * 3 : (HUD_TOP + wall_h) * wall_w * 3]
        reference = (reference_dir / f"frame_{i:06}.rgb").read_bytes()
        rows.append(
            {
                "index": i,
                "bytes": len(raw),
                "size_ok": len(raw) == expected,
                "top_drawn": any(px > 20 for px in top),
                "bottom_drawn": any(px > 20 for px in bottom),
                "wall_unchanged": game == reference,
            }
        )
    ok = bool(
        summary.get("frames") == frames
        and all(
            row["size_ok"] and row["top_drawn"] and row["bottom_drawn"] and row["wall_unchanged"]
            for row in rows
        )
    )
    return {"ok": ok, "frames": rows, "dir": str(hud_dir), "receipt": str(hud_receipt / "frames.jsonl")}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cuda", default=DEFAULT_CUDA)
    ap.add_argument("--hip", default=DEFAULT_HIP)
    ap.add_argument("--token", default="test")
    ap.add_argument("--camera", default=str(CAMERA))
    ap.add_argument("--seconds", type=int, default=30)
    ap.add_argument("--frames", type=int, default=None, help="override the measured frame count")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=360)
    ap.add_argument("--deadline-ms", type=int, default=66)
    ap.add_argument("--slo-p99", type=int, default=40)
    ap.add_argument("--hard-max-ms", type=int, default=66)
    ap.add_argument("--hud-frames", type=int, default=3)
    ap.add_argument("--out", default="/tmp/opencode/wall-live-gate")
    ap.add_argument("--no-build", action="store_true")
    args = ap.parse_args()

    camera = Path(args.camera)
    if not camera.exists():
        print(f"live wall gate needs a camera at {camera}; use the clip gate for a synthetic source")
        return 2
    if not os.access(camera, os.R_OK):
        print(f"camera {camera} is not readable by this user")
        return 2
    for addr in (args.cuda, args.hip):
        if not vw.reachable(addr):
            print(f"GPU runner is not reachable at {addr}")
            return 2
    if not args.no_build:
        vw.build()
    if not vw.STREAM.exists() or not vw.JOTNAR.exists() or not vw.LISTING.exists():
        print(f"missing {vw.STREAM}, {vw.JOTNAR}, or {vw.LISTING}; run without --no-build")
        return 2

    frames = args.frames
    if frames is None:
        frames = max(1, args.seconds) * round(1000 / args.deadline_ms)
    if frames < 2:
        print("--seconds/--frames must produce at least 2 measured frames")
        return 2

    out = Path(args.out).absolute()
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    stage_descriptor = vw.emit_stage_descriptor(out, args.width, args.height)

    live_dir = out / "live"
    live_receipt = out / "live-receipt"
    live_source = out / "live-source"
    descriptor = camera_descriptor(
        out, stage_descriptor, live_dir, live_receipt, args.deadline_ms
    )
    live_result = vw.run(
        [
            str(vw.STREAM),
            "--descriptor",
            str(descriptor),
            "--cuda",
            args.cuda,
            "--hip",
            args.hip,
            "--token",
            args.token,
            "--frames",
            str(frames),
            "--warmup-frames",
            "3",
            "--record-source",
            str(live_source),
            "--out",
            str(live_dir),
            "--receipt",
            str(live_receipt),
        ]
    )
    live_summary = json.loads(live_result.stdout)

    # Replay the exact captured source through the same tiled plan on one node.
    ref_dir = out / "reference"
    ref_receipt = out / "reference-receipt"
    ref_descriptor = vw.describe(
        out,
        live_source,
        frames,
        args.width,
        args.height,
        args.deadline_ms,
        {"cuda": 1, "hip": 3},
        stage_descriptor,
        sink_dir=ref_dir,
    )
    _, ref_summary = vw.stream(
        ref_descriptor,
        args.cuda,
        args.hip,
        args.token,
        live_source,
        ref_dir,
        ref_receipt,
        frames,
        all_cuda=True,
    )
    exactness = compare_dirs(live_dir, ref_dir, frames)

    hud = None
    if args.hud_frames > 0:
        hud = hud_leg(
            out,
            live_source,
            ref_dir,
            stage_descriptor,
            args.cuda,
            args.hip,
            args.token,
            args.width,
            args.height,
            args.deadline_ms,
            args.hud_frames,
        )

    # Failover over the captured source: HIP is a closed port.
    fail_dir = out / "failover"
    fail_receipt = out / "failover-receipt"
    _, fail_summary = vw.stream(
        ref_descriptor,
        args.cuda,
        "127.0.0.1:1",
        args.token,
        live_source,
        fail_dir,
        fail_receipt,
        2,
        reference=ref_dir,
    )
    fail_lines = [
        json.loads(line)
        for line in (fail_receipt / "frames.jsonl").read_text().splitlines()
        if line.strip()
    ]
    fail_exact = fail_summary.get("exactness") or {}
    failover_ok = bool(
        fail_summary.get("frames") == 2
        and fail_exact.get("matches") == 2
        and fail_exact.get("mismatches") == 0
        and fail_summary.get("failovers", 0) >= 6
        and all(len(line.get("tiles") or []) == 4 for line in fail_lines)
        and all(
            sum(1 for tile in (line.get("tiles") or []) if tile.get("failover_from") == "hip") >= 3
            for line in fail_lines
        )
    )

    receipt_lines = [
        json.loads(line)
        for line in (live_receipt / "frames.jsonl").read_text().splitlines()
        if line.strip()
    ]
    latency = live_summary.get("latency_ms", {})
    p99 = latency.get("p99", 0)
    max_ms = latency.get("max", 0)
    over = latency.get("over_budget", 0)
    tile_counts = {len(line.get("tiles") or []) for line in receipt_lines}
    targets = {
        tile.get("target")
        for line in receipt_lines
        for tile in (line.get("tiles") or [])
    }
    job_ids_ok = all(
        tile.get("job_id")
        for line in receipt_lines
        for tile in (line.get("tiles") or [])
    )
    source_kind = (live_summary.get("source") or {}).get("kind")
    live_frames_ok = len(receipt_lines) == frames
    slo_ok = p99 <= args.slo_p99 and max_ms <= args.hard_max_ms and over == 0
    exact_ok = exactness["matches"] == frames and exactness["mismatches"] == 0
    hud_ok = True if hud is None else bool(hud.get("ok"))
    ok = bool(
        source_kind == "camera"
        and live_frames_ok
        and exact_ok
        and slo_ok
        and tile_counts == {4}
        and targets == {"cuda", "hip"}
        and job_ids_ok
        and hud_ok
        and failover_ok
        and ref_summary.get("frames") == frames
    )

    summary = {
        "schema": "jotnar.stream.wall_live_gate/1",
        "ok": ok,
        "camera": str(camera),
        "cuda": args.cuda,
        "hip": args.hip,
        "slo": {
            "p99_ms": args.slo_p99,
            "max_ms": args.hard_max_ms,
            "clock_budget_ms": args.deadline_ms,
            "fps": round(1000 / args.deadline_ms),
            "warmup_frames": 3,
            "note": "warm-worker SLO; the first frame after a cold worker start is not measured",
        },
        "geometry": {
            "source": [args.width, args.height],
            "wall": [args.width * 2, args.height * 2],
            "tiles": {"rows": 2, "cols": 2, "halo": 1},
            "placement": {"cuda": 1, "hip": 3},
        },
        "live": {
            "frames": live_summary.get("frames"),
            "source": live_summary.get("source"),
            "latency_ms": latency,
            "first_measured_ms": (receipt_lines[0].get("work_ms") if receipt_lines else None),
            "tile_counts": sorted(tile_counts),
            "targets": sorted(targets),
            "job_ids": job_ids_ok,
            "placement": live_summary.get("placement"),
            "failovers": live_summary.get("failovers", 0),
            "recoveries": live_summary.get("recoveries", 0),
            "descriptor_sha256": live_summary.get("descriptor_sha256"),
            "stage_descriptor": live_summary.get("stage_descriptor"),
        },
        "reference": {
            "frames": ref_summary.get("frames"),
            "latency_ms": ref_summary.get("latency_ms"),
            "note": "captured source replayed on one CUDA node",
        },
        "exactness": exactness,
        "hud": hud,
        "failover": {
            "ok": failover_ok,
            "frames": fail_summary.get("frames"),
            "failovers": fail_summary.get("failovers"),
            "exactness": fail_exact,
            "latency_ms": fail_summary.get("latency_ms"),
        },
        "checks": {
            "camera_source": source_kind == "camera",
            "frames": live_frames_ok,
            "exactness_on_captured_source": exact_ok,
            "slo_p99": p99 <= args.slo_p99,
            "hard_max": max_ms <= args.hard_max_ms,
            "over_budget_zero": over == 0,
            "four_tiles": tile_counts == {4},
            "both_targets": targets == {"cuda", "hip"},
            "job_ids": job_ids_ok,
            "hud": hud_ok,
            "failover": failover_ok,
        },
        "proves": [
            f"the live camera produced {frames} measured wall frames, all four tiles on 1 CUDA + 3 HIP",
            "every live wall frame is byte-identical when the exact captured source is replayed on one CUDA node",
            f"the measured p99 is at or below the {args.slo_p99} ms SLO with zero frames over the {args.deadline_ms} ms clock",
            "the headless HUD draws its bands and leaves the wall region byte-identical",
            "with the HIP endpoint dead, all HIP tiles fail over to CUDA and the frames stay exact",
        ],
        "does_not_prove": [
            "cold-worker first-frame latency: three warm-up frames are excluded",
            "a second concurrent stream or kernel-level speedup",
            "long-run camera continuity beyond the measured window",
            "TLS or caller identity (the token is trusted-LAN only)",
        ],
        "evidence": {
            "live_dir": str(live_dir),
            "live_receipt": str(live_receipt / "frames.jsonl"),
            "live_source": str(live_source),
            "reference_dir": str(ref_dir),
            "hud_dir": str(out / "hud") if hud else None,
            "failover_dir": str(fail_dir),
            "summary": str(out / "wall-live-gate.json"),
        },
    }
    (out / "wall-live-gate.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
