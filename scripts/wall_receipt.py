#!/usr/bin/env python3
"""Print a compact Jotnar Wall receipt.

Accepts either a wall-gate summary (`jotnar.stream.wall_gate/1`) or the
`summary.json` written by `jotnar-stream`. It reads only recorded fields; it
does not plan, re-measure, or reinterpret the run.

    python3 scripts/wall_receipt.py --summary /tmp/opencode/wall-gate/wall-gate.json
    python3 scripts/wall_receipt.py --summary /tmp/opencode/wall-live-receipt/summary.json
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path


def load_summary(path: Path) -> dict:
    return json.loads(path.read_text())


def unwrap(value: dict) -> tuple[dict, str]:
    """Return (view, kind) for a gate summary or a stream summary."""
    if "distributed" in value:
        view = dict(value)
        distributed = value.get("distributed") or {}
        inner = distributed.get("summary") or {}
        view["latency_ms"] = distributed.get("latency_ms") or {}
        view["exactness"] = distributed.get("exactness")
        view["frames"] = distributed.get("frames")
        view["placement"] = (value.get("geometry") or {}).get("placement")
        view["tiles"] = (value.get("geometry") or {}).get("tiles")
        view["failovers"] = inner.get("failovers", 0)
        view["recoveries"] = inner.get("recoveries", 0)
        view["slo"] = value.get("slo") or {}
        return view, "wall-gate"
    if "live" in value and "exactness" in value:
        view = dict(value)
        live = value.get("live") or {}
        view["latency_ms"] = live.get("latency_ms") or {}
        view["exactness"] = value.get("exactness")
        view["frames"] = live.get("frames")
        view["placement"] = live.get("placement") or (value.get("geometry") or {}).get("placement")
        view["tiles"] = (value.get("geometry") or {}).get("tiles")
        view["failovers"] = live.get("failovers", 0)
        view["recoveries"] = live.get("recoveries", 0)
        view["slo"] = value.get("slo") or {}
        return view, "wall-live-gate"
    return value, "stream"


def receipt_lines(path: Path | None) -> list[dict]:
    if path is None:
        return []
    if path.is_dir():
        path = path / "frames.jsonl"
    if not path.is_file():
        return []
    return [
        json.loads(line)
        for line in path.read_text().splitlines()
        if line.strip()
    ]


def tile_table(lines: list[dict]) -> tuple[list[dict], dict[tuple[int, int, str], list[int]]]:
    rows = []
    per_key: dict[tuple[int, int, str], list[int]] = {}
    for line in lines:
        for tile in line.get("tiles") or []:
            key = (int(tile.get("row", 0)), int(tile.get("col", 0)), str(tile.get("target")))
            latency = tile.get("latency_ms")
            if latency is None:
                done = tile.get("done_ms")
                submit = tile.get("submit_ms")
                if isinstance(done, int) and isinstance(submit, int) and done >= submit:
                    latency = done - submit
                else:
                    latency = tile.get("worker_ms") or 0
            per_key.setdefault(key, []).append(int(latency))
            rows.append(tile)
    table = [
        {
            "row": row,
            "col": col,
            "target": target,
            "n": len(values),
            "p50": statistics.median(values),
            "max": max(values),
        }
        for (row, col, target), values in sorted(per_key.items())
    ]
    return table, per_key


def receipt_path(view: dict, kind: str, explicit: Path | None) -> Path | None:
    if explicit is not None:
        return explicit
    evidence = view.get("evidence") or {}
    if kind == "wall-gate" and evidence.get("distributed_receipt"):
        return Path(evidence["distributed_receipt"])
    if kind == "wall-live-gate" and evidence.get("live_receipt"):
        return Path(evidence["live_receipt"])
    if view.get("receipt"):
        return Path(view["receipt"])
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--summary", required=True, help="gate summary or stream summary.json")
    ap.add_argument("--receipt", default=None, help="frames dir or frames.jsonl (optional)")
    ap.add_argument("--slo-p99", type=int, default=40)
    ap.add_argument("--hard-max-ms", type=int, default=66)
    args = ap.parse_args()

    raw = load_summary(Path(args.summary))
    view, kind = unwrap(raw)
    latency = view.get("latency_ms") or {}
    exact = view.get("exactness") or {}
    placement = view.get("placement") or {}
    frames = view.get("frames")
    p99 = latency.get("p99", 0)
    max_ms = latency.get("max", 0)
    over = latency.get("over_budget", 0)
    slo_ok = bool(
        p99 <= args.slo_p99
        and max_ms <= args.hard_max_ms
        and over == 0
    )

    print(f"schema      {raw.get('schema')} ({kind})")
    print(f"ok          {raw.get('ok')}")
    print(f"frames      {frames}")
    if placement:
        print("placement   " + ", ".join(f"{k}={v}" for k, v in sorted(placement.items())))
    grid = view.get("grid") or {}
    tiles = view.get("tiles") or {}
    if grid.get("derived") is not None or tiles:
        print(
            "grid        "
            + f"derived={grid.get('derived')} slots={grid.get('slots')} "
            + f"tiles={tiles}"
        )
    print(
        "latency     "
        + f"p50 {latency.get('p50')}  p95 {latency.get('p95')}  "
        + f"p99 {p99}  max {max_ms}  over {over}"
    )
    if exact:
        print(f"exactness   {exact.get('matches')}/{frames} matched, {exact.get('mismatches')} mismatched")
    print(f"failover    {view.get('failovers', 0)} failovers, {view.get('recoveries', 0)} recoveries")
    if raw.get("failover") and kind != "stream":
        leg = raw["failover"]
        leg_exact = leg.get("exactness") or {}
        print(
            "failover-leg "
            + f"{leg.get('failovers', 0)} failovers, "
            + f"{leg_exact.get('matches')}/{leg.get('frames')} exact"
        )
    stage = view.get("stage_descriptor") or {}
    if stage.get("sha256"):
        print(f"stage       {stage['sha256']}")
    if view.get("descriptor_sha256"):
        print(f"descriptor  {view['descriptor_sha256']}")
    hud = raw.get("hud")
    if hud is not None:
        print(f"hud         ok={hud.get('ok')} frames={len(hud.get('frames') or [])}")

    print(
        f"SLO         p99 <= {args.slo_p99}, max <= {args.hard_max_ms}, "
        f"0 over  -> {'PASS' if slo_ok else 'FAIL'}"
    )

    path = receipt_path(view, kind, Path(args.receipt) if args.receipt else None)
    lines = receipt_lines(path)
    if lines:
        table, _ = tile_table(lines)
        print("per-tile    row col target  n   p50 ms  max ms")
        for item in table:
            print(
                f"            {item['row']:>3} {item['col']:>3} {item['target']:<6} "
                f"{item['n']:>3}  {item['p50']:>6.1f}  {item['max']:>6.0f}"
            )
    elif path is not None:
        print(f"per-tile    (no frames at {path})")

    for key in ("proves", "does_not_prove"):
        items = raw.get(key)
        if items:
            print(f"\n{key}:")
            for item in items:
                print(f"  - {item}")

    return 0 if slo_ok and raw.get("ok") is not False else 1


if __name__ == "__main__":
    raise SystemExit(main())
