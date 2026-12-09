#!/usr/bin/env python3
"""Autonomous map driver: run the gated frame battery on a model and write ATLAS_<model>.md.

Deterministic and self-driving (no LLM in the loop). It sequences the same gated tools
the MCP exposes: atlas -> (deep) negation site sweep, two-site composition, pre-registered
politeness certification. Thresholds/held-out/null are fixed in the scripts.

    ~/jotnar-venv/bin/python llm/mcp/run_map.py --model qwen25-1.5b-instruct
    ~/jotnar-venv/bin/python llm/mcp/run_map.py --model Qwen/Qwen2.5-7B-Instruct --no-deep
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import frame_core as fc  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--no-deep", action="store_true", help="atlas only (skip negation/register deep dive)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.out:
        fc.OUT = Path(a.out)
    r = fc.report(a.model, deep=not a.no_deep)
    if not r.get("ok"):
        print("FAILED:", r)
        return 1
    print(r["markdown"])
    print("\nwrote", r["markdown_path"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
