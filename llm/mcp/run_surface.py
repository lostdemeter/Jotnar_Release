#!/usr/bin/env python3
"""Build a control surface for a model: axes x effect x coupling, plus certified
realizations. Writes SURFACE_<model>.md and surface_<model>.json.

    ~/jotnar-venv/bin/python llm/mcp/run_surface.py --model qwen25-1.5b-instruct
    ~/jotnar-venv/bin/python llm/mcp/run_surface.py --model Qwen/Qwen2.5-7B-Instruct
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
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.out:
        fc.OUT = Path(a.out)
    r = fc.surface(a.model)
    if not r.get("ok"):
        print("FAILED:", r)
        return 1
    print(r["markdown"])
    print("\nwrote", r["markdown_path"], "and", r["surface_json"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
