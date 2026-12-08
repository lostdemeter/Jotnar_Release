#!/usr/bin/env python3
"""Write the C artifact's argv inputs as little-endian f64, run it, and compare.

    check_artifact.py MANIFEST PAYLOAD WORK REFERENCE_JSON

The manifest lists the reduced inputs in argv order; the sidecar payload holds
their values. F streams are raw f64 in the emitted C.
"""
import json
import struct
import subprocess
import sys
from pathlib import Path

manifest = json.loads(Path(sys.argv[1]).read_text())
payload = json.loads(Path(sys.argv[2]).read_text())["streams"]
work = Path(sys.argv[3])
reference = json.loads(Path(sys.argv[4]).read_text())["streams"]["Y"]["data"]
exe = work / manifest["executable"]

paths = []
for name in manifest["inputs"]:
    data = payload[name]["data"]
    p = work / f"{name}.bin"
    p.write_bytes(struct.pack(f"<{len(data)}d", *data))
    paths.append(str(p))
out = work / "out.bin"
subprocess.run([str(exe), *paths, str(out)], check=True)

raw = out.read_bytes()
vals = list(struct.unpack(f"<{len(raw) // 8}d", raw))
worst = max(abs(a - b) for a, b in zip(vals, reference))
print(f"artifact Y[0:4] = {vals[:4]}")
print(f"interp   Y[0:4] = {reference[:4]}")
print(f"artifact vs interpreter max|d| = {worst:.3e}")
raise SystemExit(0 if worst <= 1e-9 else 1)
