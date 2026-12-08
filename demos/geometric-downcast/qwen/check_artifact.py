#!/usr/bin/env python3
"""Write the C artifact's argv inputs, run it, and compare with the interpreter.

    check_artifact.py MANIFEST PAYLOAD WORK REFERENCE_JSON

The manifest lists the reduced inputs in argv order and records the dtype; the
sidecar payload holds their values.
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

fmt, size = {"f32": ("f", 4), "f64": ("d", 8)}.get(manifest.get("dtype", "f64"), ("d", 8))

paths = []
for name in manifest["inputs"]:
    data = payload[name]["data"]
    p = work / f"{name}.bin"
    p.write_bytes(struct.pack(f"<{len(data)}{fmt}", *data))
    paths.append(str(p))
out = work / "out.bin"
subprocess.run([str(exe), *paths, str(out)], check=True)

raw = out.read_bytes()
if len(raw) % size:
    raise SystemExit(f"output size {len(raw)} is not a multiple of {size}")
vals = list(struct.unpack(f"<{len(raw) // size}{fmt}", raw))
if len(vals) != len(reference):
    raise SystemExit(
        f"artifact produced {len(vals)} values, reference has {len(reference)}"
    )
worst = max((abs(a - b) for a, b in zip(vals, reference)), default=0.0)
print(f"artifact Y[0:4] = {vals[:4]}")
print(f"interp   Y[0:4] = {reference[:4]}")
print(f"artifact vs interpreter max|d| = {worst:.3e} (dtype {manifest.get('dtype')})")
raise SystemExit(0 if worst <= 1e-9 else 1)
