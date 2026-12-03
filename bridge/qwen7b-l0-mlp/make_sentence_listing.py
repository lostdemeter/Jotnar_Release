#!/usr/bin/env python3
"""Generate the full 2-block T2 sentence listing (non-causal) and shape payload."""
import json
from pathlib import Path

OUT = Path("/home/balrog/Documents/OpenCode/jotnar_staging/demos/model-block/sentence-t2.asm")
SH = Path("/tmp/opencode/sentence-shapes.json")
D, N, H, DH, INTER, V = 64, 16, 4, 16, 128, 256

lines = [
    "CONFIG t2 24", "CONFIG bridge_f 24", "CONFIG eps_ln 1e-5",
    f"IN X AS T2:[{N},{D}]",
]
streams = {"X": ("T", [N, D])}
for b in range(2):
    for w, sh in (("WQ", (D, D)), ("WK", (D, D)), ("WV", (D, D)), ("WO", (D, D)),
                  ("W1", (D, INTER)), ("WUP", (D, INTER)), ("W2", (INTER, D)),
                  ("R1", (D,)), ("R2", (D,))):
        n = f"B{b}{w}"
        lines.append(f"IN {n} AS T2:[{','.join(map(str, sh))}]")
        streams[n] = ("T", list(sh))
lines.append(f"IN FN AS T2:[{D}]"); streams["FN"] = ("T", [D])
lines.append(f"IN HEAD AS T2:[{D},{V}]"); streams["HEAD"] = ("T", [D, V])

def attn(b, xin):
    p = f"B{b}"
    o = []
    o.append(f"{p}N1 = RMSNORM({xin}, {p}R1)")
    o.append(f"{p}Q = MATMUL({p}N1, {p}WQ)")
    o.append(f"{p}K = MATMUL({p}N1, {p}WK)")
    o.append(f"{p}V = MATMUL({p}N1, {p}WV)")
    for h in range(H):
        a, bb = h * DH, (h + 1) * DH
        o.append(f"{p}Q{h} = SLICE({p}Q, 1, {a}, {bb})")
        o.append(f"{p}K{h} = SLICE({p}K, 1, {a}, {bb})")
        o.append(f"{p}V{h} = SLICE({p}V, 1, {a}, {bb})")
        o.append(f"{p}KT{h} = TRANSPOSE({p}K{h})")
        o.append(f"{p}S{h} = MATMUL({p}Q{h}, {p}KT{h})")
        o.append(f"{p}P{h} = SOFTMAX({p}S{h})")
        o.append(f"{p}A{h} = MATMUL({p}P{h}, {p}V{h})")
    o.append(f"{p}C0 = CONCAT({p}A0, {p}A1, 1)")
    o.append(f"{p}C1 = CONCAT({p}C0, {p}A2, 1)")
    o.append(f"{p}C = CONCAT({p}C1, {p}A3, 1)")
    o.append(f"{p}O = MATMUL({p}C, {p}WO)")
    o.append(f"{p}RES = ADD({xin}, {p}O)")
    o.append(f"{p}N2 = RMSNORM({p}RES, {p}R2)")
    return o

def mlp(b):
    p = f"B{b}"
    return [
        f"{p}G = MATMUL({p}N2, {p}W1)",
        f"{p}U = MATMUL({p}N2, {p}WUP)",
        f"{p}SIL = SILU({p}G)",
        f"{p}M = MUL({p}SIL, {p}U)",
        f"{p}D = MATMUL({p}M, {p}W2)",
        f"{p}OUT = ADD({p}RES, {p}D)",
    ]

lines += attn(0, "X") + mlp(0) + attn(1, "B0OUT") + mlp(1)
lines += [f"HN = RMSNORM(B1OUT, FN)", f"LOGITS = MATMUL(HN, HEAD)"]
OUT.write_text("\n".join(lines) + "\n")
SH.write_text(json.dumps({"streams": {k: {"kind": "T", "shape": v[1]} for k, v in streams.items()}}))
print(f"wrote {OUT} ({len(lines)} lines) and {SH} ({len(streams)} inputs)")
