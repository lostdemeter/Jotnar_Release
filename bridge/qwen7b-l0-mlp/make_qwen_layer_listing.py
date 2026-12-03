#!/usr/bin/env python3
"""Generate the Qwen2-7B layer-0 T2 listing (GQA, RoPE, causal, MLP) and shapes."""
import json
from pathlib import Path

S, H, NH, NKV, DH, INTER = 5, 3584, 28, 4, 128, 18944
OUT = Path("/home/balrog/Documents/OpenCode/jotnar_staging/demos/qwen2-7b/layer0-t2.asm")
SH = Path("/tmp/opencode/qwen_layer0/shapes.json")
OUT.parent.mkdir(parents=True, exist_ok=True)

inputs = [
    ("X", [S, H]), ("LN1", [H]), ("LN2", [H]),
    ("WQ", [H, H]), ("BQ", [S, H]),
    ("WK", [H, NKV * DH]), ("BK", [S, NKV * DH]),
    ("WV", [H, NKV * DH]), ("BV", [S, NKV * DH]),
    ("WO", [H, H]),
    ("WGATE", [H, INTER]), ("WUP", [H, INTER]), ("WDOWN", [INTER, H]),
    ("MASK", [S, S]),
]
lines = ["CONFIG t2 30", "CONFIG bridge_f 30", "CONFIG eps_ln 1e-6", "CONFIG rope_base 1000000"]
streams = {}
for n, sh in inputs:
    lines.append(f"IN {n} AS T2:[{','.join(map(str, sh))}]")
    streams[n] = {"kind": "T", "shape": sh}
lines.append(f"IN POS AS I:[{S}]")
streams["POS"] = {"kind": "I", "shape": [S], "data": list(range(S))}

lines.append("N1 = RMSNORM(X, LN1)")
lines.append("Q = ADD(MATMUL(N1, WQ), BQ)")
lines.append("K = ADD(MATMUL(N1, WK), BK)")
lines.append("V = ADD(MATMUL(N1, WV), BV)")
for h in range(NH):
    g = h // (NH // NKV)
    a, b = h * DH, (h + 1) * DH
    ga, gb = g * DH, (g + 1) * DH
    lines.append(f"Q{h} = ROTARY(SLICE(Q, 1, {a}, {b}), POS)")
    lines.append(f"K{h} = ROTARY(SLICE(K, 1, {ga}, {gb}), POS)")
    lines.append(f"V{h} = SLICE(V, 1, {ga}, {gb})")
    lines.append(f"KT{h} = TRANSPOSE(K{h})")
    lines.append(f"SC{h} = ADD(MATMUL(Q{h}, KT{h}), MASK)")
    lines.append(f"P{h} = SOFTMAX(SC{h})")
    lines.append(f"A{h} = MATMUL(P{h}, V{h})")
prev = "A0"
for h in range(1, NH):
    lines.append(f"CC{h} = CONCAT({prev}, A{h}, 1)")
    prev = f"CC{h}"
lines.append(f"O = MATMUL({prev}, WO)")
lines.append("RES = ADD(X, O)")
lines.append("N2 = RMSNORM(RES, LN2)")
lines.append("G = MATMUL(N2, WGATE)")
lines.append("U = MATMUL(N2, WUP)")
lines.append("SIL = SILU(G)")
lines.append("M = MUL(SIL, U)")
lines.append("D = MATMUL(M, WDOWN)")
lines.append("OUT = ADD(RES, D)")
OUT.write_text("\n".join(lines) + "\n")
SH.write_text(json.dumps({"streams": streams}))
print(f"wrote {OUT} ({len(lines)} lines), shapes {SH}")
