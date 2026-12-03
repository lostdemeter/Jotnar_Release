#!/usr/bin/env python3
"""Generate the one-layer KV decode listing (T=4 cache, one new position)."""
import sys
from pathlib import Path

S_IN, T_CACHE = 1, (int(sys.argv[1]) if len(sys.argv)>1 else 4)
H, NH, NKV, DH, INTER, KVD = 3584, 28, 4, 128, 18944, 512
OUT = Path(f"/home/balrog/Documents/OpenCode/jotnar_staging/demos/qwen2-7b/kv-decode-t{T_CACHE}.asm")

lines = ["CONFIG t2 30", "CONFIG bridge_f 30", "CONFIG threads 32", "CONFIG plane_e 16",
         "CONFIG eps_ln 1e-6", "CONFIG rope_base 1000000"]
base_in = [("X", [S_IN, H]), ("WQ", [H, H]), ("BQ", [S_IN, H]),
           ("WK", [H, KVD]), ("BK", [S_IN, KVD]), ("WV", [H, KVD]), ("BV", [S_IN, KVD]),
           ("WO", [H, H]), ("WGATE", [H, INTER]), ("WUP", [H, INTER]), ("WDOWN", [INTER, H]),
           ("LN1", [H]), ("LN2", [H])]
for n, sh in base_in:
    lines.append(f"IN {n} AS T2:[{','.join(map(str, sh))}]")
for g in range(NKV):
    lines.append(f"IN KC{g} AS T2:[{DH},{T_CACHE}]")
for g in range(NKV):
    lines.append(f"IN VC{g} AS T2:[{DH},{T_CACHE}]")
lines.append("IN POS AS I:[1]")

lines.append("N1 = RMSNORM(X, LN1)")
lines.append("Q = ADD(MATMUL(N1, WQ), BQ)")
lines.append("KN = ADD(MATMUL(N1, WK), BK)")
lines.append("VN = ADD(MATMUL(N1, WV), BV)")
for g in range(NKV):
    a, b = g * DH, (g + 1) * DH
    lines.append(f"KN{g} = ROTARY(SLICE(KN, 1, {a}, {b}), POS)")
    lines.append(f"KN{g}T = TRANSPOSE(KN{g})")
    lines.append(f"KC{g}N = CONCAT(KC{g}, KN{g}T, 1)")
    lines.append(f"VN{g} = SLICE(VN, 1, {a}, {b})")
    lines.append(f"VN{g}T = TRANSPOSE(VN{g})")
    lines.append(f"VC{g}N = CONCAT(VC{g}, VN{g}T, 1)")
for h in range(NH):
    g = h // (NH // NKV); a, b = h * DH, (h + 1) * DH
    lines.append(f"Q{h} = ROTARY(SLICE(Q, 1, {a}, {b}), POS)")
    lines.append(f"SC{h} = MATMUL(Q{h}, KC{g}N)")
    lines.append(f"P{h} = SOFTMAX(SC{h})")
    lines.append(f"VT{h} = TRANSPOSE(VC{g}N)")
    lines.append(f"CTX{h} = MATMUL(P{h}, VT{h})")
prev = "CTX0"
for h in range(1, NH):
    lines.append(f"CC{h} = CONCAT({prev}, CTX{h}, 1)")
    prev = f"CC{h}"
lines += [f"O = MATMUL({prev}, WO)", "RES = ADD(X, O)", "N2 = RMSNORM(RES, LN2)",
          "G = MATMUL(N2, WGATE)", "U = MATMUL(N2, WUP)", "SIL = SILU(G)",
          "M = MUL(SIL, U)", "D = MATMUL(M, WDOWN)", "OUT = ADD(RES, D)"]
OUT.write_text("\n".join(lines) + "\n")
import json
streams = {n: {"kind": "T", "shape": sh} for n, sh in base_in}
for g in range(NKV):
    streams[f"KC{g}"] = {"kind": "T", "shape": [DH, T_CACHE]}
    streams[f"VC{g}"] = {"kind": "T", "shape": [DH, T_CACHE]}
streams["POS"] = {"kind": "I", "shape": [1], "data": [T_CACHE]}
Path(f"/tmp/opencode/qwen_layer0/kv_shapes{T_CACHE}.json").write_text(json.dumps({"streams": streams}))
print(f"wrote {OUT} ({len(lines)} lines) + shapes")
