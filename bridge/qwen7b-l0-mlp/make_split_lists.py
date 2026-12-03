#!/usr/bin/env python3
"""Generate the attention-only and batched-MLP listings for the exact KV path.

The split lets the MLP (87.4% of layer weights) be loaded/unpacked once for a
batch of B sequences, while attention (12.6%) runs per sequence. Both listings
use the same T2 ops as the current one-layer listing; the MLP batch is a plain
2-D matmul with B rows.

  attn-layer-t{T}.asm      inputs X + attention weights + KV cache + POS
                           outputs RES, N2, KC*N, VC*N
  mlp-batch-b{B}.asm       inputs N2[B,H], RES[B,H], MLP weights
                           output OUT[B,H]
"""
import argparse
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DEMOS = REPO / "demos/qwen2-7b"
H, NH, NKV, DH, INTER, KVD = 3584, 28, 4, 128, 18944, 512


def write_attn(t, threads=32, suffix=""):
    lines = ["CONFIG t2 30", "CONFIG bridge_f 30", f"CONFIG threads {threads}",
             "CONFIG plane_e 16", "CONFIG eps_ln 1e-6", "CONFIG rope_base 1000000"]
    base_in = [("X", [1, H]), ("WQ", [H, H]), ("BQ", [1, H]),
               ("WK", [H, KVD]), ("BK", [1, KVD]), ("WV", [H, KVD]), ("BV", [1, KVD]),
               ("WO", [H, H]), ("LN1", [H]), ("LN2", [H])]
    streams = {}
    for n, sh in base_in:
        lines.append(f"IN {n} AS T2:[{','.join(map(str, sh))}]")
        streams[n] = {"kind": "T", "shape": sh}
    for g in range(NKV):
        for p in ("KC", "VC"):
            n = f"{p}{g}"
            sh = [DH, t]
            lines.append(f"IN {n} AS T2:[{DH},{t}]")
            streams[n] = {"kind": "T", "shape": sh}
    lines.append("IN POS AS I:[1]")
    streams["POS"] = {"kind": "I", "shape": [1], "data": [t]}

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
        g = h // (NH // NKV)
        a, b = h * DH, (h + 1) * DH
        lines.append(f"Q{h} = ROTARY(SLICE(Q, 1, {a}, {b}), POS)")
        lines.append(f"SC{h} = MATMUL(Q{h}, KC{g}N)")
        lines.append(f"P{h} = SOFTMAX(SC{h})")
        lines.append(f"VT{h} = TRANSPOSE(VC{g}N)")
        lines.append(f"CTX{h} = MATMUL(P{h}, VT{h})")
    prev = "CTX0"
    for h in range(1, NH):
        lines.append(f"CC{h} = CONCAT({prev}, CTX{h}, 1)")
        prev = f"CC{h}"
    lines += [f"O = MATMUL({prev}, WO)", "RES = ADD(X, O)", "N2 = RMSNORM(RES, LN2)"]
    out = DEMOS / f"attn-layer-t{t}{suffix}.asm"
    out.write_text("\n".join(lines) + "\n")
    shp = Path(f"/tmp/opencode/qwen_layer0/attn_shapes_t{t}{suffix}.json")
    shp.parent.mkdir(parents=True, exist_ok=True)
    shp.write_text(json.dumps({"streams": streams}, indent=1))
    print(f"wrote {out} + {shp} ({len(lines)} lines)")


def write_attn_bmm(t, b):
    """Batched attention via BATCH_MATMUL; PV is V[B,DH,T] x P^T[B,T,1]."""
    lines = ["CONFIG t2 30", "CONFIG bridge_f 30", "CONFIG threads 32",
             "CONFIG plane_e 16", "CONFIG eps_ln 1e-6", "CONFIG rope_base 1000000"]
    base_in = [("X", [b, H]), ("WQ", [H, H]), ("BQ", [b, H]),
               ("WK", [H, KVD]), ("BK", [b, KVD]), ("WV", [H, KVD]), ("BV", [b, KVD]),
               ("WO", [H, H]), ("LN1", [H]), ("LN2", [H])]
    streams = {}
    for n, sh in base_in:
        lines.append(f"IN {n} AS T2:[{','.join(map(str, sh))}]")
        streams[n] = {"kind": "T", "shape": sh}
    for g in range(NKV):
        for p in ("KC", "VC"):
            n = f"{p}{g}"; sh = [b * DH, t]
            lines.append(f"IN {n} AS T2:[{b*DH},{t}]")
            streams[n] = {"kind": "T", "shape": sh}
    lines.append(f"IN POS AS I:[{b}]")
    streams["POS"] = {"kind": "I", "shape": [b], "data": [t] * b}

    lines.append("N1 = RMSNORM(X, LN1)")
    lines.append("Q = ADD(MATMUL(N1, WQ), BQ)")
    lines.append("KN = ADD(MATMUL(N1, WK), BK)")
    lines.append("VN = ADD(MATMUL(N1, WV), BV)")
    for g in range(NKV):
        a, c = g * DH, (g + 1) * DH
        lines.append(f"KN{g} = ROTARY(SLICE(KN, 1, {a}, {c}), POS)")
        lines.append(f"KN{g}C = RESHAPE2(KN{g}, {b*DH}, 1)")
        lines.append(f"KC{g}N = CONCAT(KC{g}, KN{g}C, 1)")
        lines.append(f"VN{g} = SLICE(VN, 1, {a}, {c})")
        lines.append(f"VN{g}C = RESHAPE2(VN{g}, {b*DH}, 1)")
        lines.append(f"VC{g}N = CONCAT(VC{g}, VN{g}C, 1)")
    for h in range(NH):
        g = h // (NH // NKV)
        a, c = h * DH, (h + 1) * DH
        lines.append(f"Q{h} = ROTARY(SLICE(Q, 1, {a}, {c}), POS)")
        lines.append(f"Q{h}_3 = RESHAPE3(Q{h}, {b}, 1, {DH})")
        lines.append(f"KC{h}_3 = RESHAPE3(KC{g}N, {b}, {DH}, {t+1})")
        lines.append(f"SC{h}_3 = BATCH_MATMUL(Q{h}_3, KC{h}_3)")
        lines.append(f"SC{h} = RESHAPE2(SC{h}_3, {b}, {t+1})")
        lines.append(f"P{h} = SOFTMAX(SC{h})")
        lines.append(f"P{h}_3 = RESHAPE3(P{h}, {b}, {t+1}, 1)")
        lines.append(f"VC{h}_3 = RESHAPE3(VC{g}N, {b}, {DH}, {t+1})")
        lines.append(f"CT{h}_3 = BATCH_MATMUL(VC{h}_3, P{h}_3)")
        lines.append(f"CT{h} = RESHAPE2(CT{h}_3, {b}, {DH})")
    prev = "CT0"
    for h in range(1, NH):
        lines.append(f"CC{h} = CONCAT({prev}, CT{h}, 1)")
        prev = f"CC{h}"
    lines += [f"O = MATMUL({prev}, WO)", "RES = ADD(X, O)",
              "N2 = RMSNORM(RES, LN2)"]
    out = DEMOS / f"attn-bmm-t{t}-b{b}.asm"
    out.write_text("\n".join(lines) + "\n")
    shp = Path(f"/tmp/opencode/qwen_layer0/attn_bmm_shapes_t{t}_b{b}.json")
    shp.write_text(json.dumps({"streams": streams}, indent=1))
    print(f"wrote {out} + {shp} ({len(lines)} lines)")


def write_prefill_attn(s=5):
    """Prefill attention-only listing (S tokens, per sequence)."""
    lines = ["CONFIG t2 30", "CONFIG bridge_f 30", "CONFIG threads 32",
             "CONFIG plane_e 16", "CONFIG eps_ln 1e-6", "CONFIG rope_base 1000000"]
    base_in = [("X", [s, H]), ("WQ", [H, H]), ("BQ", [s, H]),
               ("WK", [H, KVD]), ("BK", [s, KVD]), ("WV", [H, KVD]), ("BV", [s, KVD]),
               ("WO", [H, H]), ("LN1", [H]), ("LN2", [H]), ("MASK", [s, s])]
    streams = {}
    for n, sh in base_in:
        lines.append(f"IN {n} AS T2:[{','.join(map(str, sh))}]")
        streams[n] = {"kind": "T", "shape": sh}
    lines.append(f"IN POS AS I:[{s}]")
    streams["POS"] = {"kind": "I", "shape": [s], "data": list(range(s))}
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
    lines += [f"O = MATMUL({prev}, WO)", "RES = ADD(X, O)",
              "N2 = RMSNORM(RES, LN2)"]
    out = DEMOS / f"prefill-attn-t{s}.asm"
    out.write_text("\n".join(lines) + "\n")
    shp = Path(f"/tmp/opencode/qwen_layer0/prefill_attn_shapes_t{s}.json")
    shp.parent.mkdir(parents=True, exist_ok=True)
    shp.write_text(json.dumps({"streams": streams}, indent=1))
    print(f"wrote {out} + {shp} ({len(lines)} lines)")


def write_mlp(b):
    lines = ["CONFIG t2 30", "CONFIG bridge_f 30", "CONFIG threads 32",
             "CONFIG plane_e 16", "CONFIG eps_ln 1e-6"]
    base_in = [("N2", [b, H]), ("RES", [b, H]),
               ("WGATE", [H, INTER]), ("WUP", [H, INTER]), ("WDOWN", [INTER, H])]
    streams = {}
    for n, sh in base_in:
        lines.append(f"IN {n} AS T2:[{','.join(map(str, sh))}]")
        streams[n] = {"kind": "T", "shape": sh}
    lines += ["G = MATMUL(N2, WGATE)", "U = MATMUL(N2, WUP)",
              "SIL = SILU(G)", "M = MUL(SIL, U)", "D = MATMUL(M, WDOWN)",
              "OUT = ADD(RES, D)"]
    out = DEMOS / f"mlp-batch-b{b}.asm"
    out.write_text("\n".join(lines) + "\n")
    shp = Path(f"/tmp/opencode/qwen_full/mlp_shapes_b{b}.json")
    shp.parent.mkdir(parents=True, exist_ok=True)
    shp.write_text(json.dumps({"streams": streams}, indent=1))
    print(f"wrote {out} + {shp} ({len(lines)} lines)")


def write_head(b):
    lines = ["CONFIG t2 30", "CONFIG bridge_f 30", "CONFIG threads 32",
             "CONFIG plane_e 16", "CONFIG eps_ln 1e-6"]
    base_in = [("X", [b, H]), ("R", [H]), ("HEAD", [H, 152064])]
    streams = {}
    for n, sh in base_in:
        lines.append(f"IN {n} AS T2:[{','.join(map(str, sh))}]")
        streams[n] = {"kind": "T", "shape": sh}
    lines += ["N = RMSNORM(X, R)", "LOGITS = MATMUL(N, HEAD)"]
    out = DEMOS / f"head-batch-b{b}.asm"
    out.write_text("\n".join(lines) + "\n")
    shp = Path(f"/tmp/opencode/qwen_full/head_batch_shapes_b{b}.json")
    shp.write_text(json.dumps({"streams": streams}, indent=1))
    print(f"wrote {out} + {shp} ({len(lines)} lines)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--t", type=int, default=5)
    ap.add_argument("--b", type=int, default=4)
    ap.add_argument("--attn-threads", type=int, default=32)
    ap.add_argument("--attn-suffix", default="")
    a = ap.parse_args()
    write_attn(a.t, a.attn_threads, a.attn_suffix)
    write_attn_bmm(a.t, a.b)
    write_prefill_attn()
    write_mlp(a.b)
    write_head(a.b)
