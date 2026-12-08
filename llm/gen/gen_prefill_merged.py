#!/usr/bin/env python3
"""Generate the fixed-S merged prefill graph for the configured model.

The prefill writes the prompt K/V rows into the decode process's shared cache,
gathers the last hidden state, and runs the head + argmax for the first token.
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kv_common as kv  # noqa: E402
from geom import load_geom  # noqa: E402

ROOT = kv.ROOT
G = load_geom()
H, NH, NKV, HD = G.hidden, G.n_head, G.n_kv, G.head_dim
KV, I, VOCAB, LAYERS = G.kv, G.intermediate, G.vocab, G.layers
TMAX = int(os.environ.get("KV_TMAX", str(G.tmax)))
S = int(os.environ.get("KV_PREFILL_S", "2048"))
ASM = Path(os.environ.get(
    "KV_ASM_OUT", str(ROOT / "demos/qwen2-7b/prefill-model-merged-f16.asm")))
OUT = Path(os.environ.get("JOTNAR_PREFILL_MERGED",
                          str(kv.WORK / "prefill_merged")))
OUT.mkdir(parents=True, exist_ok=True)
PIO = Path(os.environ.get("KV_PREFILL_IO", str(OUT / "io")))
PIO.mkdir(parents=True, exist_ok=True)

SHARE = [f"L{i}_{w}" for i in range(LAYERS)
         for w in ("WQKV", "WGU", "WO", "WDOWN")]
SHARE += [f"L{i}_{k}" for i in range(LAYERS) for k in ("KC", "VC")]
SHARE += ["HEAD"]
HALF = [f"L{i}_{w}" for i in range(LAYERS)
        for w in ("WQKV", "WGU", "WO", "WDOWN")] + ["HEAD"]
if os.environ.get("KV_F16") == "1":
    HALF += [f"L{i}_{k}" for i in range(LAYERS) for k in ("KC", "VC")]

rb = f"{G.rope_theta:.0f}" if G.rope_theta == int(G.rope_theta) else f"{G.rope_theta:g}"
lines = ["CONFIG threads 32", "CONFIG eps_ln 1e-6",
         f"CONFIG eps_rms {G.rms_norm_eps:g}",
         f"CONFIG rope_base {rb}", "CONFIG nosync 1", "CONFIG cuda_arena 1",
         "CONFIG gemm_f16_out 1"]
lines += G.rope_config_lines()
lines.append("CONFIG half_inputs " + ",".join(HALF))
lines.append("CONFIG ipc_import " +
             os.environ.get("JOTNAR_IPC", "/tmp/opencode/jobs/jotnar_ipc.txt"))
lines.append("CONFIG ipc_share " + ",".join(SHARE))
lines.append("CONFIG serve_inputs P_X,P_POS,P_MASK,P_IDX")
lines.append("CONFIG serve_outputs P_TOK")
lines.append(f"IN P_X AS F:[{S},{H}]")
lines.append(f"IN P_POS AS I:[{S}]")
lines.append(f"IN P_MASK AS F:[{S},{S}]")
lines.append("IN P_IDX AS I:[1]")
for i in range(LAYERS):
    lines += [f"IN L{i}_LN1 AS F:[{H}]", f"IN L{i}_LN2 AS F:[{H}]",
              f"IN L{i}_WQKV AS F:[{H},{H + 2 * KV}]",
              f"IN L{i}_BQKV AS F:[1,{H + 2 * KV}]",
              f"IN L{i}_WO AS F:[{H},{H}]",
              f"IN L{i}_WGU AS F:[{H},{2 * I}]",
              f"IN L{i}_WDOWN AS F:[{I},{H}]",
              f"IN L{i}_KC AS F:[{TMAX},{KV}]",
              f"IN L{i}_VC AS F:[{TMAX},{KV}]"]
lines += [f"IN R AS F:[{H}]", f"IN HEAD AS F:[{H},{VOCAB}]"]

for i in range(LAYERS):
    x = "P_X" if i == 0 else f"L{i-1}_OUT"
    body = f"""L{i}_N1 = RMSNORM({x}, L{i}_LN1)
L{i}_QKV = ADD_BIAS(MATMUL_F16(L{i}_N1, L{i}_WQKV), L{i}_BQKV)
L{i}_Q = SLICE(L{i}_QKV, 1, 0, {H})
L{i}_KN = SLICE(L{i}_QKV, 1, {H}, {H + KV})
L{i}_VN = SLICE(L{i}_QKV, 1, {H + KV}, {H + 2 * KV})
L{i}_QROT = ROPE(L{i}_Q, P_POS, {NH}, {HD})
L{i}_KNEW = ROPE(L{i}_KN, P_POS, {NKV}, {HD})
L{i}_A = QWEN_ATTN(L{i}_QROT, L{i}_KNEW, L{i}_VN, P_MASK, {NH}, {NKV}, {HD}, {S})
L{i}_KCS = KV_STORE(L{i}_KC, L{i}_KNEW, 0)
L{i}_VCS = KV_STORE(L{i}_VC, L{i}_VN, 0)
L{i}_O = MATMUL_F16(L{i}_A, L{i}_WO)
L{i}_RES = ADD({x}, L{i}_O)
L{i}_N2 = RMSNORM(L{i}_RES, L{i}_LN2)
L{i}_GU = MATMUL_F16(L{i}_N2, L{i}_WGU)
L{i}_M = SWIGLU(L{i}_GU, {I})
L{i}_D = MATMUL_F16(L{i}_M, L{i}_WDOWN)
L{i}_OUT = ADD(L{i}_RES, L{i}_D)"""
    lines += [l for l in body.splitlines() if l.strip()]
lines += [f"LAST = GATHER(L{LAYERS-1}_OUT, P_IDX)",
          "NORM = RMSNORM(LAST, R)",
          "LOGITS = MATMUL_F16(NORM, HEAD)", "P_TOK = ARGMAX(LOGITS, 1)"]
ASM.write_text("\n".join(lines) + "\n")

streams = {"P_X": {"kind": "F", "shape": [S, H]},
           "P_POS": {"kind": "I", "shape": [S]},
           "P_MASK": {"kind": "F", "shape": [S, S]},
           "P_IDX": {"kind": "I", "shape": [1]}}
for i in range(LAYERS):
    streams[f"L{i}_LN1"] = {"kind": "F", "shape": [H]}
    streams[f"L{i}_LN2"] = {"kind": "F", "shape": [H]}
    streams[f"L{i}_WQKV"] = {"kind": "F", "shape": [H, H + 2 * KV]}
    streams[f"L{i}_BQKV"] = {"kind": "F", "shape": [1, H + 2 * KV]}
    streams[f"L{i}_WO"] = {"kind": "F", "shape": [H, H]}
    streams[f"L{i}_WGU"] = {"kind": "F", "shape": [H, 2 * I]}
    streams[f"L{i}_WDOWN"] = {"kind": "F", "shape": [I, H]}
    streams[f"L{i}_KC"] = {"kind": "F", "shape": [TMAX, KV]}
    streams[f"L{i}_VC"] = {"kind": "F", "shape": [TMAX, KV]}
streams["R"] = {"kind": "F", "shape": [H]}
streams["HEAD"] = {"kind": "F", "shape": [H, VOCAB]}
json.dump({"streams": streams}, open(OUT / "shapes.json", "w"))

if not (PIO / "P_X.f32").exists():
    import numpy as np
    np.zeros((S, H), dtype=np.float32).tofile(PIO / "P_X.f32")
    np.zeros(S, dtype=np.int64).tofile(PIO / "P_POS.f32")
    np.zeros((S, S), dtype=np.float32).tofile(PIO / "P_MASK.f32")
    np.zeros(1, dtype=np.int64).tofile(PIO / "P_IDX.f32")
print("generated", len(lines), "lines, S", S, "TMAX", TMAX, "H", H,
      "layers", LAYERS)
