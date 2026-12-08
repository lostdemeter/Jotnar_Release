#!/usr/bin/env python3
"""Emit the merged-QKV / merged-gate-up decode graph for the configured model."""
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kv_common as kv  # noqa: E402
from geom import load_geom  # noqa: E402

ROOT = kv.ROOT
G = load_geom()
H, NH, NKV, HD = G.hidden, G.n_head, G.n_kv, G.head_dim
KV, I, VOCAB, LAYERS = G.kv, G.intermediate, G.vocab, G.layers
TMAX = kv.TMAX
ASM = Path(os.environ.get(
    "KV_ASM_OUT", str(ROOT / "demos/qwen2-7b/decode-model-head-merged-f16.asm")))
OUT = Path(os.environ.get("JOTNAR_DECODE_MERGED",
                          str(kv.WORK / "decode_merged")))
OUT.mkdir(parents=True, exist_ok=True)

body = [
    "N1 = RMSNORM(X, LN1)",
    "QKV = ADD(MATMUL_F16(N1, WQKV), BQKV)",
    f"Q = SLICE(QKV, 1, 0, {H})",
    f"KN = SLICE(QKV, 1, {H}, {H + KV})",
    f"VN = SLICE(QKV, 1, {H + KV}, {H + 2 * KV})",
    f"QROT = ROPE(Q, POS, {NH}, {HD})",
    f"KNEW = ROPE(KN, POS, {NKV}, {HD})",
    f"A = QWEN_ATTN_KV(QROT, KNEW, VN, KC, VC, LEN, {NH}, {NKV}, {HD})",
    "O = MATMUL_F16(A, WO)",
    "RES = ADD(X, O)",
    "N2 = RMSNORM(RES, LN2)",
    "GU = MATMUL_F16(N2, WGU)",
    f"M = SWIGLU(GU, {I})",
    "D = MATMUL_F16(M, WDOWN)",
    "OUT = ADD(RES, D)",
]
input_meta = {
    "X": f"F:[1,{H}]",
    "LN1": f"F:[{H}]", "LN2": f"F:[{H}]",
    "WQKV": f"F:[{H},{H + 2 * KV}]",
    "BQKV": f"F:[1,{H + 2 * KV}]",
    "WO": f"F:[{H},{H}]",
    "WGU": f"F:[{H},{2 * I}]",
    "WDOWN": f"F:[{I},{H}]",
    "KC": f"F:[{TMAX},{KV}]", "VC": f"F:[{TMAX},{KV}]",
}
assigned = set()
for line in body:
    m = re.match(r"\s*([A-Za-z_]\w*)\s*=", line)
    if m:
        assigned.add(m.group(1))
shared = {"X", "POS", "LEN"}
stream_names = (assigned | set(input_meta)) - shared
weights = ["WQKV", "WO", "WGU", "WDOWN"]
layer_inputs = ["LN1", "LN2", "WQKV", "BQKV", "WO", "WGU", "WDOWN"]

FUSED = (os.environ.get("KV_FUSED_LAYER") == "1"
         and H == 3584 and KV == 512 and I == 18944)
if os.environ.get("KV_FUSED_LAYER") == "1" and not FUSED:
    print("KV_FUSED_LAYER ignored: QWEN_LAYER is 7B-only", flush=True)


def layer_lines(i, inp, out_name):
    if FUSED:
        outs = "OUT" if out_name == "OUT" else f"L{i}_OUT"
        return [f"{outs} = QWEN_LAYER({inp}, L{i}_LN1, L{i}_LN2, L{i}_WQKV, "
                f"L{i}_BQKV, L{i}_WO, L{i}_WGU, L{i}_WDOWN, L{i}_KC, "
                f"L{i}_VC, POS, LEN)"]
    out = []
    for line in body:
        s = re.sub(r"\bX\b", inp, line)
        for name in sorted(stream_names, key=len, reverse=True):
            s = re.sub(rf"\b{re.escape(name)}\b", f"L{i}_{name}", s)
        if out_name == "OUT":
            s = s.replace(f"L{i}_OUT =", "OUT =")
        out.append(s)
    out.append(f"L{i}_KCA = KV_APPEND(L{i}_KC, L{i}_KNEW, LEN)")
    out.append(f"L{i}_VCA = KV_APPEND(L{i}_VC, L{i}_VN, LEN)")
    return out


rb = f"{G.rope_theta:.0f}" if G.rope_theta == int(G.rope_theta) else f"{G.rope_theta:g}"
lines = ["CONFIG threads 32", "CONFIG eps_ln 1e-6",
         f"CONFIG eps_rms {G.rms_norm_eps:g}",
         f"CONFIG rope_base {rb}", "CONFIG nosync 1",
         "CONFIG gemv 1", "CONFIG graph 0" if FUSED else "CONFIG graph 1"]
lines += G.rope_config_lines()
half = [f"L{i}_{w}" for i in range(LAYERS) for w in weights] + ["HEAD"]
if os.environ.get("KV_F16") == "1":
    half += [f"L{i}_{k}" for i in range(LAYERS) for k in ("KC", "VC")]
lines.append("CONFIG half_inputs " + ",".join(half))
_share = [f"L{i}_{w}" for i in range(LAYERS)
          for w in ("WQKV", "WGU", "WO", "WDOWN")]
_share += [f"L{i}_{k}" for i in range(LAYERS) for k in ("KC", "VC")]
_share += ["HEAD"]
lines.append("CONFIG ipc_export " +
             os.environ.get("JOTNAR_IPC", "/tmp/opencode/jobs/jotnar_ipc.txt"))
lines.append("CONFIG ipc_share " + ",".join(_share))
lines.append("CONFIG serve_inputs X,POS,LEN")
lines.append("CONFIG serve_outputs TOK")
lines.append(f"IN X AS F:[1,{H}]")
for i in range(LAYERS):
    for n in layer_inputs:
        lines.append(f"IN L{i}_{n} AS {input_meta[n]}")
    lines.append(f"IN L{i}_KC AS F:[{TMAX},{KV}]")
    lines.append(f"IN L{i}_VC AS F:[{TMAX},{KV}]")
lines += ["IN POS AS I:[1]", "IN LEN AS I:[1]"]
lines += [f"IN R AS F:[{H}]", f"IN HEAD AS F:[{H},{VOCAB}]"]
for i in range(LAYERS):
    inp = "X" if i == 0 else f"L{i-1}_OUT"
    out_name = "OUT" if i == LAYERS - 1 else None
    lines += layer_lines(i, inp, out_name)
lines += ["NORM = RMSNORM(OUT, R)", "LOGITS = MATMUL_F16(NORM, HEAD)",
          "TOK = ARGMAX(LOGITS, 1)"]
ASM.write_text("\n".join(lines) + "\n")

streams = {"X": {"kind": "F", "shape": [1, H]}}
for i in range(LAYERS):
    for n in layer_inputs:
        dims = [int(x) for x in
                input_meta[n].split(":[")[1].split("]")[0].split(",")]
        streams[f"L{i}_{n}"] = {"kind": "F", "shape": dims}
    streams[f"L{i}_KC"] = {"kind": "F", "shape": [TMAX, KV]}
    streams[f"L{i}_VC"] = {"kind": "F", "shape": [TMAX, KV]}
streams["POS"] = {"kind": "I", "shape": [1]}
streams["LEN"] = {"kind": "I", "shape": [1]}
streams["R"] = {"kind": "F", "shape": [H]}
streams["HEAD"] = {"kind": "F", "shape": [H, VOCAB]}
json.dump({"streams": streams}, open(OUT / "shapes.json", "w"))
print("generated", len(lines), "lines, TMAX", TMAX, "H", H,
      "layers", LAYERS, "fused", FUSED)
