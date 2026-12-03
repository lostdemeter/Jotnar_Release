#!/usr/bin/env python3
"""Run the full-width (18944-neuron) L0 MLP T2 artifact on real frozen planes.

Reads the emitted binary's 16 input plane files, writes 8 output planes,
decodes Y, and measures:
  (a) evaluation agreement vs float64 on the same lattice-decoded inputs
  (b) lattice-vs-bf16 weight quantization error
  (c) block-output error attributable to weight quantization
"""
import json, os, sys, subprocess, hashlib
import numpy as np
sys.path.insert(0, "/tmp/opencode")
from mcp_probe import MCP

KD, N, TOKEN, MB = 3584, 18944, 100, 24
PHI = (1 + 5 ** 0.5) / 2; BIAS = 32768; KL = 512
BASE = "/tmp/opencode/build_full"
PL = os.path.join(BASE, "planes"); os.makedirs(PL, exist_ok=True)
FROZEN = "/home/balrog/Documents/OpenCode/holographic_enhancement_backup/holographic_enhancement/data/qwen7b_l0_mlp.npz"
MANIFEST = "/home/balrog/Documents/OpenCode/holographic_enhancement_backup/holographic_enhancement/data/qwen7b_l0_mlp_manifest.json"
SNAP = os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen2-7B-Instruct/snapshots/f2826a00ceef68f0f2b946d945ecc0477ce4450c")

man = json.load(open(MANIFEST)); npz = np.load(FROZEN)
def plane(n):
    r = man["refs"][n]
    return npz[r["blob"]] if "blob" in r else np.full(r["shape"], r.get("const", 0), dtype=r.get("dtype", "uint8"))
def dec(s, e, mm=None):
    v = s.astype(np.float64) * PHI ** ((e.astype(np.int64) - BIAS) / KL)
    return v * (1.0 + mm.astype(np.float64) / (2 ** MB)) if mm is not None else v

ws, we, wz = plane("wupT_s"), plane("wupT_e"), plane("wupT_z")
gs_, ge, gz = plane("wgateT_s"), plane("wgateT_e"), plane("wgateT_z")
ds, de, dz = plane("wdownT_s"), plane("wdownT_e"), plane("wdownT_z")

# X: real embedding row via MCP t2_encode
m = MCP(); m.request("initialize", {"protocolVersion": "2024-11-05", "capabilities": {},
                                    "clientInfo": {"name": "full", "version": "0"}})
m.notify("notifications/initialized")
from safetensors import safe_open
with safe_open(os.path.join(SNAP, "model-00001-of-00004.safetensors"), framework="pt") as f:
    Xrow = f.get_tensor("model.embed_tokens.weight")[TOKEN].float().numpy().astype(np.float64)
res = m.request("tools/call", {"name": "t2_encode", "arguments": {"values": [float(v) for v in Xrow],
                 "shape": [1, KD], "m_bits": MB}}).get("result", {})
xe = json.loads("\n".join(c.get("text", "") for c in res.get("content", []) if c.get("type") == "text"))
m.close()
Xs, Xe, Xm, Xz = (np.asarray(xe[k], dtype=np.int32 if k in ("e", "m") else (np.int8 if k == "s" else np.uint8)).reshape(-1) for k in ("s", "e", "m", "z"))
X_dec = dec(Xs, Xe, Xm)

def wr(name, s, e, mplane, z):
    s.astype(np.int8).tofile(os.path.join(PL, name + ".s.bin"))
    e.astype(np.int32).tofile(os.path.join(PL, name + ".e.bin"))
    mplane.astype(np.int32).tofile(os.path.join(PL, name + ".m.bin"))
    z.astype(np.uint8).tofile(os.path.join(PL, name + ".z.bin"))
zeros = lambda shape: np.zeros(int(np.prod(shape)), dtype=np.int32)
wr("X", Xs, Xe, Xm, Xz)
wr("WUP", ws, we, zeros(ws.shape), wz)
wr("WGATE", gs_, ge, zeros(gs_.shape), gz)
wr("WDOWN", ds, de, zeros(ds.shape), dz)

argv = [os.path.join(BASE, "qwen7b_l0_mlp_full")]
for name in ("X", "WUP", "WGATE", "WDOWN"):
    for p in ("s", "e", "m", "z"):
        argv.append(os.path.join(PL, f"{name}.{p}.bin"))
for name in ("OUT", "Y"):
    for p in ("s", "e", "m", "z"):
        argv.append(os.path.join(PL, f"out_{name}.{p}.bin"))
print("running full-width artifact ...")
rc = subprocess.run(argv, capture_output=True, text=True)
print("rc:", rc.returncode, "stderr:", (rc.stderr or "")[:300])
if rc.returncode != 0: raise SystemExit(1)

def rd(name):
    s = np.fromfile(os.path.join(PL, f"out_{name}.s.bin"), dtype=np.int8)
    e = np.fromfile(os.path.join(PL, f"out_{name}.e.bin"), dtype=np.int32)
    mm = np.fromfile(os.path.join(PL, f"out_{name}.m.bin"), dtype=np.int32)
    z = np.fromfile(os.path.join(PL, f"out_{name}.z.bin"), dtype=np.uint8)
    return s, e, mm, z
Ys, Ye, Ym, Yz = rd("Y")
Y = dec(Ys, Ye, Ym)
print("Y planes sha256:", hashlib.sha256(b"".join(a.tobytes() for a in (Ys, Ye, Ym, Yz))).hexdigest()[:16])

# (a) evaluation agreement vs float64 on the same lattice-decoded inputs
WUP_l = dec(ws, we); WG_l = dec(gs_, ge)
up = X_dec @ WUP_l; gate = X_dec @ WG_l
del WUP_l, WG_l
mid = (gate / (1.0 + np.exp(-gate))) * up
del up, gate
WD_l = dec(ds, de); out = mid @ WD_l
ref = X_dec + out
del WD_l, out, mid
diff = np.abs(Y - ref)
print(f"(a) eval agreement: max_abs={diff.max():.6e} mean_abs={diff.mean():.6e} ref_max={np.abs(ref).max():.4f}")

# (b) lattice vs bf16 weight error, (c) block output with bf16 weights
def load_bf(key):
    with safe_open(os.path.join(SNAP, "model-00001-of-00004.safetensors"), framework="pt") as f:
        return f.get_tensor(key).float().numpy().astype(np.float64)
for tag, key, s, e in (("wup", "model.layers.0.mlp.up_proj.weight", ws, we),
                       ("wgate", "model.layers.0.mlp.gate_proj.weight", gs_, ge),
                       ("wdown", "model.layers.0.mlp.down_proj.weight", ds, de)):
    Wb = load_bf(key)
    if tag == "wdown":
        Wb = Wb  # down_proj is (3584,18944); lattice wdownT is (18944,3584) = Wb.T
        WbT = np.ascontiguousarray(Wb.T)
        Wl = dec(s, e)
        rel = np.linalg.norm(Wl - WbT) / np.linalg.norm(WbT)
        mx = np.abs(Wl - WbT).max()
        del WbT, Wl
    else:
        WbT = np.ascontiguousarray(Wb.T)  # (3584,18944)
        Wl = dec(s, e)
        rel = np.linalg.norm(Wl - WbT) / np.linalg.norm(WbT)
        mx = np.abs(Wl - WbT).max()
        del WbT, Wl
    del Wb
    print(f"(b) {tag}: lattice-vs-bf16 rel={rel:.6e} max_abs={mx:.6e}")

# (c) block output using bf16 weights
WUP_b = load_bf("model.layers.0.mlp.up_proj.weight").T
WG_b = load_bf("model.layers.0.mlp.gate_proj.weight").T
up_b = X_dec @ WUP_b; gate_b = X_dec @ WG_b
del WUP_b, WG_b
mid_b = (gate_b / (1.0 + np.exp(-gate_b))) * up_b
del up_b, gate_b
WD_b = load_bf("model.layers.0.mlp.down_proj.weight").T
ref_b = X_dec + mid_b @ WD_b
del WD_b, mid_b
d2 = np.abs(ref - ref_b)
print(f"(c) block output: lattice-vs-bf16 max_abs={d2.max():.6e} mean_abs={d2.mean():.6e} bf16_max={np.abs(ref_b).max():.4f}")
print(f"    artifact-vs-bf16 max_abs={np.abs(Y-ref_b).max():.6e}")
