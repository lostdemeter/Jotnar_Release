#!/usr/bin/env python3
"""One-layer KV proof: prefill 4 positions, decode the 5th from the cache,
and compare to the full-sequence layer's position-4 output."""
import json, os, subprocess
import numpy as np

PF = "/tmp/opencode/build_kv_prefill"; DC = "/tmp/opencode/build_kv_decode"
CACHE = "/tmp/opencode/qwen_cache/layer0"; STATIC = "/tmp/opencode/qwen_cache/static"
KV = "/tmp/opencode/kv"; PF_P = os.path.join(KV, "pf"); DC_P = os.path.join(KV, "dec")
for d in (PF_P, DC_P): os.makedirs(d, exist_ok=True)
PHI = (1 + 5 ** 0.5) / 2; BIAS = 32768; K = 512; MB = 30; NLVL = 65536
S, H = 5, 3584
PFM = json.load(open(os.path.join(PF, "kv_prefill.manifest.json")))
DCM = json.load(open(os.path.join(DC, "kv_decode.manifest.json")))

def enc(name, vals, d):
    flat = np.asarray(vals, np.float64).reshape(-1); n = flat.size
    a = np.abs(flat); z = (a == 0).astype(np.uint8)
    e = np.clip(np.round(K * np.log(a + 1e-15) / np.log(PHI)).astype(np.int64) + BIAS, 0, NLVL - 1)
    base = PHI ** ((e - BIAS) / K)
    m = np.clip(np.round((a / base - 1.0) * (1 << MB)).astype(np.int64), -(1 << MB), (1 << MB) - 1)
    s = np.where(flat >= 0, 1, -1).astype(np.int8); s[z != 0] = 1; e[z != 0] = BIAS; m[z != 0] = 0
    s.tofile(os.path.join(d, f"{name}.s.bin")); e.astype(np.int32).tofile(os.path.join(d, f"{name}.e.bin"))
    m.astype(np.int32).tofile(os.path.join(d, f"{name}.m.bin")); z.tofile(os.path.join(d, f"{name}.z.bin"))

def dec_stream(d, name, shape):
    s = np.fromfile(os.path.join(d, f"out_{name}.s.bin"), np.int8)
    e = np.fromfile(os.path.join(d, f"out_{name}.e.bin"), np.int32)
    m = np.fromfile(os.path.join(d, f"out_{name}.m.bin"), np.int32)
    z = np.fromfile(os.path.join(d, f"out_{name}.z.bin"), np.uint8)
    v = s.astype(np.float64) * PHI ** ((e.astype(np.int64) - BIAS) / K) * (1.0 + m.astype(np.float64) / (2 ** MB))
    return np.where(z != 0, 0.0, v).reshape(shape)

def run(exe, man, name_dirs, out_dir):
    argv = [exe]
    for name in man["inputs"]:
        d = name_dirs[name]
        if name == "POS": argv.append(os.path.join(d, "POS.bin"))
        else:
            for p in ("s", "e", "m", "z"): argv.append(os.path.join(d, f"{name}.{p}.bin"))
    for name in man["outputs"]:
        for p in ("s", "e", "m", "z"): argv.append(os.path.join(out_dir, f"out_{name}.{p}.bin"))
    r = subprocess.run(argv, capture_output=True)
    if r.returncode != 0: raise SystemExit(f"{exe} rc={r.returncode}: {r.stderr[:300]}")

# prefill
X = np.load("/tmp/opencode/prompts/p1/X.npy"); assert X.shape == (S, H)
enc("X", X, PF_P)
weights = {"WQ", "BQ", "WK", "BK", "WV", "BV", "WO", "WGATE", "WUP", "WDOWN", "LN1", "LN2"}
pf_dirs = {n: (PF_P if n == "X" else (STATIC if n in ("MASK", "POS") else CACHE)) for n in PFM["inputs"]}
print("prefill inputs:", PFM["inputs"])
print("prefill outputs:", PFM["outputs"])
run(os.path.join(PF, "kv_prefill"), PFM, pf_dirs, PF_P)
OUTpf = dec_stream(PF_P, "OUT", (S, H))

# build caches from K/V at positions 0..3, per KV head
kv_names = ["0", "7", "14", "21"]
Kc, Vc = {}, {}
for g, h in enumerate(kv_names):
    Kfull = dec_stream(PF_P, f"K{h}", (S, 128))[0:4]     # [4,128]
    Vfull = dec_stream(PF_P, f"V{h}", (S, 128))[0:4]
    Kc[g] = np.ascontiguousarray(Kfull.T)                # [128,4]
    Vc[g] = np.ascontiguousarray(Vfull.T)
    enc(f"KC{g}", Kc[g], DC_P); enc(f"VC{g}", Vc[g], DC_P)

# decode inputs: X = position 4 only, POS = [4]
enc("X", X[4:5], DC_P)
np.array([4], dtype=np.int64).tofile(os.path.join(DC_P, "POS.bin"))
dc_dirs = {}
for n in DCM["inputs"]:
    if n in weights: dc_dirs[n] = CACHE
    elif n == "POS": dc_dirs[n] = DC_P
    else: dc_dirs[n] = DC_P
print("decode outputs:", DCM["outputs"])
run(os.path.join(DC, "kv_decode"), DCM, dc_dirs, DC_P)
OUTdc = dec_stream(DC_P, "OUT", (1, H))

target = OUTpf[4:5]
d = np.abs(OUTdc - target)
print(f"decode vs full-sequence pos4: max_abs={d.max():.4e} mean_abs={d.mean():.4e} rel={d.max()/np.abs(target).max():.3e}")
