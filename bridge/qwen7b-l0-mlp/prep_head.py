#!/usr/bin/env python3
"""Encode final_norm and lm_head to T2 planes for the head binary (cache)."""
import json, os
import numpy as np
from safetensors import safe_open

SNAP = os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen2-7B-Instruct/snapshots/f2826a00ceef68f0f2b946d945ecc0477ce4450c")
DIR = "/tmp/opencode/qwen_full"
PL = "/tmp/opencode/qwen_cache/head"; os.makedirs(PL, exist_ok=True)
PHI = (1 + 5 ** 0.5) / 2; BIAS = 32768; K = 512; MB = 30; NLVL = 65536
WMAP = json.load(open(os.path.join(DIR, "weight_map.json")))

def enc(name, vals):
    flat = np.asarray(vals, np.float64).reshape(-1); n = flat.size
    fs = [open(os.path.join(PL, f"{name}.{p}.bin"), "wb") for p in ("s", "e", "m", "z")]
    CH = 4_000_000
    for st in range(0, n, CH):
        v = flat[st:st + CH]; a = np.abs(v); z = (a == 0).astype(np.uint8)
        e = np.clip(np.round(K * np.log(a + 1e-15) / np.log(PHI)).astype(np.int64) + BIAS, 0, NLVL - 1)
        base = PHI ** ((e - BIAS) / K)
        m = np.clip(np.round((a / base - 1.0) * (1 << MB)).astype(np.int64), -(1 << MB), (1 << MB) - 1)
        s = np.where(v >= 0, 1, -1).astype(np.int8); s[z != 0] = 1; e[z != 0] = BIAS; m[z != 0] = 0
        fs[0].write(s.tobytes()); fs[1].write(e.astype(np.uint16).tobytes())
        fs[2].write(m.astype(np.int32).tobytes()); fs[3].write(z.tobytes())
    for f in fs: f.close()

enc("R", np.load(os.path.join(DIR, "final_norm.npy")))
print("R encoded", flush=True)
with safe_open(os.path.join(SNAP, WMAP["lm_head.weight"]), framework="pt") as f:
    t = f.get_tensor("lm_head.weight").float().numpy()
enc("HEAD", np.ascontiguousarray(t.T))
print("HEAD encoded", flush=True)
# copy a current X if present so the head can run standalone
src = "/tmp/opencode/build_qwen_l0/planes"
if os.path.exists(os.path.join(src, "X.s.bin")):
    import shutil
    for p in ("s", "e", "m", "z"): shutil.copy(os.path.join(src, f"X.{p}.bin"), os.path.join(PL, f"X.{p}.bin"))
    print("X copied", flush=True)
