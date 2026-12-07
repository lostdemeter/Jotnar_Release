#!/usr/bin/env python3
"""Final norm + lm_head in T2 over the chained hidden state; compare to HF logits."""
import json, os, shutil, subprocess, time
import numpy as np
from safetensors import safe_open

SNAP = os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen2-7B-Instruct/snapshots/f2826a00ceef68f0f2b946d945ecc0477ce4450c")
DIR = "/tmp/opencode/qwen_full"
BASE = "/tmp/opencode/build_qwen_head"; PL = os.path.join(BASE, "planes"); os.makedirs(PL, exist_ok=True)
SRC = "/tmp/opencode/build_qwen_l0/planes"
PHI = (1 + 5 ** 0.5) / 2; BIAS = 32768; K = 512; MB = 30; NLVL = 65536
S, H, V = 5, 3584, 152064
MAN = json.load(open(os.path.join(BASE, "qwen_head_t2.manifest.json")))

class Enc:
    def __init__(self, name):
        self.f = [open(os.path.join(PL, f"{name}.{p}.bin"), "wb") for p in ("s", "e", "m", "z")]
    def write(self, vals):
        flat = np.asarray(vals, np.float64).reshape(-1)
        CH = 8_000_000
        for st in range(0, flat.size, CH):
            v = flat[st:st + CH]; a = np.abs(v); z = (a == 0).astype(np.uint8)
            e = np.clip(np.round(K * np.log(a + 1e-15) / np.log(PHI)).astype(np.int64) + BIAS, 0, NLVL - 1)
            base = PHI ** ((e - BIAS) / K)
            m = np.clip(np.round((a / base - 1.0) * (1 << MB)).astype(np.int64), -(1 << MB), (1 << MB) - 1)
            s = np.where(v >= 0, 1, -1).astype(np.int8); s[z != 0] = 1; e[z != 0] = BIAS; m[z != 0] = 0
            self.f[0].write(s.tobytes()); self.f[1].write(e.astype(np.int32).tobytes())
            self.f[2].write(m.astype(np.int32).tobytes()); self.f[3].write(z.tobytes())
    def close(self):
        for f in self.f: f.close()

# final hidden state from the chain
for p in ("s", "e", "m", "z"):
    shutil.copy(os.path.join(SRC, f"X.{p}.bin"), os.path.join(PL, f"X.{p}.bin"))

final_norm = np.load(os.path.join(DIR, "final_norm.npy"))
enc = Enc("R"); enc.write(final_norm); enc.close()

print("encoding lm_head (152064x3584) ...", flush=True)
t0 = time.time()
idx = json.load(open(os.path.join(DIR, "weight_map.json")))
with safe_open(os.path.join(SNAP, idx["lm_head.weight"]), framework="pt") as f:
    t = f.get_tensor("lm_head.weight").float().numpy()   # (152064, 3584)
enc = Enc("HEAD")
for k0 in range(0, H, 64):
    k1 = min(H, k0 + 64)
    enc.write(np.ascontiguousarray(t[:, k0:k1].T))       # (rows, 152064)
enc.close()
del t
print(f"head encoded in {time.time()-t0:.1f}s", flush=True)

argv = [os.path.join(BASE, "qwen_head_t2")]
for name in MAN["inputs"]:
    for p in ("s", "e", "m", "z"):
        argv.append(os.path.join(PL, f"{name}.{p}.bin"))
for p in ("s", "e", "m", "z"):
    argv.append(os.path.join(PL, f"out_LOGITS.{p}.bin"))
print("running head binary ...", flush=True); t0 = time.time()
r = subprocess.run(argv, capture_output=True)
print(f"rc={r.returncode} {time.time()-t0:.1f}s {r.stderr[:200]!r}", flush=True)
if r.returncode != 0: raise SystemExit(1)

def dec(name, shape):
    s = np.fromfile(os.path.join(PL, f"out_{name}.s.bin"), np.int8)
    e = np.fromfile(os.path.join(PL, f"out_{name}.e.bin"), np.int32)
    m = np.fromfile(os.path.join(PL, f"out_{name}.m.bin"), np.int32)
    z = np.fromfile(os.path.join(PL, f"out_{name}.z.bin"), np.uint8)
    v = s.astype(np.float64) * PHI ** ((e.astype(np.int64) - BIAS) / K) * (1.0 + m.astype(np.float64) / (2 ** MB))
    return np.where(z != 0, 0.0, v).reshape(shape)

logits = dec("LOGITS", (S, V)); ref = np.load(os.path.join(DIR, "ref_logits_f32.npy"))
d = np.abs(logits - ref)
print(f"LOGITS vs HF: max_abs={d.max():.4e} mean_abs={d.mean():.4e} rel={d.max()/np.abs(ref).max():.2e}")
print("argmax match:", int((logits.argmax(-1) == ref.argmax(-1)).sum()), "/", S)
print("top1 ours:", logits.argmax(-1).tolist(), "ref:", ref.argmax(-1).tolist())
