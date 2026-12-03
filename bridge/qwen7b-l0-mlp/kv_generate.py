#!/usr/bin/env python3
"""28-layer KV prefill -> first generated token via a cached decode step."""
import json, os, subprocess, time
import numpy as np
from safetensors import safe_open

SNAP = os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen2-7B-Instruct/snapshots/f2826a00ceef68f0f2b946d945ecc0477ce4450c")
WMAP = json.load(open("/tmp/opencode/qwen_full/weight_map.json"))
PF = "/tmp/opencode/build_kv_prefill"; DEC = "/tmp/opencode/build_kv_dec5"
H5 = "/tmp/opencode/build_qwen_head"; H1 = "/tmp/opencode/build_head_s1"
CACHE = "/tmp/opencode/qwen_cache"; STATIC = os.path.join(CACHE, "static"); HEADP = os.path.join(CACHE, "head")
KV = "/tmp/opencode/kv"; PF_P = os.path.join(KV, "pf"); DC_P = os.path.join(KV, "dec"); H1P = os.path.join(KV, "head1")
for d in (PF_P, DC_P, H1P): os.makedirs(d, exist_ok=True)
PHI = (1 + 5 ** 0.5) / 2; BIAS = 32768; K = 512; MB = 30; NLVL = 65536
S, H = 5, 3584
PFM = json.load(open(os.path.join(PF, "kv_prefill.manifest.json")))
DCM = json.load(open(os.path.join(DEC, "kv_dec5.manifest.json")))
H5M = json.load(open(os.path.join(H5, "qwen_head_t2.manifest.json")))
H1M = json.load(open(os.path.join(H1, "head_s1.manifest.json")))
WEIGHTS = {"WQ", "BQ", "WK", "BK", "WV", "BV", "WO", "WGATE", "WUP", "WDOWN", "LN1", "LN2"}

def enc(name, vals, d):
    flat = np.asarray(vals, np.float64).reshape(-1); a = np.abs(flat); z = (a == 0).astype(np.uint8)
    e = np.clip(np.round(K * np.log(a + 1e-15) / np.log(PHI)).astype(np.int64) + BIAS, 0, NLVL - 1)
    base = PHI ** ((e - BIAS) / K)
    m = np.clip(np.round((a / base - 1.0) * (1 << MB)).astype(np.int64), -(1 << MB), (1 << MB) - 1)
    s = np.where(flat >= 0, 1, -1).astype(np.int8); s[z != 0] = 1; e[z != 0] = BIAS; m[z != 0] = 0
    s.tofile(os.path.join(d, f"{name}.s.bin")); e.astype(np.int32).tofile(os.path.join(d, f"{name}.e.bin"))
    m.astype(np.int32).tofile(os.path.join(d, f"{name}.m.bin")); z.tofile(os.path.join(d, f"{name}.z.bin"))

def rd(d, name, shape):
    s = np.fromfile(os.path.join(d, f"out_{name}.s.bin"), np.int8); e = np.fromfile(os.path.join(d, f"out_{name}.e.bin"), np.int32)
    m = np.fromfile(os.path.join(d, f"out_{name}.m.bin"), np.int32); z = np.fromfile(os.path.join(d, f"out_{name}.z.bin"), np.uint8)
    v = s.astype(np.float64) * PHI ** ((e.astype(np.int64) - BIAS) / K) * (1.0 + m.astype(np.float64) / (2 ** MB))
    return np.where(z != 0, 0.0, v).reshape(shape)

def run(exe, man, dirs, out):
    argv = [exe]
    for name in man["inputs"]:
        d = dirs[name]
        if name == "POS": argv.append(os.path.join(d, "POS.bin"))
        else:
            for p in ("s", "e", "m", "z"): argv.append(os.path.join(d, f"{name}.{p}.bin"))
    for name in man["outputs"]:
        for p in ("s", "e", "m", "z"): argv.append(os.path.join(out, f"out_{name}.{p}.bin"))
    r = subprocess.run(argv, capture_output=True)
    if r.returncode != 0: raise RuntimeError(f"{exe} rc={r.returncode}: {r.stderr[:300]}")

# embedding table for generated tokens
with safe_open(os.path.join(SNAP, WMAP["model.embed_tokens.weight"]), framework="pt") as f:
    EMB = f.get_tensor("model.embed_tokens.weight").float().numpy()

X = np.load("/tmp/opencode/prompts/p1/X.npy"); assert X.shape == (S, H)
kvh = ["0", "7", "14", "21"]
Kc, Vc = {}, {}
t0 = time.time()
for i in range(28):
    enc("X", X, PF_P)
    dirs = {n: (PF_P if n == "X" else (STATIC if n in ("MASK", "POS") else os.path.join(CACHE, f"layer{i}"))) for n in PFM["inputs"]}
    run(os.path.join(PF, "kv_prefill"), PFM, dirs, PF_P)
    X = rd(PF_P, "OUT", (S, H))
    for g, h in enumerate(kvh):
        Kc[(i, g)] = np.ascontiguousarray(rd(PF_P, f"K{h}", (S, 128)).T)   # [128,5]
        Vc[(i, g)] = np.ascontiguousarray(rd(PF_P, f"V{h}", (S, 128)).T)
pf_s = time.time() - t0
print(f"prefill 28 layers {pf_s:.1f}s", flush=True)

# head S=5 on final hidden -> logits, y5 at position 4
enc("X", X, HEADP)
run(os.path.join(H5, "qwen_head_t2"), H5M, {n: HEADP for n in H5M["inputs"]}, HEADP)
logits5 = rd(HEADP, "LOGITS", (S, 152064))
y5 = int(logits5[4].argmax())

# decode position 5 with token y5
t1 = time.time()
X = EMB[y5].reshape(1, H)
for i in range(28):
    enc("X", X, DC_P)
    for g in range(4):
        enc(f"KC{g}", Kc[(i, g)], DC_P); enc(f"VC{g}", Vc[(i, g)], DC_P)
    np.array([5], dtype=np.int64).tofile(os.path.join(DC_P, "POS.bin"))
    dirs = {n: (os.path.join(CACHE, f"layer{i}") if n in WEIGHTS else DC_P) for n in DCM["inputs"]}
    run(os.path.join(DEC, "kv_dec5"), DCM, dirs, DC_P)
    X = rd(DC_P, "OUT", (1, H))
    for g in range(4):
        Kc[(i, g)] = rd(DC_P, f"KC{g}N", (128, 6)); Vc[(i, g)] = rd(DC_P, f"VC{g}N", (128, 6))
dec_s = time.time() - t1

enc("X", X, H1P)
run(os.path.join(H1, "head_s1"), H1M, {n: (H1P if n == "X" else HEADP) for n in H1M["inputs"]}, H1P)
logits1 = rd(H1P, "LOGITS", (1, 152064))
y6 = int(logits1[0].argmax())
print(f"first decode token {dec_s:.1f}s", flush=True)
print(f"generated ids: y5={y5} y6={y6}", flush=True)
print(f"total {time.time()-t0:.1f}s", flush=True)
