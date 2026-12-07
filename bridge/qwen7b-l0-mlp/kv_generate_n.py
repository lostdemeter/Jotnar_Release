#!/usr/bin/env python3
"""Exact T2 KV generation horizon: prompt -> N greedy tokens, compared stepwise."""
import argparse
import json
import os
import subprocess
import time

import numpy as np
from safetensors import safe_open

SNAP = os.path.expanduser(
    "~/.cache/huggingface/hub/models--Qwen--Qwen2-7B-Instruct/snapshots/"
    "f2826a00ceef68f0f2b946d945ecc0477ce4450c"
)
WMAP = json.load(open("/tmp/opencode/qwen_full/weight_map.json"))
PF = "/tmp/opencode/build_kv_prefill"
H5 = "/tmp/opencode/build_qwen_head"
H1 = "/tmp/opencode/build_head_s1"
CACHE = "/tmp/opencode/qwen_cache"
STATIC = os.path.join(CACHE, "static")
HEADP = os.path.join(CACHE, "head")
KV = "/tmp/opencode/kv"
PF_P = os.path.join(KV, "pf")
DC_P = os.path.join(KV, "gen")
H1P = os.path.join(KV, "head1")
for d in (PF_P, DC_P, H1P):
    os.makedirs(d, exist_ok=True)
PHI = (1 + 5 ** 0.5) / 2
BIAS, K, MB, NLVL = 32768, 512, 30, 65536
S, H = 5, 3584
PFM = json.load(open(os.path.join(PF, "kv_prefill.manifest.json")))
H5M = json.load(open(os.path.join(H5, "qwen_head_t2.manifest.json")))
H1M = json.load(open(os.path.join(H1, "head_s1.manifest.json")))
WEIGHTS = {"WQ", "BQ", "WK", "BK", "WV", "BV", "WO", "WGATE", "WUP", "WDOWN", "LN1", "LN2"}


def enc(name, vals, d):
    flat = np.asarray(vals, np.float64).reshape(-1)
    a = np.abs(flat)
    z = (a == 0).astype(np.uint8)
    e = np.clip(np.round(K * np.log(a + 1e-15) / np.log(PHI)).astype(np.int64) + BIAS, 0, NLVL - 1)
    base = PHI ** ((e - BIAS) / K)
    m = np.clip(np.round((a / base - 1.0) * (1 << MB)).astype(np.int64), -(1 << MB), (1 << MB) - 1)
    s = np.where(flat >= 0, 1, -1).astype(np.int8)
    s[z != 0] = 1; e[z != 0] = BIAS; m[z != 0] = 0
    s.tofile(os.path.join(d, f"{name}.s.bin")); e.astype(np.uint16).tofile(os.path.join(d, f"{name}.e.bin"))
    m.astype(np.int32).tofile(os.path.join(d, f"{name}.m.bin")); z.tofile(os.path.join(d, f"{name}.z.bin"))


def rd(d, name, shape):
    s = np.fromfile(os.path.join(d, f"out_{name}.s.bin"), np.int8)
    e = np.fromfile(os.path.join(d, f"out_{name}.e.bin"), np.int32)
    m = np.fromfile(os.path.join(d, f"out_{name}.m.bin"), np.int32)
    z = np.fromfile(os.path.join(d, f"out_{name}.z.bin"), np.uint8)
    v = s.astype(np.float64) * PHI ** ((e.astype(np.int64) - BIAS) / K) * (1.0 + m.astype(np.float64) / (2 ** MB))
    return np.where(z != 0, 0.0, v).reshape(shape)


def run(exe, man, dirs, out):
    argv = [exe]
    for name in man["inputs"]:
        d = dirs[name]
        if name == "POS":
            argv.append(os.path.join(d, "POS.bin"))
        else:
            for p in ("s", "e", "m", "z"):
                argv.append(os.path.join(d, f"{name}.{p}.bin"))
    for name in man["outputs"]:
        for p in ("s", "e", "m", "z"):
            argv.append(os.path.join(out, f"out_{name}.{p}.bin"))
    r = subprocess.run(argv, capture_output=True)
    if r.returncode != 0:
        raise RuntimeError(f"{exe} rc={r.returncode}: {r.stderr[:300]}")


_ap = argparse.ArgumentParser()
_ap.add_argument("--prompt", default="p1")
_ap.add_argument("--n", type=int, default=8)
_ap.add_argument("--hf", default="/tmp/opencode/hf_greedy_p1.json")
_ap.add_argument("--out", default="/tmp/opencode/kv_horizon.json")
_ap.add_argument("--trace", action="store_true", help="print per-layer timings")
_a = _ap.parse_args()
PID, N_NEW = _a.prompt, _a.n

with safe_open(os.path.join(SNAP, WMAP["model.embed_tokens.weight"]), framework="pt") as f:
    EMB = f.get_tensor("model.embed_tokens.weight").float().numpy()

X = np.load(f"/tmp/opencode/prompts/{PID}/X.npy")
assert X.shape == (S, H)
kvh = ["0", "7", "14", "21"]
Kc, Vc = {}, {}
t0 = time.time()
for i in range(28):
    enc("X", X, PF_P)
    dirs = {n: (PF_P if n == "X" else (STATIC if n in ("MASK", "POS") else os.path.join(CACHE, f"layer{i}"))) for n in PFM["inputs"]}
    run(os.path.join(PF, "kv_prefill"), PFM, dirs, PF_P)
    X = rd(PF_P, "OUT", (S, H))
    for g, h in enumerate(kvh):
        Kc[(i, g)] = np.ascontiguousarray(rd(PF_P, f"K{h}", (S, 128)).T)
        Vc[(i, g)] = np.ascontiguousarray(rd(PF_P, f"V{h}", (S, 128)).T)
print(f"prefill {time.time()-t0:.1f}s", flush=True)

# first generated token y5 from the S=5 head
enc("X", X, HEADP)
run(os.path.join(H5, "qwen_head_t2"), H5M, {n: HEADP for n in H5M["inputs"]}, HEADP)
y5 = int(rd(HEADP, "LOGITS", (S, 152064))[4].argmax())
tokens = [y5]
for step in range(N_NEW - 1):
    tstep = time.time()
    T = S + step
    dec = f"/tmp/opencode/build_kv_dec{T}"
    dcm = json.load(open(f"{dec}/kv_dec{T}.manifest.json"))
    X = EMB[tokens[-1]].reshape(1, H)
    for i in range(28):
        tlay = time.time()
        enc("X", X, DC_P)
        for g in range(4):
            enc(f"KC{g}", Kc[(i, g)], DC_P); enc(f"VC{g}", Vc[(i, g)], DC_P)
        np.array([T], dtype=np.int64).tofile(os.path.join(DC_P, "POS.bin"))
        dirs = {n: (os.path.join(CACHE, f"layer{i}") if n in WEIGHTS else DC_P) for n in dcm["inputs"]}
        run(os.path.join(dec, f"kv_dec{T}"), dcm, dirs, DC_P)
        X = rd(DC_P, "OUT", (1, H))
        for g in range(4):
            Kc[(i, g)] = rd(DC_P, f"KC{g}N", (128, T + 1))
            Vc[(i, g)] = rd(DC_P, f"VC{g}N", (128, T + 1))
        if _a.trace:
            print(f"    L{i:02d} {time.time()-tlay:.2f}s", flush=True)
    enc("X", X, H1P)
    run(os.path.join(H1, "head_s1"), H1M, {n: (H1P if n == "X" else HEADP) for n in H1M["inputs"]}, H1P)
    tokens.append(int(rd(H1P, "LOGITS", (1, 152064))[0].argmax()))
    print(f"generated step {step+1}: {tokens[-1]} ({time.time()-tstep:.1f}s)", flush=True)

from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)
hf = json.load(open(_a.hf))["generated"][S:]
print("\nT2 tokens:", tokens)
print("HF tokens:", hf)
print("match:", tokens == hf)
print("T2 text:", repr(tok.decode(tokens)))
print("HF text:", repr(tok.decode(hf)))
json.dump(dict(prompt=PID, t2=tokens, hf=hf, match=tokens == hf,
               horizon=len(tokens), elapsed_s=round(time.time() - t0, 1)),
          open(_a.out, "w"), indent=1)
