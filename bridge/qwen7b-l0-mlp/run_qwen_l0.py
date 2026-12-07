#!/usr/bin/env python3
"""Run the Qwen2-7B layer-0 T2 binary on real weights; compare to HF."""
import json, os, subprocess, time
import numpy as np

DIR = "/tmp/opencode/qwen_layer0"
BASE = "/tmp/opencode/build_qwen_l0"
PL = os.path.join(BASE, "planes"); os.makedirs(PL, exist_ok=True)
PHI = (1 + 5 ** 0.5) / 2; BIAS = 32768; K = 512; MB = 30; NLVL = 65536
S, H, INTER, KVD = 5, 3584, 18944, 512
MAN = json.load(open(os.path.join(BASE, "qwen_l0_t2.manifest.json")))

def enc_write(name, vals):
    v = np.asarray(vals, np.float64).reshape(-1)
    a = np.abs(v)
    z = (a == 0).astype(np.uint8)
    e = np.clip(np.round(K * np.log(a + 1e-15) / np.log(PHI)).astype(np.int64) + BIAS, 0, NLVL - 1)
    base = PHI ** ((e - BIAS) / K)
    m = np.clip(np.round((a / base - 1.0) * (1 << MB)).astype(np.int64), -(1 << MB), (1 << MB) - 1)
    s = np.where(v >= 0, 1, -1).astype(np.int8)
    s[z != 0] = 1; e[z != 0] = BIAS; m[z != 0] = 0
    s.astype(np.int8).tofile(os.path.join(PL, f"{name}.s.bin"))
    e.astype(np.int32).tofile(os.path.join(PL, f"{name}.e.bin"))
    m.astype(np.int32).tofile(os.path.join(PL, f"{name}.m.bin"))
    z.astype(np.uint8).tofile(os.path.join(PL, f"{name}.z.bin"))
    del a, e, base, m, s, z

ld = lambda n: np.load(os.path.join(DIR, n + ".npy"))
rw = lambda n: np.ascontiguousarray(ld(n + ".w").T)
X = ld("X")
tiles = lambda b, w: np.tile(b, (S, 1))
# Qwen2 RoPE pairs (j, j+64) within each 128-wide head; the repo ROTARY pairs
# adjacent (2i, 2i+1). Interleave the halves of Q/K so adjacent ROTARY matches
# HF, and fold the 1/sqrt(dh) attention scale into Q.
DH = 128
def rope_perm(nheads):
    idx = np.empty(DH, dtype=int)
    idx[0::2] = np.arange(DH // 2)
    idx[1::2] = np.arange(DH // 2, DH)
    return np.concatenate([h * DH + idx for h in range(nheads)])
PQ, PK = rope_perm(28), rope_perm(4)
scale = 1.0 / np.sqrt(DH)
streams = {
    "X": X, "LN1": ld("ln1"), "LN2": ld("ln2"),
    "WQ": rw("q")[:, PQ] * scale, "BQ": tiles(ld("q.b"), H)[:, PQ] * scale,
    "WK": rw("k")[:, PK], "BK": tiles(ld("k.b"), KVD)[:, PK],
    "WV": rw("v"), "BV": tiles(ld("v.b"), KVD),
    "WO": rw("o"),
    "WGATE": rw("gate"), "WUP": rw("up"), "WDOWN": rw("down"),
    "MASK": np.where(np.triu(np.ones((S, S)), 1) > 0, -60.0, 0.0),
}
t0 = time.time()
for i, (name, vals) in enumerate(streams.items()):
    enc_write(name, vals)
    print(f"encoded {name} {tuple(vals.shape) if hasattr(vals,'shape') else ''} ({i+1}/{len(streams)})", flush=True)
np.arange(S, dtype=np.int64).tofile(os.path.join(PL, "POS.bin"))
print(f"encoding {time.time()-t0:.1f}s", flush=True)

argv = [os.path.join(BASE, "qwen_l0_t2")]
for name in MAN["inputs"]:
    if name == "POS":
        argv.append(os.path.join(PL, "POS.bin"))
    else:
        for p in ("s", "e", "m", "z"):
            argv.append(os.path.join(PL, f"{name}.{p}.bin"))
for p in ("s", "e", "m", "z"):
    argv.append(os.path.join(PL, f"out_OUT.{p}.bin"))
print("running layer binary ...", flush=True)
t0 = time.time()
r = subprocess.run(argv, capture_output=True)
print(f"rc={r.returncode} elapsed={time.time()-t0:.1f}s stderr={r.stderr[:200]!r}", flush=True)
if r.returncode != 0:
    raise SystemExit(1)

def rd(name):
    s = np.fromfile(os.path.join(PL, f"out_{name}.s.bin"), np.int8)
    e = np.fromfile(os.path.join(PL, f"out_{name}.e.bin"), np.int32)
    m = np.fromfile(os.path.join(PL, f"out_{name}.m.bin"), np.int32)
    z = np.fromfile(os.path.join(PL, f"out_{name}.z.bin"), np.uint8)
    v = s.astype(np.float64) * PHI ** ((e.astype(np.int64) - BIAS) / K) * (1.0 + m.astype(np.float64) / (2 ** MB))
    return np.where(z != 0, 0.0, v).reshape(S, H)
OUT = rd("OUT"); ref = ld("ref")
d = np.abs(OUT - ref)
print(f"OUT vs HF ref: max_abs={d.max():.6e} mean_abs={d.mean():.6e} rel={d.max()/np.abs(ref).max():.3e} ref_max={np.abs(ref).max():.4f}")
