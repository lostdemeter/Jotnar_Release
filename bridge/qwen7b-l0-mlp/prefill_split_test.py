#!/usr/bin/env python3
"""One-layer equivalence test for the split prefill (attention + MLP)."""
import json
import os
import subprocess
import time

import numpy as np

PHI = (1 + 5 ** 0.5) / 2
BIAS, K, MB, NLVL = 32768, 512, 30, 65536
S, H, DH = 5, 3584, 128
CACHE = "/tmp/opencode/qwen_cache/layer0"
STATIC = "/tmp/opencode/qwen_cache/static"
TEST = "/tmp/opencode/prefill_split_test"
WEIGHTS = {"WQ", "BQ", "WK", "BK", "WV", "BV", "WO", "WGATE", "WUP", "WDOWN",
           "LN1", "LN2"}


def enc(name, vals, d):
    flat = np.asarray(vals, np.float64).reshape(-1)
    a = np.abs(flat); z = (a == 0).astype(np.uint8)
    e = np.clip(np.round(K * np.log(a + 1e-15) / np.log(PHI)).astype(np.int64) + BIAS, 0, NLVL - 1)
    base = PHI ** ((e - BIAS) / K)
    m = np.clip(np.round((a / base - 1.0) * (1 << MB)).astype(np.int64), -(1 << MB), (1 << MB) - 1)
    s = np.where(flat >= 0, 1, -1).astype(np.int8); s[z != 0] = 1; e[z != 0] = BIAS; m[z != 0] = 0
    s.tofile(os.path.join(d, f"{name}.s.bin"))
    e.astype(np.uint16).tofile(os.path.join(d, f"{name}.e.bin"))
    m.astype(np.int32).tofile(os.path.join(d, f"{name}.m.bin"))
    z.tofile(os.path.join(d, f"{name}.z.bin"))


def dec(d, name, shape):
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
    t0 = time.time()
    r = subprocess.run(argv, capture_output=True)
    dt = time.time() - t0
    if r.returncode != 0:
        raise RuntimeError(f"{exe} rc={r.returncode}: {r.stderr[:300]}")
    return dt


def main():
    os.makedirs(TEST, exist_ok=True)
    for d in ("full", "attn", "mlp"):
        os.makedirs(os.path.join(TEST, d), exist_ok=True)
    X = np.load("/tmp/opencode/prompts/p1/X.npy")
    enc("X", X, TEST)

    full_man = json.load(open("/tmp/opencode/build_kv_prefill/kv_prefill.manifest.json"))
    fd = {n: (CACHE if n in WEIGHTS else (STATIC if n in ("MASK", "POS") else TEST))
          for n in full_man["inputs"]}
    tf = run("/tmp/opencode/build_kv_prefill/kv_prefill", full_man, fd,
             os.path.join(TEST, "full"))

    att_man = json.load(open("/tmp/opencode/build_prefill_attn/prefill_attn.manifest.json"))
    ad = {n: (CACHE if n in WEIGHTS else (STATIC if n in ("MASK", "POS") else TEST))
          for n in att_man["inputs"]}
    ta = run("/tmp/opencode/build_prefill_attn/prefill_attn", att_man, ad,
             os.path.join(TEST, "attn"))
    for name in ("RES", "N2"):
        for p in ("s", "e", "m", "z"):
            os.replace(os.path.join(TEST, "attn", f"out_{name}.{p}.bin"),
                       os.path.join(TEST, "mlp", f"{name}.{p}.bin"))

    mlp_man = json.load(open("/tmp/opencode/build_mlp_b5/mlp_b5.manifest.json"))
    md = {n: (CACHE if n in WEIGHTS else os.path.join(TEST, "mlp"))
          for n in mlp_man["inputs"]}
    tm = run("/tmp/opencode/build_mlp_b5/mlp_b5", mlp_man, md,
             os.path.join(TEST, "mlp"))

    out_f = dec(os.path.join(TEST, "full"), "OUT", (S, H))
    out_s = dec(os.path.join(TEST, "mlp"), "OUT", (S, H))
    err = float(np.abs(out_s - out_f).max())
    kv = {}
    for n in ("K0", "K7", "K14", "K21", "V0", "V7", "V14", "V21"):
        a = dec(os.path.join(TEST, "attn"), n, (S, DH))
        f = dec(os.path.join(TEST, "full"), n, (S, DH))
        kv[n] = float(np.abs(a - f).max())
    print(f"full={tf:.2f}s attn={ta:.2f}s mlp_b5={tm:.2f}s")
    print(f"OUT max_abs={err:.3e}")
    print("KV:", {k: f"{v:.3e}" for k, v in kv.items()})
    print("PREFILL_SPLIT_EXACT", err == 0.0 and all(v == 0.0 for v in kv.values()))


if __name__ == "__main__":
    main()
