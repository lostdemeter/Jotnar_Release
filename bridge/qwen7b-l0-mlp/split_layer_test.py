#!/usr/bin/env python3
"""One-layer equivalence test for the attention-only + batched-MLP split.

Builds a T=5 decode input set from the last prefill, runs the full layer and the
split, and compares OUT and the KV outputs. B copies of the same input are used
so the MLP batch is exercised; every row must equal the full-layer row.
"""
import json
import os
import subprocess
import time

import numpy as np

PHI = (1 + 5 ** 0.5) / 2
BIAS, K, MB, NLVL = 32768, 512, 30, 65536
S, H, DH = 5, 3584, 128
KVH = ["0", "7", "14", "21"]
CACHE = "/tmp/opencode/qwen_cache/layer0"
PF_P = "/tmp/opencode/kv/pf"
TEST = "/tmp/opencode/split_test"
B = 4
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


def tile_raw(src, name, b, d):
    for p in ("s", "e", "m", "z"):
        arr = np.fromfile(os.path.join(src, f"out_{name}.{p}.bin"),
                          {"s": np.int8, "e": np.int32, "m": np.int32, "z": np.uint8}[p])
        np.tile(arr, b).tofile(os.path.join(d, f"{name}.{p}.bin"))


def main():
    os.makedirs(TEST, exist_ok=True)
    for d in ("full", "attn", "mlp"):
        os.makedirs(os.path.join(TEST, d), exist_ok=True)

    # T=5 decode inputs from the last prefill: X = last OUT row, KV = prefill K/V
    OUTpf = dec(PF_P, "OUT", (S, H))
    enc("X", OUTpf[4:5], TEST)
    for g, h in enumerate(KVH):
        Kc = dec(PF_P, f"K{h}", (S, DH)).T   # [128,5]
        Vc = dec(PF_P, f"V{h}", (S, DH)).T
        enc(f"KC{g}", Kc, TEST); enc(f"VC{g}", Vc, TEST)
    np.array([S], dtype=np.int64).tofile(os.path.join(TEST, "POS.bin"))

    full_man = json.load(open("/tmp/opencode/build_kv_dec5/kv_dec5.manifest.json"))
    attn_man = json.load(open("/tmp/opencode/build_attn_t5/attn_t5.manifest.json"))
    mlp_man = json.load(open("/tmp/opencode/build_mlp_b4/mlp_b4.manifest.json"))

    td = {n: (CACHE if n in WEIGHTS else TEST) for n in full_man["inputs"]}
    tf = run("/tmp/opencode/build_kv_dec5/kv_dec5", full_man, td, os.path.join(TEST, "full"))
    ta = run("/tmp/opencode/build_attn_t5/attn_t5", attn_man, td, os.path.join(TEST, "attn"))
    tile_raw(os.path.join(TEST, "attn"), "N2", B, os.path.join(TEST, "mlp"))
    tile_raw(os.path.join(TEST, "attn"), "RES", B, os.path.join(TEST, "mlp"))
    md = {n: (CACHE if n in WEIGHTS else os.path.join(TEST, "mlp")) for n in mlp_man["inputs"]}
    tm = run("/tmp/opencode/build_mlp_b4/mlp_b4", mlp_man, md, os.path.join(TEST, "mlp"))

    out_full = dec(os.path.join(TEST, "full"), "OUT", (1, H))[0]
    out_batch = dec(os.path.join(TEST, "mlp"), "OUT", (B, H))
    rows = []
    for b in range(B):
        d = np.abs(out_batch[b] - out_full)
        rows.append(dict(row=b, max_abs=float(d.max()),
                         rel=float(d.max() / (np.abs(out_full).max() + 1e-30))))
    # KV outputs must match exactly in value
    kv = {}
    for name in attn_man["outputs"]:
        if not name.startswith(("KC", "VC")):
            continue
        a = dec(os.path.join(TEST, "attn"), name, (DH, S + 1))
        f = dec(os.path.join(TEST, "full"), name, (DH, S + 1))
        kv[name] = float(np.abs(a - f).max())
    print(f"full={tf:.2f}s attn={ta:.2f}s mlp_b{B}={tm:.2f}s")
    print("OUT rows:", rows)
    print("KV max_abs:", kv)
    ok = all(r["max_abs"] == 0.0 for r in rows) and all(v == 0.0 for v in kv.values())
    print("SPLIT_EXACT", ok)


if __name__ == "__main__":
    main()
