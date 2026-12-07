#!/usr/bin/env python3
"""One-layer equivalence test for the BATCH_MATMUL attention.

Builds a T=5 decode input, repeats it B=4 times, and checks:
  batched attention RES/N2/KV == four per-sequence attention runs
  batched attention + batched MLP OUT == four full-layer runs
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
BIAS_CACHE = "/tmp/opencode/qwen_cache_b4bias/layer0"
PF_P = "/tmp/opencode/kv/pf"
TEST = "/tmp/opencode/bmm_test"
B = 4
WEIGHTS = {"WQ", "BQ", "WK", "BK", "WV", "BV", "WO", "WGATE", "WUP", "WDOWN",
           "LN1", "LN2"}
BIASES = {"BQ", "BK", "BV"}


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
    for d in ("seq", "bmm", "full", "mlp"):
        os.makedirs(os.path.join(TEST, d), exist_ok=True)

    # single T=5 decode input from the last prefill
    OUTpf = dec(PF_P, "OUT", (S, H))
    x = OUTpf[4:5]
    kc, vc = {}, {}
    for g, h in enumerate(KVH):
        kc[g] = dec(PF_P, f"K{h}", (S, DH)).T
        vc[g] = dec(PF_P, f"V{h}", (S, DH)).T
    # per-sequence reference inputs
    enc("X", x, os.path.join(TEST, "seq"))
    for g in range(4):
        enc(f"KC{g}", kc[g], os.path.join(TEST, "seq"))
        enc(f"VC{g}", vc[g], os.path.join(TEST, "seq"))
    np.array([S], dtype=np.int64).tofile(os.path.join(TEST, "seq", "POS.bin"))
    attn_man = json.load(open("/tmp/opencode/build_attn_t5/attn_t5.manifest.json"))
    td = {n: (CACHE if n in WEIGHTS else os.path.join(TEST, "seq")) for n in attn_man["inputs"]}
    ta = run("/tmp/opencode/build_attn_t5/attn_t5", attn_man, td, os.path.join(TEST, "seq"))
    seq_res = dec(os.path.join(TEST, "seq"), "RES", (1, H))[0]
    seq_n2 = dec(os.path.join(TEST, "seq"), "N2", (1, H))[0]
    seq_kv = {n: dec(os.path.join(TEST, "seq"), n, (DH, S + 1))
              for n in attn_man["outputs"] if n.startswith(("KC", "VC"))}

    # batched inputs
    enc("X", np.tile(x, (B, 1)), os.path.join(TEST, "bmm"))
    for g in range(4):
        enc(f"KC{g}", np.concatenate([kc[g]] * B, 0), os.path.join(TEST, "bmm"))
        enc(f"VC{g}", np.concatenate([vc[g]] * B, 0), os.path.join(TEST, "bmm"))
    np.full(B, S, dtype=np.int64).tofile(os.path.join(TEST, "bmm", "POS.bin"))
    bmm_man = json.load(open("/tmp/opencode/build_attn_bmm_t5_b4/attn_bmm_t5_b4.manifest.json"))
    bd = {n: (BIAS_CACHE if n in BIASES else (CACHE if n in WEIGHTS
              else os.path.join(TEST, "bmm"))) for n in bmm_man["inputs"]}
    tb = run("/tmp/opencode/build_attn_bmm_t5_b4/attn_bmm_t5_b4", bmm_man, bd,
             os.path.join(TEST, "bmm"))
    bmm_res = dec(os.path.join(TEST, "bmm"), "RES", (B, H))
    bmm_n2 = dec(os.path.join(TEST, "bmm"), "N2", (B, H))
    res_err = float(np.abs(bmm_res - np.tile(seq_res, (B, 1))).max())
    n2_err = float(np.abs(bmm_n2 - np.tile(seq_n2, (B, 1))).max())
    kv_err = {}
    for n in seq_kv:
        got = dec(os.path.join(TEST, "bmm"), n, (B * DH, S + 1))
        ref = np.concatenate([seq_kv[n]] * B, 0)
        kv_err[n] = float(np.abs(got - ref).max())

    # batched attention + batched MLP vs full layer (repeat the same row)
    raw = {}
    dtypes = {"s": np.int8, "e": np.int32, "m": np.int32, "z": np.uint8}
    for name in ("RES", "N2"):
        src = name.lower()
        for p in ("s", "e", "m", "z"):
            arr = np.fromfile(os.path.join(TEST, "bmm", f"out_{name}.{p}.bin"), dtypes[p])
            arr.tofile(os.path.join(TEST, "mlp", f"{name}.{p}.bin"))
    mlp_man = json.load(open("/tmp/opencode/build_mlp_b4/mlp_b4.manifest.json"))
    md = {n: (CACHE if n in WEIGHTS else os.path.join(TEST, "mlp")) for n in mlp_man["inputs"]}
    tm = run("/tmp/opencode/build_mlp_b4/mlp_b4", mlp_man, md, os.path.join(TEST, "mlp"))
    out_b = dec(os.path.join(TEST, "mlp"), "OUT", (B, H))
    full_man = json.load(open("/tmp/opencode/build_kv_dec5/kv_dec5.manifest.json"))
    fd = {n: (CACHE if n in WEIGHTS else os.path.join(TEST, "seq")) for n in full_man["inputs"]}
    tf = run("/tmp/opencode/build_kv_dec5/kv_dec5", full_man, fd, os.path.join(TEST, "full"))
    out_f = dec(os.path.join(TEST, "full"), "OUT", (1, H))[0]
    out_err = float(np.abs(out_b - np.tile(out_f, (B, 1))).max())

    print(f"attn_seq={ta:.2f}s attn_bmm={tb:.2f}s mlp_b{B}={tm:.2f}s full={tf:.2f}s")
    print(f"RES={res_err:.3e} N2={n2_err:.3e} OUT={out_err:.3e}")
    print("KV:", {k: f"{v:.3e}" for k, v in kv_err.items()})
    ok = (res_err == 0.0 and n2_err == 0.0 and out_err == 0.0
          and all(v == 0.0 for v in kv_err.values()))
    print("BMM_EXACT", ok)


if __name__ == "__main__":
    main()
