#!/usr/bin/env python3
"""Batched exact KV generation: attention per sequence + MLP batched.

The MLP is 87.4% of the layer weights, so loading/unpacking it once for the
batch is the throughput lever. Attention weights (12.6%) are still loaded per
sequence. Every sequence is gated independently against its HF reference.
"""
import argparse
import json
import os
import shutil
import subprocess
import time

import numpy as np
from safetensors import safe_open

SNAP = os.path.expanduser(
    "~/.cache/huggingface/hub/models--Qwen--Qwen2-7B-Instruct/snapshots/"
    "f2826a00ceef68f0f2b946d945ecc0477ce4450c"
)
CACHE = "/tmp/opencode/qwen_cache"
STATIC = os.path.join(CACHE, "static")
HEADP = os.path.join(CACHE, "head")
PF = "/tmp/opencode/build_kv_prefill"
H5 = "/tmp/opencode/build_qwen_head"
H1 = "/tmp/opencode/build_head_s1"
MLP = "/tmp/opencode/build_mlp_b4"
HB = "/tmp/opencode/build_head_b4"
PCACHE = "/tmp/opencode/batch_prefill"
KV = "/tmp/opencode/kv"
PF_P = os.path.join(KV, "pf")
PF_ATT_P = os.path.join(KV, "pf_att")
PF_MLP_P = os.path.join(KV, "pf_mlp")
ATT_P = os.path.join(KV, "att")
MLP_P = os.path.join(KV, "mlp")
H1_P = os.path.join(KV, "head1")
HB_P = os.path.join(KV, "headb")
BMM_P = os.path.join(KV, "bmm")
RAM_DIR = "/dev/shm/qwen_mlp"
RAM_MLP = None
MLP_NAMES = ("WGATE", "WUP", "WDOWN")
ATTN_TMPFS = "/dev/shm/qwen_attn"
HEAD_TMPFS = "/dev/shm/qwen_head"
ATTN_NAMES = ("WQ", "BQ", "WK", "BK", "WV", "BV", "WO", "LN1", "LN2")
TMPFS_ATTN = False
BATCH = 4
for d in (PF_P, PF_ATT_P, PF_MLP_P, ATT_P, MLP_P, H1_P, HB_P, BMM_P):
    os.makedirs(d, exist_ok=True)

PHI = (1 + 5 ** 0.5) / 2
BIAS, K, MB, NLVL = 32768, 512, 30, 65536
S, H, V, DH = 5, 3584, 152064, 128
KVH = ["0", "7", "14", "21"]
WEIGHTS = {"WQ", "BQ", "WK", "BK", "WV", "BV", "WO", "WGATE", "WUP", "WDOWN",
           "LN1", "LN2"}
BIASES = {"BQ", "BK", "BV"}
BIAS_CACHE = "/tmp/opencode/qwen_cache_b4bias"
PROMPTS = {
    "p1": "The capital of France is",
    "p2": "The capital of Japan is",
    "p3": "The capital of Italy is",
    "p4": "The opposite of hot is",
}
PFM = json.load(open(os.path.join(PF, "kv_prefill.manifest.json")))
H5M = json.load(open(os.path.join(H5, "qwen_head_t2.manifest.json")))
H1M = json.load(open(os.path.join(H1, "head_s1.manifest.json")))
MLPM = json.load(open(os.path.join(MLP, "mlp_b4.manifest.json")))
HBM = json.load(open(os.path.join(HB, "head_b4.manifest.json")))
WMAP = json.load(open("/tmp/opencode/qwen_full/weight_map.json"))
with safe_open(os.path.join(SNAP, WMAP["model.embed_tokens.weight"]), framework="pt") as _f:
    EMB = _f.get_tensor("model.embed_tokens.weight").float().numpy()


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


def argv_for(exe, man, dirs, out):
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
    return argv


def run(exe, man, dirs, out):
    r = subprocess.run(argv_for(exe, man, dirs, out), capture_output=True)
    if r.returncode != 0:
        raise RuntimeError(f"{exe} rc={r.returncode}: {r.stderr[:300]}")


def prefill(pid):
    X = np.load(f"/tmp/opencode/prompts/{pid}/X.npy")
    assert X.shape == (S, H)
    Kc, Vc = {}, {}
    t0 = time.time()
    for i in range(28):
        enc("X", X, PF_P)
        dirs = {n: (PF_P if n == "X" else (STATIC if n in ("MASK", "POS")
                else os.path.join(CACHE, f"layer{i}"))) for n in PFM["inputs"]}
        run(os.path.join(PF, "kv_prefill"), PFM, dirs, PF_P)
        X = dec(PF_P, "OUT", (S, H))
        for g, h in enumerate(KVH):
            Kc[(i, g)] = np.ascontiguousarray(dec(PF_P, f"K{h}", (S, DH)).T)
            Vc[(i, g)] = np.ascontiguousarray(dec(PF_P, f"V{h}", (S, DH)).T)
    print(f"  prefill {pid}: {time.time()-t0:.1f}s", flush=True)
    return X, Kc, Vc


def prefill_batch(slots, prompt_ids):
    """Prefill all prompts together: attention per sequence + MLP over B*S rows."""
    B = len(slots)
    rows = B * S
    man_att = json.load(open("/tmp/opencode/build_prefill_attn/prefill_attn.manifest.json"))
    exe_att = "/tmp/opencode/build_prefill_attn/prefill_attn"
    mlp_dir = f"/tmp/opencode/build_mlp_b{rows}"
    man_mlp = json.load(open(os.path.join(mlp_dir, f"mlp_b{rows}.manifest.json")))
    exe_mlp = os.path.join(mlp_dir, f"mlp_b{rows}")
    X = [np.load(f"/tmp/opencode/prompts/{pid}/X.npy") for pid in prompt_ids]
    Kc = {slot: {} for slot in slots}
    Vc = {slot: {} for slot in slots}
    dtypes = {"s": np.int8, "e": np.int32, "m": np.int32, "z": np.uint8}
    t0 = time.time()
    for i in range(28):
        res_list, n2_list = [], []
        for b in range(B):
            enc("X", X[b], PF_ATT_P)
            dirs = {n: (os.path.join(CACHE, f"layer{i}") if n in WEIGHTS
                        else (STATIC if n in ("MASK", "POS") else PF_ATT_P))
                    for n in man_att["inputs"]}
            run(exe_att, man_att, dirs, PF_ATT_P)
            res_list.append({p: np.fromfile(os.path.join(PF_ATT_P, f"out_RES.{p}.bin"),
                                            dtypes[p]) for p in ("s", "e", "m", "z")})
            n2_list.append({p: np.fromfile(os.path.join(PF_ATT_P, f"out_N2.{p}.bin"),
                                           dtypes[p]) for p in ("s", "e", "m", "z")})
            for g, h in enumerate(KVH):
                Kc[slots[b]][(i, g)] = dec(PF_ATT_P, f"K{h}", (S, DH)).T
                Vc[slots[b]][(i, g)] = dec(PF_ATT_P, f"V{h}", (S, DH)).T
        for name, lst in (("N2", n2_list), ("RES", res_list)):
            for p in ("s", "e", "m", "z"):
                np.concatenate([x[p] for x in lst], 0).tofile(
                    os.path.join(PF_MLP_P, f"{name}.{p}.bin"))
        dirs = {n: (os.path.join(CACHE, f"layer{i}") if n in WEIGHTS else PF_MLP_P)
                for n in man_mlp["inputs"]}
        run(exe_mlp, man_mlp, dirs, PF_MLP_P)
        out = dec(PF_MLP_P, "OUT", (rows, H))
        X = [out[b * S:(b + 1) * S] for b in range(B)]
        if i % 4 == 3:
            print(f"  prefill-split {i+1}/28 ({time.time()-t0:.1f}s)", flush=True)
    print(f"prefill-split all in {time.time()-t0:.1f}s", flush=True)
    return X, Kc, Vc


def save_prefill(pid, Xfull, Kc, Vc, tok0):
    os.makedirs(PCACHE, exist_ok=True)
    d = {"Xfull": Xfull, "tok0": np.int64(tok0)}
    for (i, g), v in Kc.items():
        d[f"K_{i}_{g}"] = v
    for (i, g), v in Vc.items():
        d[f"V_{i}_{g}"] = v
    np.savez(os.path.join(PCACHE, f"{pid}.npz"), **d)


def load_prefill(pid):
    z = np.load(os.path.join(PCACHE, f"{pid}.npz"))
    Kc = {(i, g): z[f"K_{i}_{g}"] for i in range(28) for g in range(4)}
    Vc = {(i, g): z[f"V_{i}_{g}"] for i in range(28) for g in range(4)}
    return z["Xfull"], Kc, Vc, int(z["tok0"])


def attention(i, T, x, kc, vc):
    d = ATT_P
    enc("X", x, d)
    for g in range(4):
        enc(f"KC{g}", kc[(i, g)], d)
        enc(f"VC{g}", vc[(i, g)], d)
    np.array([T], dtype=np.int64).tofile(os.path.join(d, "POS.bin"))
    man = json.load(open(f"/tmp/opencode/build_attn_t{T}/attn_t{T}.manifest.json"))
    dirs = {n: (os.path.join(CACHE, f"layer{i}") if n in WEIGHTS else d)
            for n in man["inputs"]}
    run(f"/tmp/opencode/build_attn_t{T}/attn_t{T}", man, dirs, d)
    raw = {}
    dtypes = {"s": np.int8, "e": np.int32, "m": np.int32, "z": np.uint8}
    for name in ("RES", "N2"):
        raw[name] = {p: np.fromfile(os.path.join(d, f"out_{name}.{p}.bin"), dtypes[p])
                     for p in ("s", "e", "m", "z")}
    for g in range(4):
        kc[(i, g)] = dec(d, f"KC{g}N", (DH, T + 1))
        vc[(i, g)] = dec(d, f"VC{g}N", (DH, T + 1))
    return raw["RES"], raw["N2"]


def attention_parallel(i, T, pids, states):
    """Run the per-sequence attention binaries concurrently, 8 threads each."""
    base = f"/tmp/opencode/build_attn_t{T}_p"
    exe = os.path.join(base, f"attn_t{T}_p")
    man = json.load(open(os.path.join(base, f"attn_t{T}_p.manifest.json")))
    dtypes = {"s": np.int8, "e": np.int32, "m": np.int32, "z": np.uint8}
    procs, dirs_list = [], []
    for b, pid in enumerate(pids):
        d = os.path.join(ATT_P, f"p{b}")
        os.makedirs(d, exist_ok=True)
        st = states[pid]
        enc("X", st["x"], d)
        for g in range(4):
            enc(f"KC{g}", st["Kc"][(i, g)], d)
            enc(f"VC{g}", st["Vc"][(i, g)], d)
        np.array([T], dtype=np.int64).tofile(os.path.join(d, "POS.bin"))
        wsrc = (os.path.join(ATTN_TMPFS, f"layer{i}") if TMPFS_ATTN
                else os.path.join(CACHE, f"layer{i}"))
        dirs = {n: (os.path.join(BIAS_CACHE, f"layer{i}") if n in BIASES
                    else (wsrc if n in WEIGHTS else d))
                for n in man["inputs"]}
        procs.append(subprocess.Popen(argv_for(exe, man, dirs, d),
                                      stdout=subprocess.PIPE, stderr=subprocess.PIPE))
        dirs_list.append(d)
    for pr in procs:
        _o, err = pr.communicate()
        if pr.returncode != 0:
            raise RuntimeError(f"attn rc={pr.returncode}: {err[:300]}")
    res_list, n2_list = [], []
    for b, pid in enumerate(pids):
        d = dirs_list[b]
        res_list.append({p: np.fromfile(os.path.join(d, f"out_RES.{p}.bin"), dtypes[p])
                         for p in ("s", "e", "m", "z")})
        n2_list.append({p: np.fromfile(os.path.join(d, f"out_N2.{p}.bin"), dtypes[p])
                        for p in ("s", "e", "m", "z")})
        for g in range(4):
            states[pid]["Kc"][(i, g)] = dec(d, f"KC{g}N", (DH, T + 1))
            states[pid]["Vc"][(i, g)] = dec(d, f"VC{g}N", (DH, T + 1))
    return res_list, n2_list


def attention_bmm(i, T, pids, states):
    """One BATCH_MATMUL attention for the whole batch."""
    d = BMM_P
    base = f"/tmp/opencode/build_attn_bmm_t{T}_b{BATCH}"
    exe = os.path.join(base, f"attn_bmm_t{T}_b{BATCH}")
    man = json.load(open(os.path.join(base, f"attn_bmm_t{T}_b{BATCH}.manifest.json")))
    B = len(pids)
    enc("X", np.concatenate([states[p]["x"] for p in pids], 0), d)
    for g in range(4):
        enc(f"KC{g}", np.concatenate([states[p]["Kc"][(i, g)] for p in pids], 0), d)
        enc(f"VC{g}", np.concatenate([states[p]["Vc"][(i, g)] for p in pids], 0), d)
    np.full(B, T, dtype=np.int64).tofile(os.path.join(d, "POS.bin"))
    wsrc = (os.path.join(ATTN_TMPFS, f"layer{i}") if TMPFS_ATTN
            else os.path.join(CACHE, f"layer{i}"))
    dirs = {n: (os.path.join(BIAS_CACHE, f"layer{i}") if n in BIASES
                else (wsrc if n in WEIGHTS else d))
            for n in man["inputs"]}
    run(exe, man, dirs, d)
    dtypes = {"s": np.int8, "e": np.int32, "m": np.int32, "z": np.uint8}
    res = {p: np.fromfile(os.path.join(d, f"out_RES.{p}.bin"), dtypes[p])
           for p in ("s", "e", "m", "z")}
    n2 = {p: np.fromfile(os.path.join(d, f"out_N2.{p}.bin"), dtypes[p])
          for p in ("s", "e", "m", "z")}
    for g in range(4):
        kk = dec(d, f"KC{g}N", (B * DH, T + 1)).reshape(B, DH, T + 1)
        vv = dec(d, f"VC{g}N", (B * DH, T + 1)).reshape(B, DH, T + 1)
        for b, pid in enumerate(pids):
            states[pid]["Kc"][(i, g)] = kk[b].copy()
            states[pid]["Vc"][(i, g)] = vv[b].copy()
    res_list = [{p: res[p][b * H:(b + 1) * H] for p in res} for b in range(B)]
    n2_list = [{p: n2[p][b * H:(b + 1) * H] for p in n2} for b in range(B)]
    return res_list, n2_list


def preload_tmpfs():
    """Copy attention and head weights to tmpfs so the resident MLP does not
    evict them from page cache."""
    global TMPFS_ATTN
    t0 = time.time()
    os.makedirs(ATTN_TMPFS, exist_ok=True)
    os.makedirs(HEAD_TMPFS, exist_ok=True)
    for i in range(28):
        dst = os.path.join(ATTN_TMPFS, f"layer{i}")
        os.makedirs(dst, exist_ok=True)
        for n in ATTN_NAMES:
            for p in ("s", "e", "m", "z"):
                shutil.copyfile(os.path.join(CACHE, f"layer{i}", f"{n}.{p}.bin"),
                                os.path.join(dst, f"{n}.{p}.bin"))
        if i % 4 == 3:
            print(f"  tmpfs-attn {i+1}/28 ({time.time()-t0:.1f}s)", flush=True)
    for n in ("R", "HEAD"):
        for p in ("s", "e", "m", "z"):
            shutil.copyfile(os.path.join(HEADP, f"{n}.{p}.bin"),
                            os.path.join(HEAD_TMPFS, f"{n}.{p}.bin"))
    TMPFS_ATTN = True
    print(f"tmpfs weights ready in {time.time()-t0:.1f}s", flush=True)


def load_mlp_ram():
    """Read the 28 layers' packed MLP weights into process memory."""
    global RAM_MLP
    RAM_MLP = {}
    t0 = time.time()
    for i in range(28):
        row = {}
        for name in MLP_NAMES:
            row[name] = {p: open(os.path.join(CACHE, f"layer{i}", f"{name}.{p}.bin"), "rb").read()
                         for p in ("s", "e", "m", "z")}
        RAM_MLP[i] = row
        if i % 4 == 3:
            print(f"  ram-mlp {i+1}/28 ({time.time()-t0:.1f}s)", flush=True)
    print(f"ram-mlp loaded in {time.time()-t0:.1f}s", flush=True)


def mlp_batch(i, res_list, n2_list):
    d = MLP_P
    for name, lst in (("N2", n2_list), ("RES", res_list)):
        for p in ("s", "e", "m", "z"):
            np.concatenate([x[p] for x in lst], 0).tofile(
                os.path.join(d, f"{name}.{p}.bin"))
    if RAM_MLP is not None:
        wd = os.path.join(RAM_DIR, "current")
        os.makedirs(wd, exist_ok=True)
        for name in MLP_NAMES:
            for p in ("s", "e", "m", "z"):
                with open(os.path.join(wd, f"{name}.{p}.bin"), "wb") as f:
                    f.write(RAM_MLP[i][name][p])
        wsrc = wd
    else:
        wsrc = os.path.join(CACHE, f"layer{i}")
    dirs = {n: (wsrc if n in WEIGHTS else d) for n in MLPM["inputs"]}
    run(os.path.join(MLP, f"mlp_b{BATCH}"), MLPM, dirs, d)
    return dec(d, "OUT", (BATCH, H))


def head_first(Xfull):
    enc("X", Xfull, HEADP)
    run(os.path.join(H5, "qwen_head_t2"), H5M,
        {n: HEADP for n in H5M["inputs"]}, HEADP)
    return int(dec(HEADP, "LOGITS", (S, V))[4].argmax())


def head_one(x):
    enc("X", x, H1_P)
    run(os.path.join(H1, "head_s1"), H1M,
        {n: (H1_P if n == "X" else HEADP) for n in H1M["inputs"]}, H1_P)
    return int(dec(H1_P, "LOGITS", (1, V))[0].argmax())




def setup_batch(batch_size):
    global BATCH, MLP, HB, MLPM, HBM, BIAS_CACHE
    BATCH = batch_size
    MLP = f"/tmp/opencode/build_mlp_b{BATCH}"
    HB = f"/tmp/opencode/build_head_b{BATCH}"
    MLPM = json.load(open(os.path.join(MLP, f"mlp_b{BATCH}.manifest.json")))
    HBM = json.load(open(os.path.join(HB, f"head_b{BATCH}.manifest.json")))
    BIAS_CACHE = f"/tmp/opencode/qwen_cache_b{BATCH}bias"


def run_batch(prompt_ids, n=8, ref="full", out_path=None, trace=False,
              use_split=True, load_cache=True, quiet=False):
    assert len(prompt_ids) == BATCH, f"expected {BATCH} prompts, got {len(prompt_ids)}"
    slots = [f"s{i}" for i in range(BATCH)]
    t_all = time.time()
    states = {}
    if use_split:
        cached = (load_cache and all(
            os.path.exists(os.path.join(PCACHE, f"{pid}.npz"))
            for pid in set(prompt_ids)))
        if cached:
            for slot, pid in zip(slots, prompt_ids):
                Xfull, Kc, Vc, tok0 = load_prefill(pid)
                states[slot] = dict(Xfull=Xfull, x=EMB[tok0].reshape(1, H),
                                    Kc=Kc, Vc=Vc, tokens=[tok0], pid=pid)
        else:
            Xs, Kc_all, Vc_all = prefill_batch(slots, prompt_ids)
            for b, (slot, pid) in enumerate(zip(slots, prompt_ids)):
                tok0 = head_first(Xs[b])
                states[slot] = dict(Xfull=Xs[b], x=EMB[tok0].reshape(1, H),
                                    Kc=Kc_all[slot], Vc=Vc_all[slot],
                                    tokens=[tok0], pid=pid)
                save_prefill(pid, Xs[b], Kc_all[slot], Vc_all[slot], tok0)
    else:
        for slot, pid in zip(slots, prompt_ids):
            cache = os.path.join(PCACHE, f"{pid}.npz")
            if load_cache and os.path.exists(cache):
                Xfull, Kc, Vc, tok0 = load_prefill(pid)
            else:
                Xfull, Kc, Vc = prefill(pid)
                tok0 = head_first(Xfull)
                save_prefill(pid, Xfull, Kc, Vc, tok0)
            states[slot] = dict(Xfull=Xfull, x=EMB[tok0].reshape(1, H), Kc=Kc, Vc=Vc,
                                tokens=[tok0], pid=pid)
    if not quiet:
        print(f"prefill all: {time.time()-t_all:.1f}s; first tokens "
              f"{ {s: states[s]['tokens'][0] for s in slots} }", flush=True)

    for step in range(n - 1):
        T = S + step
        tstep = time.time()
        for i in range(28):
            ta = time.time()
            res_list, n2_list = attention_bmm(i, T, slots, states)
            ta = time.time() - ta
            tm = time.time()
            outs = mlp_batch(i, res_list, n2_list)
            tm = time.time() - tm
            if trace:
                print(f"    L{i:02d} attn={ta:.2f}s mlp={tm:.2f}s", flush=True)
            for b, slot in enumerate(slots):
                states[slot]["x"] = outs[b:b + 1]
        th = time.time()
        xb = np.concatenate([states[slot]["x"] for slot in slots], 0)
        enc("X", xb, HB_P)
        hsrc = HEAD_TMPFS if TMPFS_ATTN else HEADP
        run(os.path.join(HB, f"head_b{BATCH}"), HBM,
            {k: (HB_P if k == "X" else hsrc) for k in HBM["inputs"]}, HB_P)
        logits = dec(HB_P, "LOGITS", (BATCH, V))
        th = time.time() - th
        for b, slot in enumerate(slots):
            tok = int(logits[b].argmax())
            states[slot]["tokens"].append(tok)
            states[slot]["x"] = EMB[tok].reshape(1, H)
        if not quiet:
            print(f"step {step+1}: {time.time()-tstep:.1f}s head={th:.1f}s "
                  f"{ {s: states[s]['tokens'][-1] for s in slots} }", flush=True)

    res = {}
    all_ok = True
    for slot, pid in zip(slots, prompt_ids):
        ref_file = f"/tmp/opencode/hf_greedy{'_full' if ref == 'full' else ''}_{pid}.json"
        hf = json.load(open(ref_file))["generated"][S:]
        got = states[slot]["tokens"]
        hf_n = hf[:len(got)]
        ok = got == hf_n
        all_ok = all_ok and ok
        res[slot] = dict(prompt=pid, t2=got, hf=hf_n, match=ok,
                         first_div=next((i for i, (x, y) in enumerate(zip(got, hf_n)) if x != y), None))
        if not quiet:
            print(f"{slot}({pid}): match={ok} first_div={res[slot]['first_div']} "
                  f"t2={got} hf={hf_n}", flush=True)
    man = dict(job="batched-attn-mlp", lane="exact", state="done",
               verdict="pass" if all_ok else "fail",
               reference=("HF f32 full forward (use_cache=False)" if ref == "full"
                          else "HF f32 generate (KV cache)"),
               batch=prompt_ids, slots={s: states[s]["pid"] for s in slots},
               batch_size=BATCH, horizon=n, prompts=res,
               elapsed_s=round(time.time() - t_all, 1))
    if out_path:
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        json.dump(man, open(out_path, "w"), indent=1)
    return man


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--prompts", default="p1,p2,p3,p4")
    ap.add_argument("--out", default="/tmp/opencode/kv_batch.json")
    ap.add_argument("--load-prefill", action="store_true",
                    help="reuse saved prefill states")
    ap.add_argument("--parallel-attn", action="store_true")
    ap.add_argument("--bmm-attn", action="store_true")
    ap.add_argument("--trace", action="store_true")
    ap.add_argument("--ram-mlp", action="store_true")
    ap.add_argument("--tmpfs-attn", action="store_true")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--split-prefill", action="store_true")
    ap.add_argument("--ref", choices=["cached", "full"], default="cached")
    a = ap.parse_args()
    setup_batch(a.batch)
    if a.tmpfs_attn:
        preload_tmpfs()
    if a.ram_mlp:
        load_mlp_ram()
    prompt_ids = [p for p in a.prompts.split(",") if p]
    man = run_batch(prompt_ids, a.n, a.ref, a.out, trace=a.trace,
                    use_split=a.split_prefill, load_cache=a.load_prefill, quiet=False)
    print("VERDICT", man["verdict"], "wrote", a.out, flush=True)


if __name__ == "__main__":
    main()
