#!/usr/bin/env python3
"""Batched exact KV generation: attention per sequence + MLP batched.

The MLP is 87.4% of the layer weights, so loading/unpacking it once for the
batch is the throughput lever. Attention weights (12.6%) are still loaded per
sequence. Every sequence is gated independently against its HF reference.
"""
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
CACHE = "/tmp/opencode/qwen_cache"
STATIC = os.path.join(CACHE, "static")
HEADP = os.path.join(CACHE, "head")
PF = "/tmp/opencode/build_kv_prefill"
H5 = "/tmp/opencode/build_qwen_head"
H1 = "/tmp/opencode/build_head_s1"
MLP = "/tmp/opencode/build_mlp_b4"
KV = "/tmp/opencode/kv"
PF_P = os.path.join(KV, "pf")
ATT_P = os.path.join(KV, "att")
MLP_P = os.path.join(KV, "mlp")
H1_P = os.path.join(KV, "head1")
for d in (PF_P, ATT_P, MLP_P, H1_P):
    os.makedirs(d, exist_ok=True)

PHI = (1 + 5 ** 0.5) / 2
BIAS, K, MB, NLVL = 32768, 512, 30, 65536
S, H, V, DH = 5, 3584, 152064, 128
KVH = ["0", "7", "14", "21"]
WEIGHTS = {"WQ", "BQ", "WK", "BK", "WV", "BV", "WO", "WGATE", "WUP", "WDOWN",
           "LN1", "LN2"}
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


def mlp_batch(i, res_list, n2_list):
    d = MLP_P
    for name, lst in (("N2", n2_list), ("RES", res_list)):
        for p in ("s", "e", "m", "z"):
            np.concatenate([x[p] for x in lst], 0).tofile(
                os.path.join(d, f"{name}.{p}.bin"))
    dirs = {n: (os.path.join(CACHE, f"layer{i}") if n in WEIGHTS else d)
            for n in MLPM["inputs"]}
    run(os.path.join(MLP, "mlp_b4"), MLPM, dirs, d)
    return dec(d, "OUT", (4, H))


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--prompts", default="p1,p2,p3,p4")
    ap.add_argument("--out", default="/tmp/opencode/kv_batch.json")
    a = ap.parse_args()
    pids = [p for p in a.prompts.split(",") if p]
    assert len(pids) == 4, "mlp_b4 expects exactly 4 prompts"

    t_all = time.time()
    states = {}
    for pid in pids:
        Xfull, Kc, Vc = prefill(pid)
        tok0 = head_first(Xfull)
        states[pid] = dict(Xfull=Xfull, x=EMB[tok0].reshape(1, H), Kc=Kc, Vc=Vc,
                           tokens=[tok0])
    print(f"prefill all: {time.time()-t_all:.1f}s; first tokens "
          f"{ {p: states[p]['tokens'][0] for p in pids} }", flush=True)

    for step in range(a.n - 1):
        T = S + step
        tstep = time.time()
        for i in range(28):
            res_list, n2_list = [], []
            for b, pid in enumerate(pids):
                st = states[pid]
                res, n2 = attention(i, T, st["x"], st["Kc"], st["Vc"])
                res_list.append(res); n2_list.append(n2)
            outs = mlp_batch(i, res_list, n2_list)
            for b, pid in enumerate(pids):
                states[pid]["x"] = outs[b:b + 1]
        for pid in pids:
            states[pid]["tokens"].append(head_one(states[pid]["x"]))
            # next decode input is the embedding of the token just generated
            states[pid]["x"] = EMB[states[pid]["tokens"][-1]].reshape(1, H)
        print(f"step {step+1}: {time.time()-tstep:.1f}s  "
              f"{ {p: states[p]['tokens'][-1] for p in pids} }", flush=True)

    res = {}
    all_ok = True
    for pid in pids:
        hf = json.load(open(f"/tmp/opencode/hf_greedy_{pid}.json"))["generated"][S:]
        got = states[pid]["tokens"]
        ok = got == hf
        all_ok = all_ok and ok
        res[pid] = dict(t2=got, hf=hf, match=ok,
                        first_div=next((i for i, (x, y) in enumerate(zip(got, hf)) if x != y), None))
        print(f"{pid}: match={ok} first_div={res[pid]['first_div']} "
              f"t2={got} hf={hf}", flush=True)
    man = dict(job="batched-attn-mlp", state="done",
               verdict="pass" if all_ok else "fail", batch=pids,
               horizon=a.n, prompts=res,
               elapsed_s=round(time.time() - t_all, 1))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(man, open(a.out, "w"), indent=1)
    print("VERDICT", man["verdict"], "wrote", a.out, flush=True)


if __name__ == "__main__":
    main()
