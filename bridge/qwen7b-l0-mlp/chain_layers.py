#!/usr/bin/env python3
"""Chain all 28 Qwen2-7B layers through the T2 layer binary."""
import json, os, subprocess, time
import numpy as np
from safetensors import safe_open

SNAP = os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen2-7B-Instruct/snapshots/f2826a00ceef68f0f2b946d945ecc0477ce4450c")
DIR = "/tmp/opencode/qwen_full"; BASE = "/tmp/opencode/build_qwen_l0"; PL = os.path.join(BASE, "planes")
PHI = (1 + 5 ** 0.5) / 2; BIAS = 32768; K = 512; MB = 30; NLVL = 65536
S, H, INTER, KVD, DH = 5, 3584, 18944, 512, 128
os.makedirs(PL, exist_ok=True)
MAN = json.load(open(os.path.join(BASE, "qwen_l0_t2.manifest.json")))
WMAP = json.load(open(os.path.join(DIR, "weight_map.json")))
SNAP_DIR = SNAP
shards = {}
def tensor(name):
    sh = WMAP[name]
    if sh not in shards:
        shards[sh] = safe_open(os.path.join(SNAP_DIR, sh), framework="pt")
    return shards[sh].get_tensor(name).float().numpy()

def enc_to(name, vals):
    flat = np.asarray(vals, np.float64).reshape(-1)
    n = flat.size
    fs = open(os.path.join(PL, f"{name}.s.bin"), "wb"); fe = open(os.path.join(PL, f"{name}.e.bin"), "wb")
    fm = open(os.path.join(PL, f"{name}.m.bin"), "wb"); fz = open(os.path.join(PL, f"{name}.z.bin"), "wb")
    CH = 8_000_000
    for st in range(0, n, CH):
        v = flat[st:st + CH]; a = np.abs(v); z = (a == 0).astype(np.uint8)
        e = np.clip(np.round(K * np.log(a + 1e-15) / np.log(PHI)).astype(np.int64) + BIAS, 0, NLVL - 1)
        base = PHI ** ((e - BIAS) / K)
        m = np.clip(np.round((a / base - 1.0) * (1 << MB)).astype(np.int64), -(1 << MB), (1 << MB) - 1)
        s = np.where(v >= 0, 1, -1).astype(np.int8); s[z != 0] = 1; e[z != 0] = BIAS; m[z != 0] = 0
        fs.write(s.tobytes()); fe.write(e.astype(np.int32).tobytes()); fm.write(m.astype(np.int32).tobytes()); fz.write(z.tobytes())
    for f in (fs, fe, fm, fz): f.close()

def dec(name):
    s = np.fromfile(os.path.join(PL, f"out_{name}.s.bin"), np.int8)
    e = np.fromfile(os.path.join(PL, f"out_{name}.e.bin"), np.int32)
    m = np.fromfile(os.path.join(PL, f"out_{name}.m.bin"), np.int32)
    z = np.fromfile(os.path.join(PL, f"out_{name}.z.bin"), np.uint8)
    v = s.astype(np.float64) * PHI ** ((e.astype(np.int64) - BIAS) / K) * (1.0 + m.astype(np.float64) / (2 ** MB))
    return np.where(z != 0, 0.0, v).reshape(S, H)

def run_layer():
    argv = [os.path.join(BASE, "qwen_l0_t2")]
    for name in MAN["inputs"]:
        if name == "POS": argv.append(os.path.join(PL, "POS.bin"))
        else:
            for p in ("s", "e", "m", "z"): argv.append(os.path.join(PL, f"{name}.{p}.bin"))
    for p in ("s", "e", "m", "z"): argv.append(os.path.join(PL, f"out_OUT.{p}.bin"))
    r = subprocess.run(argv, capture_output=True)
    if r.returncode != 0: raise SystemExit(f"layer rc={r.returncode}: {r.stderr[:200]}")

def perm(n):
    idx = np.empty(DH, int); idx[0::2] = np.arange(DH // 2); idx[1::2] = np.arange(DH // 2, DH)
    return np.concatenate([h * DH + idx for h in range(n)])
PQ, PK = perm(28), perm(4); scale = 1.0 / np.sqrt(DH)
tiles = lambda b, w: np.tile(b, (S, 1))

X = np.load(os.path.join(DIR, "X.npy")); ref = np.load(os.path.join(DIR, "ref_hidden_f32.npy"))
enc_to("X", X)
enc_to("MASK", np.where(np.triu(np.ones((S, S)), 1) > 0, -60.0, 0.0))
np.arange(S, dtype=np.int64).tofile(os.path.join(PL, "POS.bin"))
print(f"refidden {ref.shape}; starting 28 layers", flush=True)
t_all = time.time()
for i in range(28):
    p = f"model.layers.{i}."
    qw = tensor(p + "self_attn.q_proj.weight"); qb = tensor(p + "self_attn.q_proj.bias")
    kw = tensor(p + "self_attn.k_proj.weight"); kb = tensor(p + "self_attn.k_proj.bias")
    vw = tensor(p + "self_attn.v_proj.weight"); vb = tensor(p + "self_attn.v_proj.bias")
    ow = tensor(p + "self_attn.o_proj.weight")
    gw = tensor(p + "mlp.gate_proj.weight"); uw = tensor(p + "mlp.up_proj.weight"); dw = tensor(p + "mlp.down_proj.weight")
    ln1 = tensor(p + "input_layernorm.weight"); ln2 = tensor(p + "post_attention_layernorm.weight")
    enc_to("WQ", np.ascontiguousarray(qw.T)[:, PQ] * scale); enc_to("BQ", tiles(qb, H)[:, PQ] * scale)
    enc_to("WK", np.ascontiguousarray(kw.T)[:, PK]); enc_to("BK", tiles(kb, KVD)[:, PK])
    enc_to("WV", np.ascontiguousarray(vw.T)); enc_to("BV", tiles(vb, KVD))
    enc_to("WO", np.ascontiguousarray(ow.T))
    enc_to("WGATE", np.ascontiguousarray(gw.T)); enc_to("WUP", np.ascontiguousarray(uw.T)); enc_to("WDOWN", np.ascontiguousarray(dw.T))
    enc_to("LN1", ln1); enc_to("LN2", ln2)
    t0 = time.time(); run_layer(); dt = time.time() - t0
    out = dec("OUT"); d = np.abs(out - ref[i + 1])
    print(f"layer {i:2d}  max_abs={d.max():.4e} rel={d.max()/np.abs(ref[i+1]).max():.2e}  {dt:.1f}s", flush=True)
    for pp in ("s", "e", "m", "z"):
        os.replace(os.path.join(PL, f"out_OUT.{pp}.bin"), os.path.join(PL, f"X.{pp}.bin"))
print(f"done in {(time.time()-t_all)/60:.1f} min", flush=True)
