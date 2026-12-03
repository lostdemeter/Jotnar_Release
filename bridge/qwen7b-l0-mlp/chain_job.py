#!/usr/bin/env python3
"""28-layer Qwen2-7B T2 chain with an encode-once weight cache + live trace.

Cache key = sha256(layer listing) + m_bits. Weights and the static MASK/POS are
encoded once and reused across prompts/runs; only X changes per prompt.
"""
import argparse, hashlib, json, os, subprocess, threading, time
import numpy as np
from safetensors import safe_open

SNAP = os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen2-7B-Instruct/snapshots/f2826a00ceef68f0f2b946d945ecc0477ce4450c")
_ap = argparse.ArgumentParser()
_ap.add_argument("--data-dir", default="/tmp/opencode/qwen_full")
_ap.add_argument("--outdir", default="/tmp/opencode/jobs/chain")
_a = _ap.parse_args()
DIR = _a.data_dir
BASE = "/tmp/opencode/build_qwen_l0"; PL = os.path.join(BASE, "planes")
OUT = _a.outdir
CACHE = "/tmp/opencode/qwen_cache"; STATIC = os.path.join(CACHE, "static")
LISTING = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../demos/qwen2-7b/layer0-t2.asm")
os.makedirs(OUT, exist_ok=True); os.makedirs(PL, exist_ok=True)
PHI = (1 + 5 ** 0.5) / 2; BIAS = 32768; K = 512; MB = 30; NLVL = 65536
S, H, INTER, KVD, DH = 5, 3584, 18944, 512, 128
BOUND = 1.0e-2
CACHE_KEY = hashlib.sha256(open(LISTING, "rb").read()).hexdigest()[:16] + f"-m{MB}"
WEIGHTS = {"WQ", "BQ", "WK", "BK", "WV", "BV", "WO", "WGATE", "WUP", "WDOWN", "LN1", "LN2"}
STATIC_NAMES = {"MASK", "POS"}
MAN = json.load(open(os.path.join(BASE, "qwen_l0_t2.manifest.json")))
WMAP = json.load(open("/tmp/opencode/qwen_full/weight_map.json"))
STATUS = os.path.join(OUT, "status.json"); TRACE = os.path.join(OUT, "trace.jsonl")
shards = {}; WLOCK = threading.Lock()

def tensor(name):
    sh = WMAP[name]
    if sh not in shards:
        shards[sh] = safe_open(os.path.join(SNAP, sh), framework="pt")
    return shards[sh].get_tensor(name).float().numpy()

def write(path, obj):
    with WLOCK:
        tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
        with open(tmp, "w") as f: json.dump(obj, f, indent=1)
        os.replace(tmp, path)

def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()

def enc_to(name, vals, d):
    flat = np.asarray(vals, np.float64).reshape(-1); n = flat.size
    fs = [open(os.path.join(d, f"{name}.{p}.bin"), "wb") for p in ("s", "e", "m", "z")]
    CH = 8_000_000
    for st in range(0, n, CH):
        v = flat[st:st + CH]; a = np.abs(v); z = (a == 0).astype(np.uint8)
        e = np.clip(np.round(K * np.log(a + 1e-15) / np.log(PHI)).astype(np.int64) + BIAS, 0, NLVL - 1)
        base = PHI ** ((e - BIAS) / K)
        m = np.clip(np.round((a / base - 1.0) * (1 << MB)).astype(np.int64), -(1 << MB), (1 << MB) - 1)
        s = np.where(v >= 0, 1, -1).astype(np.int8); s[z != 0] = 1; e[z != 0] = BIAS; m[z != 0] = 0
        fs[0].write(s.tobytes()); fs[1].write(e.astype(np.uint16).tobytes())
        fs[2].write(m.astype(np.int32).tobytes()); fs[3].write(z.tobytes())
    for f in fs: f.close()

def dec(name, shape):
    s = np.fromfile(os.path.join(PL, f"out_{name}.s.bin"), np.int8)
    e = np.fromfile(os.path.join(PL, f"out_{name}.e.bin"), np.int32)
    m = np.fromfile(os.path.join(PL, f"out_{name}.m.bin"), np.int32)
    z = np.fromfile(os.path.join(PL, f"out_{name}.z.bin"), np.uint8)
    v = s.astype(np.float64) * PHI ** ((e.astype(np.int64) - BIAS) / K) * (1.0 + m.astype(np.float64) / (2 ** MB))
    return np.where(z != 0, 0.0, v).reshape(shape)

def static_dir():
    d = STATIC; marker = os.path.join(d, ".done")
    if os.path.exists(marker) and open(marker).read().strip() == CACHE_KEY:
        return d, 0.0
    os.makedirs(d, exist_ok=True); t0 = time.time()
    enc_to("MASK", np.where(np.triu(np.ones((S, S)), 1) > 0, -60.0, 0.0), d)
    np.arange(S, dtype=np.int64).tofile(os.path.join(d, "POS.bin"))
    open(marker, "w").write(CACHE_KEY)
    return d, time.time() - t0

def layer_dir(i):
    d = os.path.join(CACHE, f"layer{i}"); marker = os.path.join(d, ".done")
    if os.path.exists(marker) and open(marker).read().strip() == CACHE_KEY:
        return d, 0.0
    os.makedirs(d, exist_ok=True); t0 = time.time()
    p = f"model.layers.{i}."
    qw = tensor(p + "self_attn.q_proj.weight"); qb = tensor(p + "self_attn.q_proj.bias")
    kw = tensor(p + "self_attn.k_proj.weight"); kb = tensor(p + "self_attn.k_proj.bias")
    vw = tensor(p + "self_attn.v_proj.weight"); vb = tensor(p + "self_attn.v_proj.bias")
    ow = tensor(p + "self_attn.o_proj.weight")
    gw = tensor(p + "mlp.gate_proj.weight"); uw = tensor(p + "mlp.up_proj.weight"); dw = tensor(p + "mlp.down_proj.weight")
    ln1 = tensor(p + "input_layernorm.weight"); ln2 = tensor(p + "post_attention_layernorm.weight")
    enc_to("WQ", np.ascontiguousarray(qw.T)[:, PQ] * SCALE, d); enc_to("BQ", TILES(qb, H)[:, PQ] * SCALE, d)
    enc_to("WK", np.ascontiguousarray(kw.T)[:, PK], d); enc_to("BK", TILES(kb, KVD)[:, PK], d)
    enc_to("WV", np.ascontiguousarray(vw.T), d); enc_to("BV", TILES(vb, KVD), d)
    enc_to("WO", np.ascontiguousarray(ow.T), d)
    enc_to("WGATE", np.ascontiguousarray(gw.T), d); enc_to("WUP", np.ascontiguousarray(uw.T), d)
    enc_to("WDOWN", np.ascontiguousarray(dw.T), d)
    enc_to("LN1", ln1, d); enc_to("LN2", ln2, d)
    open(marker, "w").write(CACHE_KEY)
    return d, time.time() - t0

def run_layer(cd, sd):
    argv = [os.path.join(BASE, "qwen_l0_t2")]
    for name in MAN["inputs"]:
        if name == "POS": argv.append(os.path.join(sd, "POS.bin"))
        else:
            d = cd if name in WEIGHTS else (sd if name in STATIC_NAMES else PL)
            for p in ("s", "e", "m", "z"): argv.append(os.path.join(d, f"{name}.{p}.bin"))
    for p in ("s", "e", "m", "z"): argv.append(os.path.join(PL, f"out_OUT.{p}.bin"))
    r = subprocess.run(argv, capture_output=True)
    if r.returncode != 0: raise RuntimeError(f"layer rc={r.returncode}: {r.stderr[:200]}")

def perm(n):
    idx = np.empty(DH, int); idx[0::2] = np.arange(DH // 2); idx[1::2] = np.arange(DH // 2, DH)
    return np.concatenate([h * DH + idx for h in range(n)])
PQ, PK = perm(28), perm(4); SCALE = 1.0 / np.sqrt(DH); TILES = lambda b, w: np.tile(b, (S, 1))

X = np.load(os.path.join(DIR, "X.npy")); assert X.shape[0] == S
ref = np.load(os.path.join(DIR, "ref_hidden_f32.npy"))
ref_pre = np.load(os.path.join(DIR, "ref_pre_norm_f32.npy"))

st = {"job": "chain28", "state": "running", "layer": -1, "heartbeat_at": time.time(),
      "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "artifact_sha256": sha_file(os.path.join(BASE, "qwen_l0_t2"))}
write(STATUS, st)
stop = threading.Event()
def beat():
    while not stop.is_set():
        st["heartbeat_at"] = time.time(); write(STATUS, st); stop.wait(1.0)
th = threading.Thread(target=beat, daemon=True); th.start()

enc_to("X", X, PL)
sd, static_enc = static_dir()
open(TRACE, "w").close()
t_all = time.time(); final_sha = None; final_rel = None; cold = 0
for i in range(28):
    st.update(layer=i, phase="encode", heartbeat_at=time.time()); write(STATUS, st)
    cd, enc_s = layer_dir(i)
    if enc_s > 0: cold += 1
    st.update(phase="run", heartbeat_at=time.time()); write(STATUS, st)
    t0 = time.time(); run_layer(cd, sd); dt = time.time() - t0
    out = dec("OUT", (S, H)); target = ref[i + 1] if i < 27 else ref_pre
    rel = float(np.abs(out - target).max() / np.abs(target).max())
    if i == 27: final_rel = rel
    h = hashlib.sha256()
    for pp in ("s", "e", "m", "z"):
        with open(os.path.join(PL, f"out_OUT.{pp}.bin"), "rb") as f: h.update(f.read())
    final_sha = h.hexdigest()
    rec = {"layer": i, "output_sha256": final_sha, "rel_vs_f32": rel,
           "encode_s": round(enc_s, 2), "run_s": round(dt, 2), "cache_hit": enc_s == 0,
           "at": time.strftime("%H:%M:%S")}
    with open(TRACE, "a") as f: f.write(json.dumps(rec) + "\n")
    st.update(layer=i, last_hash=final_sha, last_rel=rel, heartbeat_at=time.time()); write(STATUS, st)
    if i < 27:
        for pp in ("s", "m", "z"):
            os.replace(os.path.join(PL, f"out_OUT.{pp}.bin"), os.path.join(PL, f"X.{pp}.bin"))
        e32 = np.fromfile(os.path.join(PL, "out_OUT.e.bin"), np.int32)
        e32.astype(np.uint16).tofile(os.path.join(PL, "X.e.bin"))
    else:
        for pp in ("s", "e", "m", "z"):
            os.replace(os.path.join(PL, f"out_OUT.{pp}.bin"), os.path.join(PL, f"X.{pp}.bin"))

stop.set(); th.join(timeout=2)
manifest = {"job": "chain28", "state": "done", "rc": 0, "artifact_sha256": st["artifact_sha256"],
            "exact": {"lane": "exact", "output_stream": "X(pre-norm)", "output_sha256": final_sha,
                      "deterministic": None, "trace": "trace.jsonl", "layers": 28},
            "acceptance": {"lane": "acceptance", "reference": "HF float32",
                           "final_pre_norm_rel": final_rel, "bound": BOUND,
                           "bound_source": "pre-registered for the 28-layer T2 chain", "verdict": "pass" if final_rel <= BOUND else "fail"},
            "cache": {"key": CACHE_KEY, "cold_layers": cold, "warm_layers": 28 - cold},
            "elapsed_s": round(time.time() - t_all, 1)}
manifest["verdict"] = manifest["acceptance"]["verdict"]
write(os.path.join(OUT, "manifest.json"), manifest)
st.update(state="done", verdict=manifest["verdict"]); write(STATUS, st)
print(f"chain28 done: final_sha={final_sha[:12]} pre_norm_rel={final_rel:.3e} cold={cold}/28 in {manifest['elapsed_s']}s", flush=True)
