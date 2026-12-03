#!/usr/bin/env python3
"""Greedy decode over the compiled T2 sentence binary, checked against numpy.

Context 16 bytes, byte vocab 256. Each step runs sentence_t2 on the 16-byte
window and takes the argmax of the last position's logits.
"""
import json, math, subprocess, sys
from pathlib import Path
import numpy as np

ROOT = Path("/home/balrog/Documents/OpenCode/jotnar_staging")
sys.path.insert(0, str(ROOT / "scripts"))
import model_common as mc

BASE = Path("/tmp/opencode/build_sentence")
EXE = BASE / "sentence_t2"
MAN = json.load(open(BASE / "sentence_t2.manifest.json"))
PL = Path("/tmp/opencode/decode/planes"); PL.mkdir(parents=True, exist_ok=True)
PHI = (1 + 5 ** 0.5) / 2; BIAS = 32768; K = 512; MB = 24; NLVL = 65536

def encode(vals):
    s = []; e = []; m = []; z = []
    for v in np.asarray(vals, np.float64).reshape(-1):
        a = abs(float(v))
        if a == 0.0:
            s.append(1); e.append(BIAS); m.append(0); z.append(1); continue
        sign = 1 if v >= 0 else -1
        ev = int(math.floor(K * math.log(a + 1e-15) / math.log(PHI) + 0.5)) + BIAS
        ev = max(0, min(NLVL - 1, ev))
        base = PHI ** ((ev - BIAS) / K)
        mm = int(math.floor((a / base - 1.0) * (1 << MB) + 0.5))
        mm = max(-(1 << MB), min((1 << MB) - 1, mm))
        s.append(sign); e.append(ev); m.append(mm); z.append(0)
    return s, e, m, z

def wstream(name, vals, sub):
    s, e, m, z = encode(vals)
    s = np.asarray(s, np.int8); e = np.asarray(e, np.int32); m = np.asarray(m, np.int32); z = np.asarray(z, np.uint8)
    for suf, arr in (("s", s), ("e", e), ("m", m), ("z", z)):
        arr.tofile(str(PL / f"{sub}{name}.{suf}.bin"))

def read_logits():
    s = np.fromfile(PL / "out_LOGITS.s.bin", np.int8)
    e = np.fromfile(PL / "out_LOGITS.e.bin", np.int32)
    m = np.fromfile(PL / "out_LOGITS.m.bin", np.int32)
    z = np.fromfile(PL / "out_LOGITS.z.bin", np.uint8)
    v = s.astype(np.float64) * PHI ** ((e.astype(np.int64) - BIAS) / K) * (1.0 + m.astype(np.float64) / (2 ** MB))
    v = np.where(z != 0, 0.0, v)
    return v.reshape(16, 256)

def run_binary(x_window, cp):
    # X = embedding[window] + position_embedding
    emb = cp["tensors"]["embedding"][x_window].astype(np.float64)
    pos = cp["tensors"].get("position_embedding")
    X = emb + (pos[:16].astype(np.float64) if pos is not None else 0.0)
    wstream("X", X, "")
    argv = [str(EXE)]
    for name in MAN["inputs"]:
        for p in ("s", "e", "m", "z"):
            argv.append(str(PL / f"{name}.{p}.bin"))
    for p in ("s", "e", "m", "z"):
        argv.append(str(PL / f"out_LOGITS.{p}.bin"))
    r = subprocess.run(argv, capture_output=True)
    if r.returncode != 0:
        raise SystemExit(f"binary rc={r.returncode}: {r.stderr[:300]}")
    return read_logits()

cp = mc.load_checkpoint(ROOT / "demos/model-block/trained")
# write weights once
def wv(name):
    b = name[1]; rest = name[2:]
    key = {"WQ": "WQ", "WK": "WK", "WV": "WV", "WO": "WO", "W1": "W1", "WUP": "WUP", "W2": "W2", "R1": "R1", "R2": "R2"}[rest]
    return cp["tensors"][f"block{b}.{key}"]
for name in MAN["inputs"]:
    if name == "X":
        continue
    vals = cp["tensors"]["final_norm"] if name == "FN" else (cp["tensors"]["head"] if name == "HEAD" else wv(name))
    wstream(name, vals, "")

prompt = list(cp["tokens"])  # 16 bytes: "rity. GPU partit"
STEPS = 24
t2_out = []; ctx = list(prompt)
ref_out = []; rctx = list(prompt)
for step in range(STEPS):
    lg = run_binary(ctx, cp)
    nxt = int(np.argmax(lg[-1]))
    t2_out.append(nxt); ctx = (ctx + [nxt])[-16:]
    # numpy reference on the same window
    X = cp["tensors"]["embedding"][rctx].astype(np.float32)
    pos = cp["tensors"].get("position_embedding")
    if pos is not None:
        X = (X + pos[:16]).astype(np.float32)
    _, rlog, _ = mc.reference_from_x(cp, X)
    rn = int(np.argmax(rlog[-1]))
    ref_out.append(rn); rctx = (rctx + [rn])[-16:]

def show(bs):
    return bytes(bs).decode("latin-1")
print("prompt     :", repr(show(prompt)))
print("T2 decode  :", repr(show(t2_out)))
print("numpy ref  :", repr(show(ref_out)))
print("match      :", sum(a == b for a, b in zip(t2_out, ref_out)), "/", STEPS)
