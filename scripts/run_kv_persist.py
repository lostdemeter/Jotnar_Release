#!/usr/bin/env python3
"""Persistent-KV decode: host sends X/POS/LEN, process appends K/V on device."""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kv_common as kv

ROOT = kv.ROOT
IO = Path('/tmp/opencode/t2z_direct/decode_persist_io')
GEN = int(os.environ.get('KV_GEN', '128'))

token1, caches = kv.prefill()
kv.write_caches(IO, caches)
man = json.load(open(ROOT / 'runs/decode-persist/model.manifest.json'))
p = kv.start(ROOT / 'runs/decode-persist/model', man, IO)

ins = man['serve']['inputs'].split(',')
frame = bytearray(3584 * 4 + 8 + 8)
x = np.ndarray((1, 3584), dtype=np.float32, buffer=frame, offset=0)
pos = np.ndarray((1,), dtype=np.int64, buffer=frame, offset=3584 * 4)
ln = np.ndarray((1,), dtype=np.int64, buffer=frame, offset=3584 * 4 + 8)
assert ins == ['X', 'POS', 'LEN'], ins

tokens = [token1]
last = token1
dts = []
for T in range(5, 5 + GEN):
    t0 = time.time()
    x[0] = kv.EMB[last]
    pos[0] = T
    ln[0] = T
    p.stdin.write(frame)
    p.stdin.flush()
    data = p.stdout.read(8)
    if len(data) != 8:
        raise RuntimeError('short TOK')
    last = int(np.frombuffer(data, dtype=np.int64)[0])
    tokens.append(last)
    dts.append(time.time() - t0)
    if (T - 4) % 16 == 0:
        print(f'T={T} token={last} dt={dts[-1]*1000:.2f}ms', flush=True)

p.stdin.close()
p.terminate()
try:
    p.wait(timeout=5)
except Exception:
    p.kill()

ref_path = Path(os.environ.get('KV_REF', ROOT / 'baselines/v12.4/hf_fp16_129.json'))
hf = json.load(open(ref_path))['tokens'] if ref_path.exists() else []
match = 0
for a, b in zip(hf, tokens):
    if a != b:
        break
    match += 1
print(json.dumps({
    'gen': GEN,
    'tokens': tokens,
    'reference': str(ref_path) if hf else None,
    'hf_prefix_match': match if hf else None,
    'hf_full_match': (hf == tokens) if hf else None,
    'first_divergence': (None if match == len(tokens) else match) if hf else None,
    'first_ms': round(dts[0] * 1000, 3),
    'steady_ms_per_token': round(sum(dts[1:]) / len(dts[1:]) * 1000, 3),
    'tok_per_s': round(1000 / (sum(dts[1:]) / len(dts[1:]) * 1000), 3),
}, indent=1))
