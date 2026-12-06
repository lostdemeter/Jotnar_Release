#!/usr/bin/env python3
"""Run Qwen2-7B v12 KV-cache decode: prefill, then one fused 28-layer process.

The decode graph (`demos/qwen2-7b/decode-model-head-f16.asm`) contains the
transformer layers, the LM head, and `ARGMAX`. This script only builds the
persistent frame, feeds token ids, and reads the token id back.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kv_common as kv

ROOT = kv.ROOT
IO = Path('/tmp/opencode/t2z_direct/decode_model_head_io')
GEN = int(os.environ.get('KV_GEN', '7'))


def frame_layout(ins):
    off = 0
    plan = []
    for n in ins:
        if n == 'X':
            size, dt, shp = 3584 * 4, np.float32, (1, 3584)
        elif n.endswith('_KC') or n.endswith('_VC'):
            size, dt, shp = kv.TMAX * 512 * 4, np.float32, (kv.TMAX, 512)
        elif n in ('POS', 'LEN'):
            size, dt, shp = 8, np.int64, (1,)
        else:
            raise RuntimeError(f'unexpected serve input {n}')
        plan.append((n, off, size, dt, shp))
        off += size
    return plan, off


def main():
    token1, caches = kv.prefill()
    kv.write_caches(IO, caches)
    np.zeros((1, 3584), dtype=np.float32).tofile(IO / 'X.f32')
    np.zeros(1, dtype=np.int64).tofile(IO / 'POS.i64')
    np.zeros(1, dtype=np.int64).tofile(IO / 'LEN.i64')

    man = json.load(open(ROOT / 'runs/decode-model-head/model.manifest.json'))
    p = kv.start(ROOT / 'runs/decode-model-head/model', man, IO)

    ins = man['serve']['inputs'].split(',')
    outs = man['serve']['outputs'].split(',')
    plan, total = frame_layout(ins)
    frame = bytearray(total)
    views = {}
    for n, off, size, dt, shp in plan:
        views[n] = np.ndarray(shp, dtype=dt, buffer=frame, offset=off)
    for i in range(28):
        views[f'L{i}_KC'][:5] = caches[(i, 'K')]
        views[f'L{i}_VC'][:5] = caches[(i, 'V')]

    tokens = [token1]
    last = token1
    dts = []
    for T in range(5, 5 + GEN):
        t0 = time.time()
        views['X'][0] = kv.EMB[last]
        views['POS'][0] = T
        views['LEN'][0] = T
        p.stdin.write(frame)
        p.stdin.flush()
        for n in outs:
            if n == 'TOK':
                data = p.stdout.read(8)
                if len(data) != 8:
                    raise RuntimeError('short TOK')
                last = int(np.frombuffer(data, dtype=np.int64)[0])
                continue
            data = p.stdout.read(512 * 4)
            if len(data) != 512 * 4:
                raise RuntimeError(f'short {n}')
            i = int(n[1:n.index('_')])
            arr = np.frombuffer(data, dtype=np.float32)
            if n.endswith('_KNEW'):
                views[f'L{i}_KC'][T] = arr
            else:
                views[f'L{i}_VC'][T] = arr
        tokens.append(last)
        dts.append(time.time() - t0)
        print(f'T={T} token={last} dt={dts[-1]:.3f}s', flush=True)

    p.stdin.close()
    p.terminate()
    try:
        p.wait(timeout=5)
    except Exception:
        p.kill()
    print(json.dumps({
        'tokens': tokens,
        'reference': kv.REF,
        'match': tokens == kv.REF,
        'first_ms': round(dts[0] * 1000, 3),
        'steady_ms_per_token': round(sum(dts[1:]) / len(dts[1:]) * 1000, 3),
    }, indent=1))


if __name__ == '__main__':
    main()
