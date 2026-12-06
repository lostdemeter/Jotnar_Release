#!/usr/bin/env python3
"""Synthetic HIP vs interpreter checks for the ported Qwen ops."""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get('HIP_SYNTH_DIR', '/tmp/opencode/hip_synth'))
JOTNAR = Path(os.environ.get('JOTNAR_BIN', 'target/release/jotnar'))
ENV = {'HIP_ARCH': 'gfx1100'}


def f16(v):
    return np.asarray(v, dtype=np.float16)


CASES = [
    dict(
        name='matmul_bias',
        asm='''CONFIG accept f32
CONFIG half_inputs W
IN X AS F:[2,4]
IN W AS F:[4,3]
IN B AS F:[1,3]
Y = MATMUL_F16(X, W)
O = ADD_BIAS(Y, B)
''',
        inputs=[
            ('X', 'F', [2, 4], [1, 2, 3, 4, 5, 6, 7, 8], None),
            ('W', 'F', [4, 3], [1, 0, 2, 0, 1, 3, 2, 1, 0, 1, 3, 1], 'f16'),
            ('B', 'F', [1, 3], [10, 20, 30], None),
        ],
    ),
    dict(
        name='matmul_gemv',
        asm='''CONFIG accept f32
CONFIG half_inputs W
CONFIG gemv 1
IN X AS F:[1,32]
IN W AS F:[32,6]
O = MATMUL_F16(X, W)
''',
        inputs=[
            ('X', 'F', [1, 32], [float(i + 1) for i in range(32)], None),
            ('W', 'F', [32, 6],
             [float((i * 7 + j) % 5) for i in range(32) for j in range(6)],
             'f16'),
        ],
    ),
    dict(
        name='kv_append',
        asm='''CONFIG accept f32
IN C AS F:[8,4]
IN R AS F:[1,4]
IN L AS I:[1]
O = KV_APPEND(C, R, L)
''',
        inputs=[
            ('C', 'F', [8, 4], list(range(32)), None),
            ('R', 'F', [1, 4], [90, 91, 92, 93], None),
            ('L', 'I', [1], [3], None),
        ],
    ),
    dict(
        name='kv_store',
        asm='''CONFIG accept f32
IN C AS F:[8,4]
IN R AS F:[1,4]
O = KV_STORE(C, R, 2)
''',
        inputs=[
            ('C', 'F', [8, 4], list(range(32)), None),
            ('R', 'F', [1, 4], [70, 71, 72, 73], None),
        ],
    ),
    dict(
        name='qwen_attn_kv',
        asm='''CONFIG accept f32
IN Q AS F:[1,8]
IN KN AS F:[1,4]
IN VN AS F:[1,4]
IN KC AS F:[8,4]
IN VC AS F:[8,4]
IN LEN AS I:[1]
O = QWEN_ATTN_KV(Q, KN, VN, KC, VC, LEN, 2, 1, 4)
''',
        inputs=[
            ('Q', 'F', [1, 8], [1, 0, 2, 1, 0, 1, 3, 2], None),
            ('KN', 'F', [1, 4], [1, 2, 0, 1], None),
            ('VN', 'F', [1, 4], [2, 1, 0, 3], None),
            ('KC', 'F', [8, 4], [1, 0, 2, 1, 0, 1, 3, 2, 2, 1, 0, 1, 1, 3, 0, 2,
                                0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], None),
            ('VC', 'F', [8, 4], [2, 1, 0, 3, 1, 2, 3, 0, 0, 1, 1, 2, 3, 0, 2, 1,
                                0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], None),
            ('LEN', 'I', [1], [2], None),
        ],
    ),
    dict(
        name='qwen_attn',
        asm='''CONFIG accept f32
IN Q AS F:[3,8]
IN K AS F:[3,4]
IN V AS F:[3,4]
IN M AS F:[3,3]
O = QWEN_ATTN(Q, K, V, M, 2, 1, 4, 3)
''',
        inputs=[
            ('Q', 'F', [3, 8], [1, 0, 2, 1, 0, 1, 3, 2,
                                2, 1, 0, 1, 1, 3, 0, 2,
                                0, 2, 1, 0, 3, 1, 2, 0], None),
            ('K', 'F', [3, 4], [1, 0, 2, 1, 0, 1, 3, 2, 2, 1, 0, 1], None),
            ('V', 'F', [3, 4], [2, 1, 0, 3, 1, 2, 3, 0, 0, 1, 1, 2], None),
            ('M', 'F', [3, 3], [0, -1000000, -1000000,
                                0, 0, -1000000,
                                0, 0, 0], None),
        ],
    ),
]


def stream_entry(kind, shape, data, cast):
    if kind == 'I':
        return {'kind': 'I', 'shape': shape, 'data': [int(x) for x in data]}
    if cast == 'f16':
        arr = f16(data).astype(np.float64)
    else:
        arr = np.asarray(data, dtype=np.float64)
    return {'kind': 'F', 'shape': shape, 'data': [float(x) for x in arr]}


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    ok_all = True
    for case in CASES:
        d = ROOT / case['name']
        d.mkdir(parents=True, exist_ok=True)
        (d / 'case.asm').write_text(case['asm'])
        shapes = {'streams': {}}
        full = {'streams': {}}
        for name, kind, shape, data, cast in case['inputs']:
            shapes['streams'][name] = {'kind': kind, 'shape': shape}
            full['streams'][name] = stream_entry(kind, shape, data, cast)
        json.dump(shapes, open(d / 'shapes.json', 'w'))
        json.dump(full, open(d / 'full.json', 'w'))
        # build HIP
        r = subprocess.run(
            [str(JOTNAR), 'build', str(d / 'case.asm'),
             '--payload', str(d / 'shapes.json'), '--outputs', 'O',
             '--target', 'hip', '--shape-only', '--workdir', str(d),
             '--name', 'case'],
            capture_output=True, text=True, env={**os.environ, **ENV})
        if r.returncode != 0:
            print(f'{case["name"]}: HIP BUILD FAIL rc={r.returncode}')
            print((r.stdout + r.stderr)[-1500:])
            ok_all = False
            continue
        # write input files in IN order
        argv = [str(d / 'case')]
        for name, kind, shape, data, cast in case['inputs']:
            p = d / f'{name}.bin'
            if kind == 'I':
                np.asarray(data, dtype=np.int64).tofile(p)
            elif cast == 'f16':
                f16(data).tofile(p)
            else:
                np.asarray(data, dtype=np.float32).tofile(p)
            argv.append(str(p))
        out = d / 'O.bin'
        argv.append(str(out))
        r = subprocess.run(argv, capture_output=True, text=True)
        if r.returncode != 0:
            print(f'{case["name"]}: HIP RUN FAIL rc={r.returncode}')
            print((r.stdout + r.stderr)[-1500:])
            ok_all = False
            continue
        # interpreter
        r = subprocess.run(
            [str(JOTNAR), 'run', str(d / 'case.asm'),
             '--payload', str(d / 'full.json'), '--outputs', 'O',
             '--out', str(d / 'interp.json')],
            capture_output=True, text=True)
        if r.returncode != 0:
            print(f'{case["name"]}: INTERP FAIL rc={r.returncode}')
            print((r.stdout + r.stderr)[-1500:])
            ok_all = False
            continue
        interp = json.load(open(d / 'interp.json'))['streams']['O']['data']
        hip = np.fromfile(out, dtype=np.float32)
        ref = np.asarray(interp, dtype=np.float64)
        err = float(np.max(np.abs(hip.astype(np.float64) - ref)))
        rel = err / max(1.0, float(np.max(np.abs(ref))))
        good = rel < 1e-5
        ok_all = ok_all and good
        print(f'{case["name"]:16s} max_abs_err={err:.3e} rel={rel:.3e} '
              f'{"OK" if good else "MISMATCH"}')
        if not good:
            print('  hip', hip[:12])
            print('  ref', ref[:12].astype(np.float32))
    print('ALL_OK' if ok_all else 'FAILURES')
    return 0 if ok_all else 1


if __name__ == '__main__':
    sys.exit(main())
