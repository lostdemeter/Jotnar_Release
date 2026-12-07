#!/usr/bin/env python3
"""Real-model HIP check: S=16 prefill -> one decode token.

Expected: prefill TOK 12095, decode TOK 13 (France prompt, 5 tokens).
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

HOME = Path.home()
JOTNAR = Path(os.environ.get('JOTNAR_BIN', 'target/release/jotnar'))
IO = Path(os.environ.get('HIP_IO', str(HOME / 'jotnar_io')))
BASE = Path(os.environ.get('HIP_MODEL_DIR', '/tmp/opencode/hip_model'))
EXPECT_PREFILL = int(os.environ.get('EXPECT_PREFILL', '12095'))
EXPECT_DECODE = int(os.environ.get('EXPECT_DECODE', '13'))
INP = BASE / 'inputs'
OUT = BASE / 'out'
BUILD = BASE / 'build'
F16 = {'WQ', 'WK', 'WV', 'WO', 'WGATE', 'WUP', 'WDOWN', 'WQKV', 'WGU', 'HEAD'}
KV_F16 = os.environ.get('JOTNAR_KV_F16') == '1'
ENV = {**os.environ, 'HIP_ARCH': 'gfx1100'}

OUT.mkdir(parents=True, exist_ok=True)
for d in (BUILD / 'prefill', BUILD / 'decode'):
    d.mkdir(parents=True, exist_ok=True)


def io_path(name):
    if name in ('X',):
        return INP / 'X.f32'
    if name in ('POS', 'LEN'):
        return INP / f'{name}.i64'
    if name.startswith('P_'):
        ext = 'i64' if name in ('P_POS', 'P_IDX') else 'f32'
        return INP / f'{name}.{ext}'
    base = name.split('_', 1)[1] if name.startswith('L') and '_' in name else name
    if base in ('KC', 'VC') and KV_F16:
        return IO / f'{name}.f16'
    ext = 'f16' if base in F16 else 'f32'
    return IO / f'{name}.{ext}'


def build(asm, shapes, outputs, workdir, name):
    cmd = [str(JOTNAR), 'build', str(asm), '--payload', str(shapes),
           '--outputs', ','.join(outputs), '--target', 'hip', '--shape-only',
           '--workdir', str(workdir), '--name', name]
    r = subprocess.run(cmd, capture_output=True, text=True, env=ENV)
    if r.returncode != 0:
        print(r.stdout[-2000:])
        print(r.stderr[-4000:])
        raise SystemExit(f'build {name} failed')
    return workdir / f'{name}.manifest.json'


def run(exe, inputs, outputs, tag):
    argv = [str(exe)] + [str(p) for p in inputs] + [str(p) for p in outputs]
    r = subprocess.run(argv, capture_output=True, text=True)
    if r.returncode != 0:
        print('stdout', r.stdout[-1000:])
        print('stderr', r.stderr[-2000:])
        raise SystemExit(f'{tag} run failed rc={r.returncode}')


def strip_io(path, out):
    lines = [l for l in path.read_text().splitlines()
             if not (l.startswith('CONFIG ipc_') or l.startswith('CONFIG serve_'))]
    out.write_text('\n'.join(lines) + '\n')
    return out


PREFILL_ASM = strip_io(Path(os.environ.get('HIP_PREFILL_ASM', BASE / 'prefill.asm')), BASE / 'prefill_noipc.asm')
DECODE_ASM = strip_io(Path(os.environ.get('HIP_DECODE_ASM', BASE / 'decode.asm')), BASE / 'decode_noipc.asm')
DECODE_SHAPES = Path(os.environ.get('HIP_DECODE_SHAPES', BASE / 'decode_shapes.json'))

if KV_F16:
    tmax = json.load(open(DECODE_SHAPES))['streams']['L0_KC']['shape'][0]
    for i in range(28):
        for n in ('KC', 'VC'):
            p = IO / f'L{i}_{n}.f16'
            if not p.exists() or p.stat().st_size != tmax * 512 * 2:
                np.zeros((tmax, 512), dtype=np.float16).tofile(p)

print('== build prefill ==', flush=True)
p_outs = ['P_TOK'] + [f'L{i}_{k}' for i in range(28) for k in ('KCS', 'VCS')]
p_man = json.load(open(build(PREFILL_ASM, BASE / 'prefill_shapes.json',
                             p_outs, BUILD / 'prefill', 'prefill')))
p_in = [io_path(n) for n in p_man['inputs']]
p_out = []
for n in p_outs:
    if n == 'P_TOK':
        p_out.append(OUT / 'P_TOK.i64')
    else:
        ext = 'f16' if KV_F16 else 'f32'
        p_out.append(OUT / f'{n}.{ext}')
missing = [str(p) for p in p_in if not p.exists()]
if missing:
    raise SystemExit(f'missing inputs: {missing[:6]} ({len(missing)})')
print('prefill inputs', len(p_in), 'outputs', len(p_out), flush=True)
run(BUILD / 'prefill/prefill', p_in, p_out, 'prefill')

print('== build decode ==', flush=True)
d_man = json.load(open(build(DECODE_ASM, DECODE_SHAPES,
                             ['TOK'], BUILD / 'decode', 'decode')))
d_in = []
for n in d_man['inputs']:
    ext = 'f16' if KV_F16 else 'f32'
    if n.endswith('_KC'):
        d_in.append(OUT / (n[:-2] + f'KCS.{ext}'))
    elif n.endswith('_VC'):
        d_in.append(OUT / (n[:-2] + f'VCS.{ext}'))
    else:
        d_in.append(io_path(n))
missing = [str(p) for p in d_in if not p.exists()]
if missing:
    raise SystemExit(f'missing decode inputs: {missing[:6]} ({len(missing)})')
d_out = [OUT / 'TOK.i64']
print('decode inputs', len(d_in), flush=True)
run(BUILD / 'decode/decode', d_in, d_out, 'decode')

ptok = int(np.fromfile(OUT / 'P_TOK.i64', np.int64)[0])
dt = int(np.fromfile(OUT / 'TOK.i64', np.int64)[0])
print(f'prefill TOK {ptok} (expect {EXPECT_PREFILL}): {"OK" if ptok == EXPECT_PREFILL else "BAD"}')
print(f'decode  TOK {dt} (expect {EXPECT_DECODE}):    {"OK" if dt == EXPECT_DECODE else "BAD"}')
sys.exit(0 if (ptok == EXPECT_PREFILL and dt == EXPECT_DECODE) else 1)
