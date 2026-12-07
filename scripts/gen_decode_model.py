#!/usr/bin/env python3
"""Emit the 28-layer KV decode graph with fused LM head and GPU argmax.

Writes `demos/qwen2-7b/decode-model-head-f16.asm`, its shape payload, and the
per-layer host IO directory. The generated lines are Jotnar; this script only
unrolls the single-layer listing and links weight files.
"""
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kv_common as kv

ROOT = kv.ROOT
DEMOS = ROOT / 'demos/qwen2-7b'
BASE = kv.BASE
TMAX = kv.TMAX
OUT = Path('/tmp/opencode/t2z_direct/decode_model_head')
OUT.mkdir(parents=True, exist_ok=True)

src = (DEMOS / 'decode-layer-f16.asm').read_text().splitlines()
ins, body = [], []
for line in src:
    s = line.strip()
    if not s:
        continue
    if s.startswith('CONFIG '):
        continue
    if s.startswith('IN '):
        ins.append(s)
        continue
    body.append(line)
input_meta = {}
for line in ins:
    m = re.match(r'IN\s+(\w+)\s+AS\s+(\S+)', line)
    input_meta[m.group(1)] = m.group(2)
assigned = set()
for line in body:
    m = re.match(r'\s*([A-Za-z_]\w*)\s*=', line)
    if m:
        assigned.add(m.group(1))
shared = {'X', 'POS', 'LEN'}
stream_names = (assigned | set(input_meta)) - shared
weights = ['WQ', 'WK', 'WV', 'WO', 'WGATE', 'WUP', 'WDOWN']
layer_inputs = ['LN1', 'LN2', 'WQ', 'BQ', 'WK', 'BK', 'WV', 'BV', 'WO',
                'WGATE', 'WUP', 'WDOWN']


def layer_lines(i, inp, out_name):
    out = []
    for line in body:
        s = re.sub(r'\bX\b', inp, line)
        for name in sorted(stream_names, key=len, reverse=True):
            s = re.sub(rf'\b{re.escape(name)}\b', f'L{i}_{name}', s)
        if out_name == 'OUT':
            s = s.replace(f'L{i}_OUT =', 'OUT =')
        out.append(s)
    return out


lines = ['CONFIG threads 32', 'CONFIG eps_ln 1e-6', 'CONFIG eps_rms 1e-6',
         'CONFIG rope_base 1000000', 'CONFIG nosync 1']
half = [f'L{i}_{w}' for i in range(28) for w in weights] + ['HEAD']
lines.append('CONFIG half_inputs ' + ','.join(half))
serve_in = ['X']
for i in range(28):
    serve_in += [f'L{i}_KC', f'L{i}_VC']
serve_in += ['POS', 'LEN']
serve_out = []
for i in range(28):
    serve_out += [f'L{i}_KNEW', f'L{i}_VN']
serve_out.append('TOK')
lines.append('CONFIG serve_inputs ' + ','.join(serve_in))
lines.append('CONFIG serve_outputs ' + ','.join(serve_out))
lines.append('IN X AS F:[1,3584]')
for i in range(28):
    for n in layer_inputs:
        lines.append(f'IN L{i}_{n} AS {input_meta[n]}')
    lines.append(f'IN L{i}_KC AS F:[{TMAX},512]')
    lines.append(f'IN L{i}_VC AS F:[{TMAX},512]')
lines += ['IN POS AS I:[1]', 'IN LEN AS I:[1]']
lines += ['IN R AS F:[3584]', 'IN HEAD AS F:[3584,152064]']
for i in range(28):
    inp = 'X' if i == 0 else f'L{i-1}_OUT'
    out_name = 'OUT' if i == 27 else None
    lines += layer_lines(i, inp, out_name)
lines += ['NORM = RMSNORM(OUT, R)', 'LOGITS = MATMUL_F16(NORM, HEAD)',
          'TOK = ARGMAX(LOGITS, 1)']
(DEMOS / 'decode-model-head-f16.asm').write_text('\n'.join(lines) + '\n')

streams = {'X': {'kind': 'F', 'shape': [1, 3584]}}
for i in range(28):
    for n in layer_inputs:
        lay = input_meta[n]
        dims = [int(x) for x in lay.split(':[')[1].split(']')[0].split(',')]
        streams[f'L{i}_{n}'] = {'kind': 'F', 'shape': dims}
    streams[f'L{i}_KC'] = {'kind': 'F', 'shape': [TMAX, 512]}
    streams[f'L{i}_VC'] = {'kind': 'F', 'shape': [TMAX, 512]}
streams['POS'] = {'kind': 'I', 'shape': [1]}
streams['LEN'] = {'kind': 'I', 'shape': [1]}
streams['R'] = {'kind': 'F', 'shape': [3584]}
streams['HEAD'] = {'kind': 'F', 'shape': [3584, 152064]}
json.dump({'streams': streams}, open(OUT / 'shapes.json', 'w'))

io = Path('/tmp/opencode/t2z_direct/decode_model_head_io')
io.mkdir(parents=True, exist_ok=True)
for i in range(28):
    for n in ('LN1', 'LN2'):
        dst = io / f'L{i}_{n}.f32'
        if not dst.exists():
            os.symlink(BASE / f'L{i}_{n}.f32', dst)
    for n in weights:
        dst = io / f'L{i}_{n}.f16'
        if not dst.exists():
            os.symlink(BASE / f'L{i}_{n}.f16', dst)
    for n, w in (('BQ', 3584), ('BK', 512), ('BV', 512)):
        a = np.fromfile(BASE / f'L{i}_{n}.f32', dtype=np.float32).reshape(5, w)
        a[0:1].astype(np.float32).tofile(io / f'L{i}_{n}.f32')
    np.zeros((TMAX, 512), dtype=np.float32).tofile(io / f'L{i}_KC.f32')
    np.zeros((TMAX, 512), dtype=np.float32).tofile(io / f'L{i}_VC.f32')
for n, ext in (('R', 'f32'), ('HEAD', 'f16')):
    dst = io / f'{n}.{ext}'
    if not dst.exists():
        os.symlink(BASE / f'{n}.{ext}', dst)
np.zeros((1, 3584), dtype=np.float32).tofile(io / 'X.f32')
np.zeros(1, dtype=np.int64).tofile(io / 'POS.i64')
np.zeros(1, dtype=np.int64).tofile(io / 'LEN.i64')
print('generated', len(lines), 'lines')
