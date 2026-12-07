#!/usr/bin/env python3
"""Host tooling: generate S=5..12 full-forward Jotnar chunks, shape payloads, and IO dirs.

The emitted listings are Jotnar; this script only writes them and the host-side
weight/bias/mask files.
"""
from pathlib import Path
import json
import os
import re
import shutil
import numpy as np

ROOT = Path('/home/balrog/Documents/OpenCode/jotnar-bridge')
DEMOS = ROOT / 'demos/qwen2-7b'
BASE_IO = Path('/tmp/opencode/t2z_direct/model_f16_io')
OUT = Path('/tmp/opencode/t2z_direct/forward_s')
OUT.mkdir(parents=True, exist_ok=True)

src = (DEMOS / 'layer0-f16.asm').read_text().splitlines()
ins = []
body = []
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
shared = {'X', 'MASK', 'POS'}
stream_names = (assigned | set(input_meta)) - shared
weights = ['WQ', 'WK', 'WV', 'WO', 'WGATE', 'WUP', 'WDOWN']


def shapes_for(s):
    meta = dict(input_meta)
    meta['X'] = f'F:[{s},3584]'
    meta['BQ'] = f'F:[{s},3584]'
    meta['BK'] = f'F:[{s},512]'
    meta['BV'] = f'F:[{s},512]'
    meta['MASK'] = f'F:[{s},{s}]'
    meta['POS'] = f'I:[{s}]'
    return meta


def layer_lines(i, inp, out_name, meta):
    out = []
    for line in body:
        s = re.sub(r'\bX\b', inp, line)
        for name in sorted(stream_names, key=len, reverse=True):
            s = re.sub(rf'\b{re.escape(name)}\b', f'L{i}_{name}', s)
        if out_name == 'OUT':
            s = s.replace(f'L{i}_OUT =', 'OUT =')
        out.append(s)
    return out


def gen_chunk(s, start, end, meta, path):
    lines = ['CONFIG threads 32', 'CONFIG eps_ln 1e-6', 'CONFIG eps_rms 1e-6',
             'CONFIG rope_base 1000000', 'CONFIG nosync 1']
    half = [f'L{i}_{w}' for i in range(start, end) for w in weights]
    lines.append('CONFIG half_inputs ' + ','.join(half))
    lines += ['CONFIG serve_input X', 'CONFIG serve_output OUT']
    lines.append(f'IN X AS F:[{s},3584]')
    for i in range(start, end):
        for name, kind in meta.items():
            if name in ('X', 'MASK', 'POS'):
                continue
            lines.append(f'IN L{i}_{name} AS {kind}')
    lines += [f'IN MASK AS F:[{s},{s}]', f'IN POS AS I:[{s}]']
    for i in range(start, end):
        inp = 'X' if i == start else f'L{i-1}_OUT'
        out_name = 'OUT' if i == end - 1 else None
        lines += layer_lines(i, inp, out_name, meta)
    path.write_text('\n'.join(lines) + '\n')


for s in range(5, 13):
    meta = shapes_for(s)
    sdir = OUT / f's{s}'
    sdir.mkdir(parents=True, exist_ok=True)
    # shape payloads
    for c in range(7):
        start, end = c * 4, c * 4 + 4
        streams = {'X': {'kind': 'F', 'shape': [s, 3584]}}
        for i in range(start, end):
            for n, lay in meta.items():
                if n in ('X', 'MASK', 'POS'):
                    continue
                dims = [int(x) for x in lay.split(':[')[1].split(']')[0].split(',')]
                streams[f'L{i}_{n}'] = {'kind': 'F', 'shape': dims}
        streams['MASK'] = {'kind': 'F', 'shape': [s, s]}
        streams['POS'] = {'kind': 'I', 'shape': [s]}
        json.dump({'streams': streams}, open(sdir / f'chunk{c}.json', 'w'))
        gen_chunk(s, start, end, meta, DEMOS / f'forward-s{s}-chunk{c}.asm')
    json.dump({'streams': {
        'X': {'kind': 'F', 'shape': [s, 3584]},
        'R': {'kind': 'F', 'shape': [3584]},
        'HEAD': {'kind': 'F', 'shape': [3584, 152064]},
    }}, open(sdir / 'head.json', 'w'))
    (DEMOS / f'head-s{s}.asm').write_text(
        f'''CONFIG threads 32
CONFIG eps_rms 1e-6
CONFIG nosync 1
CONFIG half_inputs HEAD
CONFIG serve_input X
CONFIG serve_output OUT
IN X AS F:[{s},3584]
IN R AS F:[3584]
IN HEAD AS F:[3584,152064]
NORM = RMSNORM(X, R)
OUT = MATMUL_F16(NORM, HEAD)
''')
    # IO dir
    io = Path(f'/tmp/opencode/t2z_direct/model_f16_io_s{s}')
    io.mkdir(parents=True, exist_ok=True)
    for i in range(28):
        for n in ['LN1', 'LN2']:
            dst = io / f'L{i}_{n}.f32'
            if not dst.exists():
                os.symlink(BASE_IO / f'L{i}_{n}.f32', dst)
        for n in ['WQ', 'WK', 'WV', 'WO', 'WGATE', 'WUP', 'WDOWN']:
            dst = io / f'L{i}_{n}.f16'
            if not dst.exists():
                os.symlink(BASE_IO / f'L{i}_{n}.f16', dst)
        for n, width in [('BQ', 3584), ('BK', 512), ('BV', 512)]:
            a = np.fromfile(BASE_IO / f'L{i}_{n}.f32', dtype=np.float32).reshape(5, width)
            np.tile(a[0], (s, 1)).astype(np.float32).tofile(io / f'L{i}_{n}.f32')
    for n, ext in [('HEAD', 'f16'), ('R', 'f32')]:
        dst = io / f'{n}.{ext}'
        if not dst.exists():
            os.symlink(BASE_IO / f'{n}.{ext}', dst)
    # placeholder X is overwritten by the serve frame; keep shape correct.
    np.zeros((s, 3584), dtype=np.float32).tofile(io / 'X.f32')
    mask = np.zeros((s, s), dtype=np.float32)
    mask[np.triu_indices(s, 1)] = -60.0
    mask.tofile(io / 'MASK.f32')
    np.arange(s, dtype=np.int64).tofile(io / 'POS.i64')
    print(f's{s}: chunks+head+io ready')
print('done')
