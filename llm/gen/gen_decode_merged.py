#!/usr/bin/env python3
"""Emit the 28-layer merged-QKV / merged-gate-up decode graph."""
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kv_common as kv

ROOT = kv.ROOT
DEMOS = ROOT / 'demos/qwen2-7b'
TMAX = kv.TMAX
ASM = Path(os.environ.get('KV_ASM_OUT', str(DEMOS / 'decode-model-head-merged-f16.asm')))
OUT = Path(os.environ.get('JOTNAR_DECODE_MERGED', str(kv.WORK / 'decode_merged')))
OUT.mkdir(parents=True, exist_ok=True)

src = (DEMOS / 'decode-layer-merged-f16.asm').read_text().splitlines()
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
weights = ['WQKV', 'WO', 'WGU', 'WDOWN']
layer_inputs = ['LN1', 'LN2', 'WQKV', 'BQKV', 'WO', 'WGU', 'WDOWN']


FUSED = os.environ.get("KV_FUSED_LAYER") == "1"


def layer_lines(i, inp, out_name):
    if FUSED:
        outs = "OUT" if out_name == "OUT" else f"L{i}_OUT"
        return [f"{outs} = QWEN_LAYER({inp}, L{i}_LN1, L{i}_LN2, L{i}_WQKV, "
                f"L{i}_BQKV, L{i}_WO, L{i}_WGU, L{i}_WDOWN, L{i}_KC, "
                f"L{i}_VC, POS, LEN)"]
    out = []
    for line in body:
        s = re.sub(r'\bX\b', inp, line)
        for name in sorted(stream_names, key=len, reverse=True):
            s = re.sub(rf'\b{re.escape(name)}\b', f'L{i}_{name}', s)
        if out_name == 'OUT':
            s = s.replace(f'L{i}_OUT =', 'OUT =')
        out.append(s)
    out.append(f'L{i}_KCA = KV_APPEND(L{i}_KC, L{i}_KNEW, LEN)')
    out.append(f'L{i}_VCA = KV_APPEND(L{i}_VC, L{i}_VN, LEN)')
    return out


lines = ['CONFIG threads 32', 'CONFIG eps_ln 1e-6', 'CONFIG eps_rms 1e-6',
         'CONFIG rope_base 1000000', 'CONFIG nosync 1', 'CONFIG gemv 1', 'CONFIG graph 0' if FUSED else 'CONFIG graph 1']
half = [f'L{i}_{w}' for i in range(28) for w in weights] + ['HEAD']
if os.environ.get('KV_F16') == '1':
    half += [f'L{i}_{k}' for i in range(28) for k in ('KC', 'VC')]
lines.append('CONFIG half_inputs ' + ','.join(half))
_share = [f'L{i}_{w}' for i in range(28) for w in ('WQKV','WGU','WO','WDOWN')]
_share += [f'L{i}_{k}' for i in range(28) for k in ('KC','VC')]
_share += ['HEAD']
lines.append('CONFIG ipc_export ' + os.environ.get('JOTNAR_IPC', '/tmp/opencode/jobs/jotnar_ipc.txt'))
lines.append('CONFIG ipc_share ' + ','.join(_share))
lines.append('CONFIG serve_inputs X,POS,LEN')
lines.append('CONFIG serve_outputs TOK')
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
ASM.write_text('\n'.join(lines) + '\n')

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
print('generated', len(lines), 'lines, TMAX', TMAX)
