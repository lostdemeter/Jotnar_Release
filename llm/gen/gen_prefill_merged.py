#!/usr/bin/env python3
"""Generate the fixed-S merged prefill graph with IPC-shared weights and KV store.

The prefill writes the prompt K/V rows into the decode process's shared cache,
gathers the last hidden state, and runs the head + argmax for the first token.
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kv_common as kv  # noqa: E402

ROOT = kv.ROOT
DEMOS = ROOT / 'demos/qwen2-7b'
TMAX = int(os.environ.get('KV_TMAX', '4096'))
S = int(os.environ.get('KV_PREFILL_S', '2048'))
ASM = Path(os.environ.get('KV_ASM_OUT', str(DEMOS / 'prefill-model-merged-f16.asm')))
OUT = Path(os.environ.get('JOTNAR_PREFILL_MERGED', str(kv.WORK / 'prefill_merged')))
OUT.mkdir(parents=True, exist_ok=True)
PIO = Path(os.environ.get('KV_PREFILL_IO', str(OUT / 'io')))
PIO.mkdir(parents=True, exist_ok=True)

SHARE = [f'L{i}_{w}' for i in range(28) for w in ('WQKV', 'WGU', 'WO', 'WDOWN')]
SHARE += [f'L{i}_{k}' for i in range(28) for k in ('KC', 'VC')]
SHARE += ['HEAD']
HALF = [f'L{i}_{w}' for i in range(28) for w in ('WQKV', 'WGU', 'WO', 'WDOWN')] + ['HEAD']
if os.environ.get('KV_F16') == '1':
    HALF += [f'L{i}_{k}' for i in range(28) for k in ('KC', 'VC')]

lines = ['CONFIG threads 32', 'CONFIG eps_ln 1e-6', 'CONFIG eps_rms 1e-6',
         'CONFIG rope_base 1000000', 'CONFIG nosync 1', 'CONFIG cuda_arena 1',
         'CONFIG gemm_f16_out 1']
lines.append('CONFIG half_inputs ' + ','.join(HALF))
lines.append('CONFIG ipc_import ' + os.environ.get('JOTNAR_IPC', '/tmp/opencode/jobs/jotnar_ipc.txt'))
lines.append('CONFIG ipc_share ' + ','.join(SHARE))
lines.append('CONFIG serve_inputs P_X,P_POS,P_MASK,P_IDX')
lines.append('CONFIG serve_outputs P_TOK')
lines.append(f'IN P_X AS F:[{S},3584]')
lines.append(f'IN P_POS AS I:[{S}]')
lines.append(f'IN P_MASK AS F:[{S},{S}]')
lines.append('IN P_IDX AS I:[1]')
for i in range(28):
    lines += [f'IN L{i}_LN1 AS F:[3584]', f'IN L{i}_LN2 AS F:[3584]',
              f'IN L{i}_WQKV AS F:[3584,4608]', f'IN L{i}_BQKV AS F:[1,4608]',
              f'IN L{i}_WO AS F:[3584,3584]', f'IN L{i}_WGU AS F:[3584,37888]',
              f'IN L{i}_WDOWN AS F:[18944,3584]',
              f'IN L{i}_KC AS F:[{TMAX},512]', f'IN L{i}_VC AS F:[{TMAX},512]']
lines += ['IN R AS F:[3584]', 'IN HEAD AS F:[3584,152064]']

for i in range(28):
    x = 'P_X' if i == 0 else f'L{i-1}_OUT'
    body = f"""L{i}_N1 = RMSNORM({x}, L{i}_LN1)
L{i}_QKV = ADD_BIAS(MATMUL_F16(L{i}_N1, L{i}_WQKV), L{i}_BQKV)
L{i}_Q = SLICE(L{i}_QKV, 1, 0, 3584)
L{i}_KN = SLICE(L{i}_QKV, 1, 3584, 4096)
L{i}_VN = SLICE(L{i}_QKV, 1, 4096, 4608)
L{i}_QROT = ROPE(L{i}_Q, P_POS, 28, 128)
L{i}_KNEW = ROPE(L{i}_KN, P_POS, 4, 128)
L{i}_A = QWEN_ATTN(L{i}_QROT, L{i}_KNEW, L{i}_VN, P_MASK, 28, 4, 128, {S})
L{i}_KCS = KV_STORE(L{i}_KC, L{i}_KNEW, 0)
L{i}_VCS = KV_STORE(L{i}_VC, L{i}_VN, 0)
L{i}_O = MATMUL_F16(L{i}_A, L{i}_WO)
L{i}_RES = ADD({x}, L{i}_O)
L{i}_N2 = RMSNORM(L{i}_RES, L{i}_LN2)
L{i}_GU = MATMUL_F16(L{i}_N2, L{i}_WGU)
L{i}_M = SWIGLU(L{i}_GU, 18944)
L{i}_D = MATMUL_F16(L{i}_M, L{i}_WDOWN)
L{i}_OUT = ADD(L{i}_RES, L{i}_D)"""
    lines += [l for l in body.splitlines() if l.strip()]
lines += ['LAST = GATHER(L27_OUT, P_IDX)', 'NORM = RMSNORM(LAST, R)',
          'LOGITS = MATMUL_F16(NORM, HEAD)', 'P_TOK = ARGMAX(LOGITS, 1)']
ASM.write_text('\n'.join(lines) + '\n')

streams = {'P_X': {'kind': 'F', 'shape': [S, 3584]},
           'P_POS': {'kind': 'I', 'shape': [S]},
           'P_MASK': {'kind': 'F', 'shape': [S, S]},
           'P_IDX': {'kind': 'I', 'shape': [1]}}
for i in range(28):
    streams[f'L{i}_LN1'] = {'kind': 'F', 'shape': [3584]}
    streams[f'L{i}_LN2'] = {'kind': 'F', 'shape': [3584]}
    streams[f'L{i}_WQKV'] = {'kind': 'F', 'shape': [3584, 4608]}
    streams[f'L{i}_BQKV'] = {'kind': 'F', 'shape': [1, 4608]}
    streams[f'L{i}_WO'] = {'kind': 'F', 'shape': [3584, 3584]}
    streams[f'L{i}_WGU'] = {'kind': 'F', 'shape': [3584, 37888]}
    streams[f'L{i}_WDOWN'] = {'kind': 'F', 'shape': [18944, 3584]}
    streams[f'L{i}_KC'] = {'kind': 'F', 'shape': [TMAX, 512]}
    streams[f'L{i}_VC'] = {'kind': 'F', 'shape': [TMAX, 512]}
streams['R'] = {'kind': 'F', 'shape': [3584]}
streams['HEAD'] = {'kind': 'F', 'shape': [3584, 152064]}
json.dump({'streams': streams}, open(OUT / 'shapes.json', 'w'))

if not (PIO / 'P_X.f32').exists():
    import numpy as np
    np.zeros((S, 3584), dtype=np.float32).tofile(PIO / 'P_X.f32')
    np.zeros(S, dtype=np.int64).tofile(PIO / 'P_POS.f32')
    np.zeros((S, S), dtype=np.float32).tofile(PIO / 'P_MASK.f32')
    np.zeros(1, dtype=np.int64).tofile(PIO / 'P_IDX.f32')
print('generated', len(lines), 'lines, S', S, 'TMAX', TMAX)
