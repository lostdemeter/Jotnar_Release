#!/usr/bin/env python3
"""Build merged QKV and gate-up weight files for the decode experiment."""
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kv_common as kv  # noqa: E402

B = kv.BASE
O = Path(os.environ.get('JOTNAR_DECODE_MERGED_IO',
                        str(kv.WORK / 'decode_merged_io')))
TMAX = int(os.environ.get('KV_TMAX', '12'))
O.mkdir(parents=True, exist_ok=True)
H, KV, I = 3584, 512, 18944

for i in range(28):
    qkv = O / f'L{i}_WQKV.f16'
    if not qkv.exists() or qkv.stat().st_size != H * (H + 2 * KV) * 2:
        wq = np.fromfile(B / f'L{i}_WQ.f16', dtype=np.float16).reshape(H, H)
        wk = np.fromfile(B / f'L{i}_WK.f16', dtype=np.float16).reshape(H, KV)
        wv = np.fromfile(B / f'L{i}_WV.f16', dtype=np.float16).reshape(H, KV)
        np.concatenate([wq, wk, wv], axis=1).tofile(qkv)
    gu = O / f'L{i}_WGU.f16'
    if not gu.exists() or gu.stat().st_size != H * 2 * I * 2:
        wup = np.fromfile(B / f'L{i}_WUP.f16', dtype=np.float16).reshape(H, I)
        wg = np.fromfile(B / f'L{i}_WGATE.f16', dtype=np.float16).reshape(H, I)
        np.concatenate([wup, wg], axis=1).tofile(gu)
    bq = np.fromfile(B / f'L{i}_BQ.f32', dtype=np.float32).reshape(5, H)[0]
    bk = np.fromfile(B / f'L{i}_BK.f32', dtype=np.float32).reshape(5, KV)[0]
    bv = np.fromfile(B / f'L{i}_BV.f32', dtype=np.float32).reshape(5, KV)[0]
    np.concatenate([bq, bk, bv]).reshape(1, H + 2 * KV).tofile(O / f'L{i}_BQKV.f32')
    for n, ext in (('LN1', 'f32'), ('LN2', 'f32'), ('WO', 'f16'), ('WDOWN', 'f16')):
        dst = O / f'L{i}_{n}.{ext}'
        if not dst.exists():
            os.symlink(B / f'L{i}_{n}.{ext}', dst)
    np.zeros((TMAX, KV), dtype=np.float32).tofile(O / f'L{i}_KC.f32')
    np.zeros((TMAX, KV), dtype=np.float32).tofile(O / f'L{i}_VC.f32')
    print(f'layer {i}', flush=True)

for n, ext in (('R', 'f32'), ('HEAD', 'f16')):
    dst = O / f'{n}.{ext}'
    if not dst.exists():
        os.symlink(B / f'{n}.{ext}', dst)
np.zeros((1, H), dtype=np.float32).tofile(O / 'X.f32')
np.zeros(1, dtype=np.int64).tofile(O / 'POS.i64')
np.zeros(1, dtype=np.int64).tofile(O / 'LEN.i64')
print('merged weights ready', O)
