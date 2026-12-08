#!/usr/bin/env python3
"""Shared host helpers for the Qwen2-7B v12 KV decode pipeline.

Host-only: prefill runs the committed Jotnar chunks, then decode frames are
assembled and measured. No model arithmetic lives here.
"""
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve()


def _repo_root():
    for p in _HERE.parents:
        if (p / 'Cargo.toml').exists() and (p / 'src').exists():
            return p
    return _HERE.parents[2]


ROOT = Path(os.environ.get('JOTNAR_REPO', str(_repo_root())))
WORK = Path(os.environ.get('JOTNAR_LLM_WORK', '/tmp/opencode/t2z_direct'))
BASE = Path(os.environ.get('JOTNAR_STREAMS', str(WORK / 'model_f16_io')))
S5 = Path(os.environ.get('JOTNAR_STREAMS_S5', str(WORK / 'model_f16_io_s5')))
PREFILL = Path(os.environ.get('JOTNAR_PREFILL_OUT', str(WORK / 'prefill_out')))
DECODE = Path(os.environ.get('JOTNAR_DECODE', str(WORK / 'decode_io')))
_EMB_PATH = Path(os.environ.get('JOTNAR_EMB', str(WORK / 'embed_f32.npy')))
EMB = np.load(_EMB_PATH, mmap_mode='r') if _EMB_PATH.exists() else None
PROMPT_IDS = [785, 6722, 315, 9625, 374]
REF = [12095, 13, 1084, 374, 279, 1429, 94451, 3283]
TMAX = int(os.environ.get('KV_TMAX', '12'))
F16 = ('WQ', 'WK', 'WV', 'WO', 'WGATE', 'WUP', 'WDOWN', 'WQKV', 'WGU', 'HEAD')


def path_s5(name):
    if name == 'X':
        return BASE / 'X.f32'
    if name == 'MASK':
        return S5 / 'MASK.f32'
    if name == 'POS':
        return S5 / 'POS.i64'
    base = name.split('_', 1)[1] if name.startswith('L') and '_' in name else name
    ext = 'f16' if base in F16 else 'f32'
    return S5 / f'{name}.{ext}'


def path_decode(io, name, half=()):
    if name == 'X':
        return io / 'X.f32'
    if name in ('POS', 'LEN'):
        return io / f'{name}.i64'
    base = name.split('_', 1)[1] if name.startswith('L') and '_' in name else name
    if name in half or f'L0_{base}' in half:
        return io / f'{name}.f16'
    if base in ('KC', 'VC'):
        return io / f'{name}.f32'
    ext = 'f16' if base in F16 else 'f32'
    return io / f'{name}.{ext}'


def run_cold(exe, inputs, outputs):
    r = subprocess.run([str(exe)] + [str(p) for p in inputs] + [str(p) for p in outputs],
                       capture_output=True)
    if r.returncode != 0:
        raise RuntimeError(f'{exe} rc={r.returncode}: {r.stderr[:500]}')


def prefill():
    """Run the seven cold prefill chunks plus the S=5 head."""
    PREFILL.mkdir(parents=True, exist_ok=True)
    xpath = BASE / 'X.f32'
    caches = {}
    for c in range(7):
        man = json.load(open(ROOT / f'runs/prefill-kv/chunk{c}.manifest.json'))
        indir = PREFILL / f'chunk{c}'
        indir.mkdir(parents=True, exist_ok=True)
        inputs = [xpath if n == 'X' else path_s5(n) for n in man['inputs']]
        outputs = [indir / f'{n}.f32' for n in man['outputs']]
        t0 = time.time()
        run_cold(ROOT / f'runs/prefill-kv/chunk{c}', inputs, outputs)
        print(f'prefill chunk{c} {time.time()-t0:.2f}s', flush=True)
        xpath = indir / 'OUT.f32'
        for n, p in zip(man['outputs'], outputs):
            if n.endswith('_KROT') or n.endswith('_V'):
                i = int(n[1:n.index('_')])
                caches[(i, 'K' if n.endswith('_KROT') else 'V')] = \
                    np.fromfile(p, dtype=np.float32).reshape(5, 512)
    man = json.load(open(ROOT / 'runs/prefill-kv/head_s5.manifest.json'))
    hdir = PREFILL / 'head'
    hdir.mkdir(parents=True, exist_ok=True)
    out = hdir / 'OUT.f32'
    t0 = time.time()
    run_cold(ROOT / 'runs/prefill-kv/head_s5', [xpath, S5 / 'R.f32', S5 / 'HEAD.f16'], [out])
    print(f'prefill head {time.time()-t0:.2f}s', flush=True)
    logits = np.fromfile(out, dtype=np.float32).reshape(5, 152064)
    return int(logits[-1].argmax()), caches


def start(exe, man, io):
    half = {x for x in (man.get('half_inputs') or '').split(',') if x}
    args = [str(exe), '--serve'] + [str(path_decode(io, n, half)) for n in man['inputs']]
    # Inherit stderr: an undrained pipe hides a runner crash and can block.
    return subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=None)


def write_caches(io, caches):
    for i in range(28):
        kc = np.zeros((TMAX, 512), dtype=np.float32)
        vc = np.zeros((TMAX, 512), dtype=np.float32)
        kc[:5] = caches[(i, 'K')]
        vc[:5] = caches[(i, 'V')]
        kc.tofile(io / f'L{i}_KC.f32')
        vc.tofile(io / f'L{i}_VC.f32')
