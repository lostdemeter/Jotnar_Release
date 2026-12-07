#!/usr/bin/env python3
"""Host measurement: autoregressive greedy generation through the S=5..12 graphs.

The model processing is the Jotnar chunk/head emissions; this script only
feeds frames and samples the final logits.
"""
import json
import subprocess
import time
from pathlib import Path

import numpy as np

ROOT = Path('/home/balrog/Documents/OpenCode/jotnar-bridge')
BASE_IO = Path('/tmp/opencode/t2z_direct/model_f16_io')
PROMPT_IDS = [785, 6722, 315, 9625, 374]
REF = [12095, 13, 1084, 374, 279, 1429, 94451, 3283]
EMB = np.load('/tmp/opencode/gguf_embed_f32.npy', mmap_mode='r')
X5 = np.load('/home/balrog/models/t2z/runtime/prompts_gguf/p1/X.npy').astype(np.float32)


def path_for(io, name):
    if name == 'X':
        return io / 'X.f32'
    if name == 'MASK':
        return io / 'MASK.f32'
    if name == 'POS':
        return io / 'POS.i64'
    base = name.split('_', 1)[1] if name.startswith('L') and '_' in name else name
    if base in ('LN1', 'LN2', 'BQ', 'BK', 'BV', 'R'):
        return io / f'{name}.f32'
    return io / f'{name}.f16'


def start(run, io, name):
    man = json.load(open(run / f'{name}.manifest.json'))
    args = [str(run / man['executable']), '--serve']
    args += [str(path_for(io, n)) for n in man['inputs']]
    return subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE)


def forward(s, x):
    run = ROOT / f'runs/forward-s{s}'
    io = Path(f'/tmp/opencode/t2z_direct/model_f16_io_s{s}')
    t0 = time.time()
    procs = [start(run, io, f'chunk{i}') for i in range(7)] + [start(run, io, 'head')]
    hid = s * 3584 * 4
    logn = s * 152064 * 4
    frame = np.ascontiguousarray(x, dtype=np.float32).tobytes()
    out = None
    for p in procs:
        p.stdin.write(frame); p.stdin.flush()
        width = logn if p is procs[-1] else hid
        out = p.stdout.read(width)
        if len(out) != width:
            raise SystemExit(f's{s}: short read {len(out)} != {width}')
        frame = out
    elapsed = time.time() - t0
    logits = np.frombuffer(out, dtype=np.float32).reshape(s, 152064)
    for p in procs:
        p.stdin.close(); p.terminate()
        try:
            p.wait(timeout=5)
        except subprocess.TimeoutExpired:
            p.kill()
    return int(logits[-1].argmax()), elapsed, logits[-1]


def main():
    tokens = []
    rows = []
    total = 0.0
    for s in range(5, 13):
        x = np.vstack([X5] + [EMB[t] for t in tokens]).astype(np.float32)
        tok, sec, last = forward(s, x)
        tokens.append(tok)
        total += sec
        rows.append({'s': s, 'token': tok, 'sec': round(sec, 4)})
        print(f'S={s} token={tok} wall={sec:.3f}s', flush=True)
        np.asarray(last, dtype=np.float32).tofile(
            f'/tmp/opencode/t2z_direct/forward_s{s}_logits.f32')
    print(json.dumps({
        'prompt': PROMPT_IDS,
        'tokens': tokens,
        'reference': REF,
        'match': tokens == REF,
        'rows': rows,
        'total_s': round(total, 3),
        'tok_per_s': round(len(tokens) / total, 3),
    }, indent=1))


if __name__ == '__main__':
    main()
