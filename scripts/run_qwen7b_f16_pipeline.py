#!/usr/bin/env python3
"""Host orchestration/measurement for the Jotnar-emitted Qwen2-7B F16 chunks.

This is a test harness, not model code. The model processing is entirely the
Jotnar chunk and head emissions under runs/v12-option1-chunks.
"""

import json
import subprocess
import time
from pathlib import Path

import numpy as np

ROOT = Path('/home/balrog/Documents/OpenCode/jotnar-bridge')
RUN = ROOT / 'runs/v12-option1-chunks'
IO = Path('/tmp/opencode/t2z_direct/model_f16_io')
X = (IO / 'X.f32').read_bytes()
N_HIDDEN = 5 * 3584 * 4
N_LOGITS = 5 * 152064 * 4


def path_for(name):
    if name == 'X':
        return IO / 'X.f32'
    if name == 'MASK':
        return IO / 'MASK.f32'
    if name == 'POS':
        return IO / 'POS.i64'
    base = name.split('_', 1)[1] if name.startswith('L') and '_' in name else name
    if base in ('LN1', 'LN2', 'BQ', 'BK', 'BV', 'R'):
        return IO / f'{name}.f32'
    return IO / f'{name}.f16'


def start(name):
    man = json.load(open(RUN / f'{name}.manifest.json'))
    exe = RUN / man['executable']
    args = [str(exe), '--serve']
    for n in man['inputs']:
        args.append(str(path_for(n)))
    return subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE)


def main():
    t0 = time.time()
    procs = [start(f'chunk{i}') for i in range(7)] + [start('head')]
    # Wait for the first frame to confirm all weight loads completed.
    frame = X
    for p in procs:
        p.stdin.write(frame)
        p.stdin.flush()
        n = N_LOGITS if p is procs[-1] else N_HIDDEN
        frame = p.stdout.read(n)
        if len(frame) != n:
            raise SystemExit(f'short read {len(frame)} != {n}')
    startup = time.time() - t0
    print(f'startup_s={startup:.3f}', flush=True)

    n = 20
    t0 = time.time()
    last = None
    for _ in range(n):
        frame = X
        for p in procs:
            p.stdin.write(frame)
            p.stdin.flush()
            width = N_LOGITS if p is procs[-1] else N_HIDDEN
            frame = p.stdout.read(width)
            if len(frame) != width:
                raise SystemExit(f'short read {len(frame)} != {width}')
        last = frame
    elapsed = time.time() - t0
    logits = np.frombuffer(last, dtype=np.float32).reshape(5, 152064)
    lastrow = logits[-1]
    top = np.argsort(lastrow)[-5:][::-1]
    print(json.dumps({
        'startup_s': round(startup, 3),
        'frames': n,
        'elapsed_s': round(elapsed, 6),
        'ms_per_frame': round(elapsed / n * 1000, 3),
        'ms_per_token_row': round(elapsed / n / 5 * 1000, 3),
        'frames_per_s': round(n / elapsed, 3),
        'token_rows_per_s': round(n * 5 / elapsed, 3),
        'top1': int(top[0]),
        'top5': [int(x) for x in top],
        'top5_logits': [float(lastrow[x]) for x in top],
        'expected_top1': 12095,
        'argmax_match': int(top[0]) == 12095,
    }, indent=1))
    np.asarray(logits, dtype=np.float32).tofile(
        '/tmp/opencode/t2z_direct/model_f16_logits_p1.f32')
    for p in procs:
        p.stdin.close()
        p.terminate()
    for p in procs:
        try:
            p.wait(timeout=5)
        except subprocess.TimeoutExpired:
            p.kill()
        err = p.stderr.read().decode(errors='replace')
        if err.strip():
            print('stderr:', err[:500])


if __name__ == '__main__':
    main()
