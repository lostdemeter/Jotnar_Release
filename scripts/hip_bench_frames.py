#!/usr/bin/env python3
"""Measure resident decode and prefill frame times for the Jotnar backend.

Run on the machine that owns the artifacts, with the same env the service uses
(JOTNAR_RUN, JOTNAR_IO, JOTNAR_EMB, JOTNAR_PREFILL_1024/2048,
JOTNAR_PREFILL_IO_1024/2048).
"""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'bridge', 'qwen7b-l0-mlp'))
from jotnar_backend import JotnarBackend  # noqa: E402


def main():
    be = JotnarBackend()
    for _ in range(5):
        be._step(0, 0, 0)

    n = int(os.environ.get('DECODE_FRAMES', '100'))
    t0 = time.time()
    for i in range(n):
        be._step(0, i % 2048, i % 2048)
    dec = (time.time() - t0) / n
    print('decode_ms %.2f (%d frames)' % (dec * 1000, n))

    ctx = int(os.environ.get('DECODE_CONTEXT', '0'))
    if ctx > 0:
        for _ in range(3):
            be._step(0, ctx, ctx)
        t0 = time.time()
        for _ in range(n):
            be._step(0, ctx, ctx)
        print('decode_ctx%d_ms %.2f (%d frames)'
              % (ctx, (time.time() - t0) / n * 1000, n))

    short = [785, 6722, 315, 9625, 374]
    long_ids = [0] * 1500
    for label, ids in (('prefill1024', short), ('prefill2048', long_ids)):
        if not be.prefills:
            break
        for _ in range(2):
            be._prefill_batched(ids)
        m = int(os.environ.get('PREFILL_FRAMES', '5'))
        t0 = time.time()
        for _ in range(m):
            be._prefill_batched(ids)
        print('%s_ms %.2f (%d frames)' % (label, (time.time() - t0) / m * 1000, m))
    be.close()
    if os.environ.get('SHOW_STDERR'):
        err = be.p.stderr.read().decode(errors='replace')
        lines = [l for l in err.splitlines() if l.startswith('FRAME')]
        print('frame_lines', len(lines))
        for l in lines[-3:]:
            print(l)


if __name__ == '__main__':
    main()
