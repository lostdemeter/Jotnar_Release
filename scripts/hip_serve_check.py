#!/usr/bin/env python3
"""H2 check: HIP serve + IPC + arena.

Start the decode with --serve (exports weights/KC/VC), start the prefill with
--serve (imports them), send one prefill frame and one decode frame.

Expected: prefill TOK 12095, decode TOK 13.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HOME = Path.home()
JOTNAR = Path(os.environ.get('JOTNAR_BIN', 'target/release/jotnar'))
IO = Path(os.environ.get('HIP_IO', str(HOME / 'jotnar_io')))
BASE = Path(os.environ.get('HIP_MODEL_DIR', '/tmp/opencode/hip_model'))
INP = BASE / 'inputs'
OUT = BASE / 'out'
BUILD = BASE / 'build_serve'
IPC = Path('/tmp/opencode/jobs/jotnar_ipc.txt')
F16 = {'WQ', 'WK', 'WV', 'WO', 'WGATE', 'WUP', 'WDOWN', 'WQKV', 'WGU', 'HEAD'}
ENV = {**os.environ, 'HIP_ARCH': 'gfx1100'}


def io_path(name):
    if name == 'X':
        return INP / 'X.f32'
    if name in ('POS', 'LEN'):
        return INP / f'{name}.i64'
    if name.startswith('P_'):
        ext = 'i64' if name in ('P_POS', 'P_IDX') else 'f32'
        return INP / f'{name}.{ext}'
    base = name.split('_', 1)[1] if name.startswith('L') and '_' in name else name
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


def start(exe, man, tag):
    args = [str(exe), '--serve'] + [str(io_path(n)) for n in man['inputs']]
    p = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE)
    return p


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for d in (BUILD / 'prefill', BUILD / 'decode'):
        d.mkdir(parents=True, exist_ok=True)
    if IPC.exists():
        IPC.unlink()

    print('== build decode (serve/ipc) ==', flush=True)
    d_man = json.load(open(build(BASE / 'decode.asm', BASE / 'decode_shapes.json',
                                 ['TOK'], BUILD / 'decode', 'decode')))
    print('== build prefill (serve/ipc/arena) ==', flush=True)
    p_man = json.load(open(build(BASE / 'prefill.asm', BASE / 'prefill_shapes.json',
                                 ['P_TOK'], BUILD / 'prefill', 'prefill')))

    print('== start decode (exporter) ==', flush=True)
    d = start(BUILD / 'decode/decode', d_man, 'decode')
    for _ in range(1200):
        if IPC.exists() and IPC.stat().st_size > 0:
            break
        if d.poll() is not None:
            print('decode exited', d.returncode)
            print(d.stderr.read().decode(errors='replace')[-3000:])
            raise SystemExit(1)
        time.sleep(0.05)
    print('ipc file', IPC.exists(), IPC.stat().st_size if IPC.exists() else 0, flush=True)

    print('== start prefill (importer) ==', flush=True)
    p = start(BUILD / 'prefill/prefill', p_man, 'prefill')

    x = np.fromfile(INP / 'P_X.f32', np.float32)
    pos = np.fromfile(INP / 'P_POS.i64', np.int64)
    mask = np.fromfile(INP / 'P_MASK.f32', np.float32)
    idx = np.fromfile(INP / 'P_IDX.i64', np.int64)
    frame = x.tobytes() + pos.tobytes() + mask.tobytes() + idx.tobytes()
    t0 = time.time()
    p.stdin.write(frame)
    p.stdin.flush()
    out = p.stdout.read(8)
    pdt = time.time() - t0
    ptok = int(np.frombuffer(out, np.int64)[0]) if len(out) == 8 else None
    print(f'prefill TOK {ptok} (expect 12095) in {pdt:.2f}s', flush=True)

    x = np.fromfile(INP / 'X.f32', np.float32)
    pos = np.fromfile(INP / 'POS.i64', np.int64)
    ln = np.fromfile(INP / 'LEN.i64', np.int64)
    frame = x.tobytes() + pos.tobytes() + ln.tobytes()
    t0 = time.time()
    d.stdin.write(frame)
    d.stdin.flush()
    out = d.stdout.read(8)
    dt = time.time() - t0
    dtok = int(np.frombuffer(out, np.int64)[0]) if len(out) == 8 else None
    print(f'decode  TOK {dtok} (expect 13) in {dt:.2f}s', flush=True)

    for proc, name in ((p, 'prefill'), (d, 'decode')):
        try:
            proc.stdin.close()
        except Exception:
            pass
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()
        err = proc.stderr.read().decode(errors='replace')
        if err.strip():
            print(f'{name} stderr:', err[-1000:])
    ok = ptok == 12095 and dtok == 13
    print('SERVE_IPC_OK' if ok else 'SERVE_IPC_FAIL')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
