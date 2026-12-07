#!/usr/bin/env python3
"""Longevity check for the v12.5 merged/GEMV/graph decode path.

Builds a TMAX=5+KV_GEN graph, generates an HF fp16 reference for the same
length, runs Jotnar once, and reports token agreement, timing buckets, RSS,
and GPU memory. Host-only orchestration.
"""
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

GEN = int(os.environ.get('KV_GEN', '1024'))
TMAX = 5 + GEN
os.environ.setdefault('KV_TMAX', str(TMAX))
os.environ['KV_GEN'] = str(GEN)

ROOT = Path(__file__).resolve().parent.parent
IO = Path('/tmp/opencode/t2z_direct/decode_merged_io')
ASM = '/tmp/opencode/t2z_direct/decode_merged/longevity.asm'
SHAPES = '/tmp/opencode/t2z_direct/decode_merged/shapes.json'
REF = Path(os.environ.get('KV_REF', '/tmp/opencode/t2z_direct/hf_long_ref.json'))
RUN = ROOT / 'runs/decode-merged'

sys.path.insert(0, str(ROOT / 'scripts'))

PROMPT = [785, 6722, 315, 9625, 374]


def sh(cmd, **kw):
    r = subprocess.run(cmd, capture_output=True, text=True, env=dict(os.environ), **kw)
    if r.returncode != 0:
        print(r.stdout[-2000:])
        print(r.stderr[-2000:])
        raise SystemExit(f'failed: {cmd}')
    return r.stdout


def build():
    if not (IO / 'L0_WQKV.f16').exists():
        raise SystemExit(f'missing merged weights in {IO}; run scripts/gen_merged_weights.py')
    os.environ['KV_ASM_OUT'] = ASM
    sh([sys.executable, str(ROOT / 'scripts/gen_decode_merged.py')])
    import shutil
    shutil.rmtree(RUN, ignore_errors=True)
    RUN.mkdir(parents=True)
    sh([str(ROOT / 'target/debug/jotnar'), 'build', ASM,
        '--payload', SHAPES, '--outputs', 'TOK', '--target', 'cuda',
        '--shape-only', '--opt=2', '--workdir', str(RUN), '--name', 'model'])


def hf_reference():
    if REF.exists():
        try:
            r = json.load(open(REF))
            if len(r.get('tokens', [])) == GEN + 1:
                print(f'using existing HF reference {REF}', flush=True)
                return r['tokens']
        except Exception:
            pass
    print(f'generating HF reference for {GEN} steps', flush=True)
    env = dict(os.environ, KV_GEN=str(GEN), KV_REF_OUT=str(REF))
    r = subprocess.run([sys.executable, str(ROOT / 'scripts/gen_hf_long.py')],
                       capture_output=True, text=True, env=env)
    if r.returncode != 0:
        print(r.stderr[-2000:])
        raise SystemExit('HF reference failed')
    return json.load(open(REF))['tokens']


def rss_kb(pid):
    try:
        for line in open(f'/proc/{pid}/status'):
            if line.startswith('VmRSS:'):
                return int(line.split()[1])
    except Exception:
        pass
    return None


def gpu_mem_mib(pid):
    try:
        out = subprocess.check_output(
            ['nvidia-smi', '--query-compute-apps=pid,used_memory',
             '--format=csv,noheader'], text=True)
        for line in out.splitlines():
            parts = [x.strip() for x in line.split(',')]
            if len(parts) == 2 and parts[0] == str(pid):
                return int(parts[1].split()[0])
    except Exception:
        pass
    return None


def gpu_state():
    try:
        return subprocess.check_output(
            ['nvidia-smi', '--query-gpu=temperature.gpu,clocks.sm,clocks.mem,power.draw',
             '--format=csv,noheader'], text=True).strip()
    except Exception:
        return None


def main():
    build()
    hf = hf_reference()
    import kv_common as kv
    import numpy as np

    token1, caches = kv.prefill()
    kv.write_caches(IO, caches)
    man = json.load(open(RUN / 'model.manifest.json'))
    if man['shapes']['L0_KC'][0] != TMAX:
        raise SystemExit(f"manifest TMAX {man['shapes']['L0_KC']} != {TMAX}")
    p = kv.start(RUN / 'model', man, IO)

    frame = bytearray(3584 * 4 + 8 + 8)
    x = np.ndarray((1, 3584), dtype=np.float32, buffer=frame, offset=0)
    pos = np.ndarray((1,), dtype=np.int64, buffer=frame, offset=3584 * 4)
    ln = np.ndarray((1,), dtype=np.int64, buffer=frame, offset=3584 * 4 + 8)

    tokens = [token1]
    last = token1
    dts = []
    rss = []
    gpu = []
    gpu0 = gpu_state()
    t_all = time.time()
    for step in range(GEN):
        T = 5 + step
        t0 = time.time()
        x[0] = kv.EMB[last]
        pos[0] = T
        ln[0] = T
        p.stdin.write(frame)
        p.stdin.flush()
        data = p.stdout.read(8)
        if len(data) != 8:
            raise RuntimeError(f'short TOK at step {step}')
        last = int(np.frombuffer(data, dtype=np.int64)[0])
        tokens.append(last)
        dts.append(time.time() - t0)
        if step % 64 == 0:
            rss.append((step, rss_kb(p.pid)))
            gpu.append((step, gpu_mem_mib(p.pid)))
        if step % 128 == 0:
            print(f'step {step}/{GEN} tok={last} dt={dts[-1]*1000:.2f}ms '
                  f'rss={rss[-1][1]}KB gpu={gpu[-1][1]}MiB', flush=True)

    elapsed = time.time() - t_all
    p.stdin.close()
    p.terminate()
    try:
        p.wait(timeout=10)
    except Exception:
        p.kill()

    match = 0
    for a, b in zip(hf, tokens):
        if a != b:
            break
        match += 1
    buckets = []
    B = 128
    for s in range(0, len(dts), B):
        chunk = dts[s:s + B]
        buckets.append({
            'start': s + 5,
            'mean_ms': round(sum(chunk) / len(chunk) * 1000, 3),
            'min_ms': round(min(chunk) * 1000, 3),
            'max_ms': round(max(chunk) * 1000, 3),
        })
    print(json.dumps({
        'gen': GEN,
        'tmax': TMAX,
        'tokens': len(tokens),
        'prefix_match': match,
        'full_match': tokens == hf,
        'first_divergence': None if match == len(tokens) else match,
        'total_s': round(elapsed, 3),
        'mean_ms': round(sum(dts) / len(dts) * 1000, 3),
        'tok_per_s': round(len(dts) / elapsed, 3),
        'buckets': buckets,
        'rss_start_kb': rss[0][1] if rss else None,
        'rss_end_kb': rss[-1][1] if rss else None,
        'gpu_start_mib': gpu[0][1] if gpu else None,
        'gpu_end_mib': gpu[-1][1] if gpu else None,
        'gpu_state_start': gpu0,
        'gpu_state_end': gpu_state(),
    }, indent=1))


if __name__ == '__main__':
    main()
