#!/usr/bin/env python3
"""Reproduce the long-context KV decode check.

Generates a TMAX = 5 + KV_GEN fresh HF fp16 reference, builds the persistent
Jotnar graph, runs both, and reports token agreement and steady-state timing.
Writes the generated listing to a temp path so the committed default listing
stays at TMAX=12.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GEN = int(os.environ.get('KV_GEN', '128'))
TMAX = 5 + GEN
ASM = '/tmp/opencode/t2z_direct/decode_persist/model.asm'
HFREF = '/tmp/opencode/t2z_direct/hf_long_ref.json'
ENV = dict(os.environ, KV_GEN=str(GEN), KV_TMAX=str(TMAX), KV_ASM_OUT=ASM)


def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True, env=ENV)
    if r.returncode != 0:
        print(r.stdout[-2000:])
        print(r.stderr[-2000:])
        raise SystemExit(f'failed: {cmd}')
    return r.stdout


def last_json(txt):
    lines = txt.splitlines()
    for i in range(len(lines) - 1, -1, -1):
        if lines[i].strip().startswith('{'):
            return json.loads('\n'.join(lines[i:]))
    raise SystemExit('no json in output')


run([sys.executable, str(ROOT / 'scripts/gen_decode_persist.py')])
wd = ROOT / 'runs/decode-persist'
subprocess.run(['rm', '-rf', str(wd)], check=True)
wd.mkdir(parents=True)
r = subprocess.run([
    str(ROOT / 'target/debug/jotnar'), 'build', ASM,
    '--payload', '/tmp/opencode/t2z_direct/decode_persist/shapes.json',
    '--outputs', 'TOK', '--target', 'cuda', '--shape-only', '--opt=2',
    '--workdir', str(wd), '--name', 'model',
], capture_output=True, text=True, env=ENV)
if r.returncode != 0:
    print(r.stderr[-2000:])
    raise SystemExit('build failed')
print(r.stdout.strip(), flush=True)

hf = last_json(run([sys.executable, str(ROOT / 'scripts/gen_hf_long.py')]))
ENV['KV_REF'] = HFREF
jt = last_json(run([sys.executable, str(ROOT / 'scripts/run_kv_persist.py')]))

print(json.dumps({
    'gen': GEN,
    'tmax': TMAX,
    'hf_tokens': len(hf['tokens']),
    'jotnar_tokens': len(jt['tokens']),
    'prefix_match': jt['hf_prefix_match'],
    'full_match': jt['hf_full_match'],
    'hf_steady_ms': hf['steady_ms_per_token'],
    'jotnar_steady_ms': jt['steady_ms_per_token'],
    'hf_tok_per_s': round(1000 / hf['steady_ms_per_token'], 3),
    'jotnar_tok_per_s': round(1000 / jt['steady_ms_per_token'], 3),
}, indent=1))
