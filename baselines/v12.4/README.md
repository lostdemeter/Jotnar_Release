# v12.4 baseline

Frozen 2026-12-06. This directory records the long-context KV decode result for
`qwen7b-geometric-v12.4.0`.

## Files

| file | contents |
|---|---|
| `freeze.json` | environment, metrics, artifact hashes, boundaries |
| `hf_fp16_129.json` | HF fp16 greedy reference, 129 tokens (128 decode steps) |
| `jotnar_persist_129.json` | Jotnar persistent-KV run, same 129 tokens |

The two token arrays are byte-for-byte equal. The timing fields are the
same-session steady-state measurements; they are environment-specific.

## Reproduce

The model container, weight IO caches, prefill caches, and embedding table are
external to this repository. Given those, the long-context check is:

```sh
# one-time: build the seven prefill chunks and the S=5 head
# (see docs/V12_4_FREEZE.md for the commands)

KV_GEN=128 python3 scripts/verify_long.py
```

`verify_long.py` regenerates the TMAX=5+GEN graph, writes it to a temp path,
builds the persistent decode binary, regenerates the HF fp16 reference, runs
Jotnar, and reports token agreement plus steady-state timing.

The committed decode listing
`demos/qwen2-7b/decode-model-head-persist-f16.asm` is the default TMAX=12 graph.
The 128-step check generates a TMAX=133 variant on demand.

## Baseline

```text
prompt:           The capital of France is
decode steps:     128
tokens:           129
token agreement:  129/129
Jotnar:           19.965 ms/token (50.088 tok/s)
HF fp16:          19.994 ms/token (50.015 tok/s)
```
