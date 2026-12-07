# v12.4 — KV decode parity freeze

Status: frozen 2026-12-06.

| field | value |
|---|---|
| version | **v12.4.0** |
| tag | **`qwen7b-geometric-v12.4.0`** |
| code state | `4db7a62` plus this freeze commit |
| model | Qwen2-7B-Instruct |
| correctness reference | HF fp16 greedy, cached prefill, full per-token step |
| performance reference | HF fp16 + manual KV cache, RTX 3090 Ti |
| GPU | RTX 3090 Ti, driver 595.99.02, CUDA 13.4 |
| toolchain | torch 2.14.1+cu130, rustc/cargo 1.99.1 |

## What this version is

The 28-layer Qwen2 decode runs as one resident Jotnar-emitted CUDA process:

- `QWEN_ATTN_KV` — one-token GQA attention over a device-resident K/V cache.
- `KV_APPEND` — writes the new K/V row into the cache in place; the emitter
  aliases the op output to the cache buffer, so no extra allocation.
- Multi-stream serve — the host sends only `X`, `POS`, and `LEN` (14,352 bytes)
  and reads only `TOK` (8 bytes) per token.
- The LM head and `ARGMAX` are fused into the same graph.
- `MATMUL_F16` converts each activation once at its producer (113 conversions
  per token instead of 196).
- `k_qwen_attn_kv` is one warp per head, with warp-shuffle dot products and no
  per-key block synchronization.

The host-managed full-cache graph is retained as the reference path.

## Correctness

Long-context check: France prompt, 128 decode steps, greedy.

```text
tokens:            129
prefix match:      129/129
full match:        true
first divergence:  none
unique tokens:     56
first 8 tokens:    12095 13 1084 374 279 1429 94451 3283
```

The output is not a repetition loop. The short path is 8/8, and the v12.0
full-forward reference remains 4/4 prompts and 32/32 tokens against HF f32.

Checked in this version:

- `QWEN_ATTN_KV` interpreter vs CUDA.
- `KV_APPEND` interpreter vs CUDA.
- Parallel `ARGMAX` vs interpreter/numpy, including equal-maxima tie cases.
- 108/108 library tests, including the capability witnesses.

Agreement is on greedy argmax decisions. This is not bit-exact logits; the
weights are F16-resident with F32 accumulation.

## Performance

Same-session steady state, full per-token step (transformer + head + argmax):

| lane | ms/token | tok/s |
|---|---:|---:|
| Jotnar, 7 decode steps (TMAX=12) | **18.725** | **53.405** |
| Jotnar, 128 decode steps (TMAX=133) | **19.965** | **50.088** |
| HF fp16, 128 decode steps | 19.994 | 50.015 |
| Jotnar host-managed full cache, 128 steps | 25.6 | 39.1 |

The earlier `7.2 ms/token` HF figure was wrong: that benchmark timed only
`lm_head`, not the decode forward. The corrected HF reference is ~19.9–20.0
ms/token.

Startup is separate: the first decode token costs ~5.6 s (14 GB weight load),
and the cold prefill is ~8.5 s (seven chunks at ~1.1 s each plus the head).

Build shape: 591 instructions, 397 inputs, **383 MB RSS** and 7.8 s for the
TMAX=133 shape-only build. The single-process build was previously blocked by
dense F64 zeros in `--shape-only` payloads; `Value::Shape` carries shape
metadata without elements.

## Reproduction

External dependencies (not in this repository): the T2Z1 container
`/home/balrog/models/t2z/qwen2-7b.l2.t2z`, the weight IO caches, the prefill
caches, and the embedding table.

Build the seven cold prefill chunks and the S=5 head once:

```sh
for c in 0 1 2 3 4 5 6; do
  start=$((c*4)); outs="OUT"
  for i in $(seq $start $((start+3))); do
    outs="$outs,L${i}_KROT,L${i}_V"
  done
  ./target/debug/jotnar build demos/qwen2-7b/prefill-chunk$c.asm \
    --payload /tmp/opencode/t2z_direct/forward_s/s5/chunk$c.json \
    --outputs "$outs" --target cuda --shape-only --opt=3 \
    --workdir runs/prefill-kv --name chunk$c
done
./target/debug/jotnar build demos/qwen2-7b/head-s5-cold.asm \
  --payload /tmp/opencode/t2z_direct/forward_s/s5/head.json \
  --outputs OUT --target cuda --shape-only --opt=3 \
  --workdir runs/prefill-kv --name head_s5
```

Then reproduce the long check:

```sh
KV_GEN=128 python3 scripts/verify_long.py
```

The committed listing
`demos/qwen2-7b/decode-model-head-persist-f16.asm` is the default TMAX=12
graph. `verify_long.py` generates the TMAX=133 variant at a temp path, builds
it, regenerates the HF reference, and reports agreement and timing.

## Artifacts and hashes

| artifact | sha256 |
|---|---|
| `decode-model-head-persist-f16.asm` | `bee1d404e98407a6fdedf360ec75ea319ea0fd874a1869effe516b9642445029` |
| `decode-model-head-f16.asm` | `fd1f365d679554544f501c6434277adba2b6ab9183a5a9f815f488382dd25dfb` |
| `gen_decode_persist.py` | `743502c917182163b48579197de3b5557e610e35845b172cc2be04c05b32e6f3` |
| `run_kv_persist.py` | `ee325a5c2ae1f5f568dd889a5b8f775a64e967cec7ca2c6ba862d98cf5615245` |
| `kv_common.py` | `859203b871fcf546a152ab0b2a112dc97f3ce1576cc9ce1f29aa15922bf56793` |
| `hf_fp16_129.json` | `b9795ced98958b93c1acb0b672f03accda18156ad8fa8aab62fd7a3d58481821` |
| `jotnar_persist_129.json` | `4efcb68e7bca1ff1c02639567f03ac1bb942f24b7c1ced2cf56e101c8ddb4e9d` |
| container | `09c778850a789a1bf8604eff230411d6fe4567e1280f1ee9177b8f8f7d92f102` |

Machine-readable record: `baselines/v12.4/freeze.json`.

## Boundaries

- Greedy token agreement on one prompt and 128 decode steps. This is runtime
  parity evidence, not a task-quality benchmark.
- Startup time is not part of the steady-state rate.
- The llama.cpp Q5_K_M materialization is a different model lane; HF is the
  reference for this version.
- No claim of bit-exact logits.

## Next

Optimization continues from this tag. The immediate levers are QKV/gate-up
fusion, T2-resident storage (9.4 GB instead of 14 GB), and the exact T2 GPU
lane. New work should gate against `baselines/v12.4` and keep `--opt=0` as the
reference lane.
