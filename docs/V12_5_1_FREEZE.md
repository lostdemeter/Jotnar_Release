# v12.5.1 — bandwidth + longevity freeze

Status: frozen 2026-12-06.

| field | value |
|---|---|
| version | **v12.5.1** |
| tag | **`qwen7b-geometric-v12.5.1`** |
| code state | `1b39702` (v12.5 bandwidth) + `e4f5ce8` (longevity test) + this freeze commit |
| parent | `qwen7b-geometric-v12.4.0` |
| model | Qwen2-7B-Instruct |
| GPU | RTX 3090 Ti, driver 595.99.02, CUDA 13.4 |
| toolchain | torch 2.14.1+cu130, rustc/cargo 1.99.1 |

## What this version is

The v12.5 bandwidth pass on top of the v12.4 KV decode:

- merged QKV `[WQ|WK|WV]` and gate-up `[WUP|WGATE]` projections;
- m=1 half-weight GEMV with two output columns per thread, F32 activation
  converted once in shared memory, and deterministic split-K reduction;
- no `k_f32_to_half` kernels (the GEMV reads F32 activations directly);
- `CONFIG graph 1` captures and replays the whole serve frame with one
  `cudaGraphLaunch` (per-thread default stream);
- the decoding path is otherwise the v12.4 persistent KV design.

## Correctness

Short path: 8/8 greedy tokens (12,095 → 13 1,084 374 279 1,429 94,451 3,283).

Long path: 1,024 decode steps, **1,025/1,025 tokens** match HF fp16, in two
independent runs. The token stream is diverse (not a repetition loop) and
identical across runs.

The v12.4 128-step reference and the v12.0 4-prompt/32-token reference remain
intact.

Agreement is on greedy argmax decisions; this is not bit-exact logits.

## Performance

| lane | ms/token | tok/s |
|---|---:|---:|
| v12.4 short | 18.725 | 53.4 |
| **v12.5 short** | **17.190** | **58.2** |
| v12.4 L=128 | 19.965 | 50.1 |
| **v12.5 L=128** | **18.355** | **54.5** |
| 1,024-step mean incl. 12.7 s weight load | 39.96–40.00 | 24.8 |

The weight path is at the 90% target:

```text
QKV 0.0404 + O 0.0325 + gate-up 0.2923 + down 0.1496 = 0.5148/layer
× 28 = 14.414 ms; + head 1.1504 = 15.565 ms = 908 GB/s = 90.1% of peak
```

Whole-frame bandwidth is 823 GB/s short (81.6%) and 771 GB/s at L=128 (76.4%).
The difference is the non-GEMM chain (~1.63 ms) plus the growing KV attention
(~1.17 ms at L=128, ~18 ms at L=1024).

## Stability

Two 1,024-step runs:

| run | total | host RSS start/end | GPU MiB start/end | clocks |
|---|---:|---|---|---|
| 1 | 41.248 s | 14,251,448 / 14,251,448 KB | 14,090 / 14,090 | 2010 MHz SM / 10251 MHz mem |
| 2 | 41.238 s | 14,251,548 / 14,251,548 KB | 14,090 / 14,090 | 1950–2010 MHz / 10251 MHz |

Temperature 51–57 °C. No crashes, no CUDA errors, no memory growth. The
per-step time grows smoothly with context (21.2 ms at L=133 → 36.5 ms at
L=1024), which is the O(L) KV attention term, not thermal drift or a leak.

Record: `baselines/v12.5/longevity_1024.json`.

## Context slope

The measured slope is ~17–19 µs per additional KV key per token. The weight
path is flat; the slope is entirely the one-warp KV attention kernel. It is
latency-bound on dependent global loads, not at the memory roofline. A tiled
GQA / FlashAttention kernel with shared K/V tiles, multiple warps, and tensor
cores is the exact next lever; an approximate fixed-window or resonant-state
design is the route to strictly O(1) per token.

## Reproduce

Merged weights and IO are external (8 GB in `/tmp/opencode/t2z_direct`).

```sh
KV_TMAX=12 python3 scripts/gen_merged_weights.py
KV_TMAX=12 python3 scripts/gen_decode_merged.py
./target/debug/jotnar build demos/qwen2-7b/decode-model-head-merged-f16.asm \
  --payload /tmp/opencode/t2z_direct/decode_merged/shapes.json \
  --outputs TOK --target cuda --shape-only --opt=2 \
  --workdir runs/decode-merged --name model
KV_TMAX=12 KV_GEN=7 python3 scripts/run_kv_merged.py
```

Longevity: `KV_GEN=1024 python3 scripts/longevity_kv.py`.

## Artifacts and hashes

| artifact | sha256 |
|---|---|
| `decode-model-head-merged-f16.asm` | `684538ab1d7b2cd8ed75d9b500732b352be330017b622952604af4164bacd605` |
| `decode-layer-merged-f16.asm` | `28ba50f33330779a9d1bf4944d5e93c255273bacd46dad6af077eb69ca71290c` |
| `gen_decode_merged.py` | `9b40927af2bc6b7d13a4306558e7c1b73ba4d13c9e9cbec69fc79fb1e580a248` |
| `gen_merged_weights.py` | `b76343bca7d6d74126b564d2ae5a84baabb6df9449de4cc6907ae9b0fc929ec8` |
| `run_kv_merged.py` | `d553abae78d90d79f4ea668514a7c59ae302671aa9c8630444dca0016c29635e` |
| `longevity_kv.py` | `530a8b700d4ad94a537dd29e13a202fedcbbcb2d7afc46c0c1dfb685931612de` |
| `kv_common.py` | `4d582bba88ce9f21ec0f7707c9aaf938aeef4f56d7f812efdcbdeacc34f2dbf0` |
| `longevity_1024.json` | `388a9dc860cfe7cea8bafc8dfcc4a09b10d0f6812d67fd3006ce29cec0b52fb5` |
| `V12_5_BANDWIDTH.md` | `f13bed720c68d8c7d364c2a67b381afe25db4919556057d24b5ce316c255b2d1` |
| container | `09c778850a789a1bf8604eff230411d6fe4567e1280f1ee9177b8f8f7d92f102` |

Machine record: `baselines/v12.5.1/freeze.json`.

## Boundaries

- Greedy token agreement, not bit-exact logits; weights are F16-resident with
  F32 accumulation.
- Two 1,024-step runs on one prompt. This is runtime stability and parity
  evidence, not a task-quality benchmark.
- Startup (14 GB weight load, cold prefill) is separate from the steady rate.
- The merged weight files, container, prefill caches, and embedding table are
  external to the repository.
- The committed merged listing is the default TMAX=12 graph; TMAX=1029 is
  generated for the longevity run.

## Next

1. Tiled GQA / FlashAttention KV kernel to flatten the context slope.
2. F16 KV cache (matches HF, halves attention traffic and doubles capacity).
3. Unified prefill+decode with shared weights for long prompts.
4. Static-input residency in the generic warm-frame runner.
5. T2 exact lane for the path beyond the F16 ~71 tok/s hard limit.
