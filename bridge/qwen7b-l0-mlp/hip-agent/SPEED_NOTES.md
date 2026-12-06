# HIP speed investigation — decode vs prefill

Status: 2026-12-06. Measurements and the result of the first tuning pass.
Net: prefill is near parity; the decode GEMV is instruction-bound on gfx1100.

## Per-frame measurements

`scripts/hip_bench_frames.py`, 100 decode frames and 1-5 prefill frames after
warm-up, same backend on both machines:

| frame | CUDA v3 (3090 Ti) | HIP v1.1 (7900 XTX) | ratio |
|---|---:|---:|---:|
| decode (m=1) | 18.4 ms | 46.4 ms | 2.52× |
| prefill S=1024 | 1583 ms | 1795 ms | 1.13× |
| prefill S=2048 | 6074 ms | 6818 ms | 1.12× |

The prefill is essentially at parity. The decode is the gap.

## Decode breakdown (HIP)

| variant | decode ms | note |
|---|---:|---|
| v1.1 GEMV (split 16) | 46.4 | baseline |
| split 32 / 64 | 46.9 / 46.3 | neutral |
| 16-byte loads, 8 cols/thread | 45.8 | ~1% |
| `gemv 0` (hipblas m=1) | 73.1 | GEMV is better |
| attention replaced by a zero input | 43.6 | attention is only ~2 ms |

So the decode is ~44 ms of GEMV and ~2 ms of attention/other. The GEMV moves
14 GB per token, so 44 ms is ~318 GB/s; CUDA's 18.4 ms is ~761 GB/s.

## Why the GEMV is slow

Assembly check: the compiler already emits `v_fma_mix_f32` (the f16 multiply
and f32 accumulate are fused; no separate `v_cvt_f32_f16`). So the conversion
is **not** the cost.

The GEMV moves 14 GB/token in 44 ms (~318 GB/s) versus CUDA's 18.4 ms
(~761 GB/s). The FMA count (7 GMAC) is far below the hardware peak either way.
The likely limits are wave quantization and latency across ~140 small serial
kernels (5 GEMVs x 28 layers): the small matrices have 112-256 blocks on 96
CUs, so each launch has a significant tail, and the layers cannot overlap.

The AMD packed dot (`v_dot2c_f32_f16` / `amd_mixed_dot`) accumulates a pair of
f16 products into **one** f32, so it cannot produce two independent output
columns from adjacent columns without a transposed weight layout.

## Next (not done)

- **Fuse the per-layer GEMVs** (or run QKV and gate-up concurrently) to remove
  wave tails and expose more parallelism. Most promising, but a real kernel/
  scheduling change.
- **Persistent / stream-K GEMV** so the small matrices fill all 96 CUs.
- Transposed-weight dot2 is possible but not obviously better; the current
  `v_fma_mix` path is already efficient per instruction.
- The prefill attention (`QWEN_ATTN`) is naive but already near CUDA; leave it
  unless the decode work changes the balance.

## Reverted experiments

The split and 16-byte-load variants were neutral and are not in the tree; the
v1.1 artifact is rebuilt from the frozen emitter (token check 12095 -> 13).
