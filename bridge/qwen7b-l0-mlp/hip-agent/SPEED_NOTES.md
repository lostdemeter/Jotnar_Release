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

Standalone microbenchmark (`scripts/hip_gemv_bw.hip`, same kernel, one large
matrix, 20 reps):

| shape | bandwidth |
|---|---:|
| n=37888 (WGU, 271 MB) | **729 GB/s** |
| n=152064 (head, 1.09 GB) | **889 GB/s** |
| n=3584 (WO, 25.7 MB) | 168 GB/s |

Raw 14 GB read loop: 919 GB/s.

So the kernel **does** reach near-peak bandwidth on the large matrices. The
decode's 14 GB / 44 ms (~318 GB/s) average is dragged down by the small
matrices (WQKV 33 MB, WO 25.7 MB) and by ~140 serial per-layer launches: each
small GEMV is launch/tail-limited, and the 28 layers cannot overlap.

The AMD packed dot (`v_dot2c_f32_f16` / `amd_mixed_dot`) accumulates a pair of
f16 products into **one** f32, so it cannot produce two independent output
columns without a transposed weight layout; and the large-shape bandwidth
shows the row-major layout is already good.

## Fused epilogue experiment (neutral)

Added `MATMUL_F16_BIAS` and `MATMUL_F16_RESIDUAL`, regenerated the decode to
use them (84 fewer small kernels: QKV bias, WO residual, WDOWN residual).
Token parity held (12095 -> 13), but decode was **46.27 ms vs 46.4 ms**:
neutral. The removed elementwise kernels were not the cost.

The cost is the ~140 serial GEMV kernels and the dependency drain between
them: a small GEMV is launch/tail-limited, and the next layer cannot start
until the previous finishes. The fused epilogues are reverted.

## Next (not done)

- **Cooperative per-layer megakernel**: fuse the five GEMVs and the elementwise
  ops of one layer with grid-wide syncs, so the small matrices are not separate
  launches. This is the plausible path to the decode gap; it is a real kernel
  project, not a tuning knob.
- Fuse QKV + attention and WO + residual where the dependency allows.
- Prefill is near parity (1.12-1.13x); leave it unless the decode work changes
  the balance.

## Reverted experiments

The split and 16-byte-load variants were neutral and are not in the tree; the
v1.1 artifact is rebuilt from the frozen emitter (token check 12095 -> 13).
