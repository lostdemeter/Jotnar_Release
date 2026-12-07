# gfx1100 GEMM: the f32 output was the cliff

Status: 2026-12-06. Corrects the "library ceiling" conclusion in `AUDIT.md`.

Torch on the same 7900 XTX, same Qwen shapes:

| workload | 7900 XTX (torch/ROCm) |
|---|---:|
| f16 GEMM 2048×37888×3584 | 104.0 TFLOP/s |
| f16 GEMM 2048×4608×3584 | 101.5 |
| f16 GEMM 2048×3584×18944 | 96.4 |
| f32 GEMM 2048×37888×3584 | 28.6 |
| GEMV f16 (271 MB) | 661.8 GB/s |
| GEMV f32 (542 MB) | 848.9 GB/s |

Our `MATMUL_F16` used **f16 weights + f32 output** (`HIPBLAS_R_32F`); rocBLAS's
f16→f32 path on gfx1100 runs at ~20.5 TFLOP/s, while f16→f16 runs at ~104.
The card is not slow — the f32 result dtype is the cliff.

## Fix

`CONFIG gemm_f16_out 1` in the prefill: the m>1 `MATMUL_F16` writes an f16
temporary with `HIPBLAS_R_16F`, then `k_half_to_float` widens to the existing
f32 stream. The decode GEMV (m=1) is unchanged.

| prefill | before | after | CUDA v3.2 |
|---|---:|---:|---:|
| S=1024 | 1023 ms | **402 ms** | 378 ms |
| S=2048 | 2378 ms | **1088 ms** | 1077 ms |

Token check 12095 → 13; 2-task subset 2/2 (24.4/21.5 s).

## Agreement

The f16 GEMM output rounds each GEMM result to f16 and widens it to f32. That
is a **different agreement class** from the f32-output lane; the model is
f16-native and the task suite validates the outcomes, but it is not the same
class as the f32 lane and not bit-exact.

The remaining decode gap is the GEMV: torch f16 GEMV 662 GB/s vs our cold
~600 and CUDA ~900.
