# HIP agent lane — v2.3 (f16-output GEMM)

Status: 2026-12-06. HIP speed baseline; prefill at CUDA parity.

| field | value |
|---|---|
| version | **hip-agent-v2.3** |
| tag | **`qwen7b-agent-jotnar-hip-v2.3`** |
| host | mintsession2, 192.168.1.195 |
| GPU | Radeon RX 7900 XTX (gfx1100) |
| task suite | Qwen agent v9, 16 tasks |
| result | **16/16 passed** |
| total wall | **632.5 s** (10.5 min) |
| aggregate | **17.63 tok/s** |

## What changed from v2.2

rocBLAS's **f16→f32** GEMM is the gfx1100 cliff: ~20.5 TFLOP/s vs ~104 for
f16→f16 (torch). The prefill now uses `CONFIG gemm_f16_out 1`: the m>1
`MATMUL_F16` writes an f16 temporary, then `k_half_to_float` widens to the
existing f32 stream (`GEMM16.md`).

| prefill | v2.2 | **v2.3** | CUDA v3.2 |
|---|---:|---:|---:|
| S=1024 | 1023 ms | **402 ms** | 378 ms |
| S=2048 | 2378 ms | **1088 ms** | 1077 ms |

## Results

| task | CUDA v3.2 s | HIP v2.3 s | HIP/CUDA |
|---|---:|---:|---:|
| plot_explain | 31.0 | 42.0 | 1.35× |
| plot_edges | 34.9 | 45.3 | 1.30× |
| plot_gray_info | 38.8 | 50.1 | 1.29× |
| plot_verify | 29.9 | 39.3 | 1.31× |
| calc_explain | 16.8 | 24.4 | 1.45× |
| remember_recall | 15.0 | 21.7 | 1.45× |
| workspace_notes | 21.3 | 28.5 | 1.34× |
| workspace_python | 29.9 | 40.3 | 1.35× |
| workspace_script | 63.3 | 78.5 | 1.24× |
| csv_stats | 22.9 | 30.4 | 1.33× |
| template_csv_mean | 27.9 | 36.5 | 1.31× |
| template_csv_plot | 36.4 | 47.1 | 1.29× |
| template_csv_filter | 33.2 | 42.9 | 1.29× |
| template_json_count | 27.6 | 35.9 | 1.30× |
| template_text_upper | 24.3 | 32.2 | 1.33× |
| template_sum_numbers | 28.5 | 37.4 | 1.31× |

- **16/16 passed.**
- HIP v2.3: 11,152 tokens / 632.5 s / **17.63 tok/s**.
- HIP v2.2: 699.8 s / 15.94 tok/s; **1.11×** faster.
- CUDA v3.2: 11,152 tokens / 481.7 s / 23.15 tok/s; HIP is
  **1.31×** slower.

## Remaining gap

| component | CUDA v3.2 | HIP v2.3 | ratio |
|---|---:|---:|---:|
| prefill S=1024/2048 | 378/1077 ms | 402/1088 ms | 1.06/1.01× |
| decode pos 0 | 18.2 ms | 27.6 ms | 1.52× |
| decode pos 2000 | 47.8 ms | 56.3 ms | 1.18× |

The prefill is at parity. The remaining ~151 s is almost entirely the
**decode GEMV** (cold DRAM ~600 vs ~900 GB/s; ~105 s) plus host (~45 s).

## Agreement class

The f16 GEMM output rounds each GEMM result to f16 and widens it to f32. This
is a **different agreement class** from the v2.2 f32-output lane. The model is
f16-native and the task suite validates the outcomes, but it is not the same
class as the f32 lane and not bit-exact.

## Correctness

- 16/16 tasks; prefill 12095 → decode 13; 2-task subset 2/2.
- The suite checks task outcomes and artifacts, not logits.
