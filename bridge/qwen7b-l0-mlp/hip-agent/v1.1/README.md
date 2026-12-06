# HIP agent lane — v1.1 (speed baseline)

Status: 2026-12-06. Functional parity retained; decode and prefill optimized
with the m=1 GEMV and HIP graph capture.

| field | value |
|---|---|
| version | **hip-agent-v1.1** |
| tag | **`qwen7b-agent-jotnar-hip-v1.1`** |
| host | mintsession2, 192.168.1.195 |
| GPU | Radeon RX 7900 XTX (gfx1100) |
| ROCm | 7.2.4, hipcc 7.2 |
| task suite | Qwen agent v9, 16 tasks |
| result | **16/16 passed** |
| total wall | **1355.1 s** (22.6 min) |
| aggregate | **8.23 tok/s** |

## What changed from v1.0

- **m=1 GEMV**: `k_gemv_h` + `k_gemv_reduce`, split-K, half weights; used for
  every decode `MATMUL_F16`. This is the main win.
- **hipGraph capture**: `-fgpu-default-stream=per-thread`, capture on
  `hipStreamPerThread`, `hipGraphInstantiate`/`hipGraphLaunch`. Neutral on this
  workload (the decode is compute-bound), but it closes the feature gap with
  CUDA.

## Results

| task | CUDA v3 s | HIP v1.0 s | HIP v1.1 s | v1.1/v1.0 |
|---|---:|---:|---:|---:|
| plot_explain | 44.8 | 103.0 | **84.5** | 1.22× |
| plot_edges | 58.1 | 119.3 | **101.8** | 1.17× |
| plot_gray_info | 62.7 | 131.7 | **111.2** | 1.18× |
| plot_verify | 46.4 | 99.5 | **83.6** | 1.19× |
| calc_explain | 23.3 | 56.2 | **45.0** | 1.25× |
| remember_recall | 21.2 | 49.3 | **40.0** | 1.23× |
| workspace_notes | 36.1 | 73.2 | **62.0** | 1.18× |
| workspace_python | 44.8 | 100.6 | **82.7** | 1.22× |
| workspace_script | 100.2 | 209.5 | **178.9** | 1.17× |
| csv_stats | 38.2 | 77.7 | **66.1** | 1.18× |
| template_csv_mean | 44.3 | 92.9 | **78.6** | 1.18× |
| template_csv_plot | 57.9 | 120.3 | **102.3** | 1.18× |
| template_csv_filter | 50.6 | 108.7 | **91.7** | 1.19× |
| template_json_count | 43.8 | 91.3 | **77.4** | 1.18× |
| template_text_upper | 39.7 | 82.2 | **69.3** | 1.19× |
| template_sum_numbers | 44.8 | 95.2 | **80.0** | 1.19× |

- **16/16 passed.**
- HIP v1.1: 11,153 tokens / 1355.1 s / **8.23 tok/s**.
- HIP v1.0: 1610.6 s / 6.92 tok/s; **1.19×** faster.
- CUDA v3: 11,148 tokens / 756.9 s / 14.73 tok/s; HIP is
  **1.79×** slower.
- Tier split: S=1024 41, S=2048 32.

## Where the remaining gap is

| component | CUDA v3 | HIP v1.1 | ratio |
|---|---:|---:|---:|
| generation (`gen_s` sum) | 711.1 s | 1269.9 s | 1.79× |
| prefill + overhead | 45.8 s | 85.2 s | 1.86× |
| wall | 756.9 s | 1355.1 s | 1.79× |

The gap is evenly split. Decode and prefill both need kernel-level work, not
another host-seam feature.

## Reproduce

```sh
cd ~/jotnar
export QWEN_BACKEND=jotnar \
       JOTNAR_RUN=$HOME/jotnar/runs/agent-jotnar \
       JOTNAR_IO=$HOME/jotnar_io \
       JOTNAR_EMB=$HOME/jotnar_emb.npy \
       JOTNAR_PREFILL_IO_1024=$HOME/prefill1024_io \
       JOTNAR_PREFILL_IO_2048=$HOME/jotnar_io
~/jotnar-venv/bin/python bridge/qwen7b-l0-mlp/agent_tasks.py
```

The decode artifact uses `CONFIG gemv 1`, `CONFIG graph 1`, `CONFIG nosync 1`.

## Boundaries

- Task outcomes, not logits; one prompt sequence per task.
- CUDA v3 is the reference; the ROCm HF lane is not (3/16, NaN).
- Speed parity is not reached; this is the best HIP result so far.

## Next

1. Decode attention: the one-warp-per-head `QWEN_ATTN_KV` loop is the next
   target; tile/vectorize for gfx1100.
2. Prefill GEMM: tune hipblas/rocBLAS shapes or a custom tiled f16 GEMM.
3. Re-freeze when the gap narrows.
