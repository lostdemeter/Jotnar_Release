# HIP agent lane — v2.1 (flash prefill)

Status: 2026-12-06. Speed baseline. Functional parity retained.

| field | value |
|---|---|
| version | **hip-agent-v2.1** |
| tag | **`qwen7b-agent-jotnar-hip-v2.1`** |
| host | mintsession2, 192.168.1.195 |
| GPU | Radeon RX 7900 XTX (gfx1100) |
| task suite | Qwen agent v9, 16 tasks |
| result | **16/16 passed** |
| total wall | **952.3 s** (15.9 min) |
| aggregate | **11.71 tok/s** |

## What changed from v2.0

`QWEN_ATTN` is now a warp-per-query flash-style online-softmax kernel:
8 queries per 256-thread block, no block syncs, q/o in registers, K/V rows
shared across the 8 warps. The old kernel did two `__syncthreads` per key.

Prefill frames: S=1024 1795 → **1023 ms**; S=2048 6818 → **2378 ms**.

## Results

| task | CUDA v3.1 s | HIP v2.1 s | HIP/CUDA |
|---|---:|---:|---:|
| plot_explain | 35.0 | 60.9 | 1.74× |
| plot_edges | 39.6 | 69.4 | 1.75× |
| plot_gray_info | 44.2 | 77.1 | 1.74× |
| plot_verify | 34.1 | 59.2 | 1.74× |
| calc_explain | 18.4 | 32.8 | 1.78× |
| remember_recall | 16.3 | 29.3 | 1.80× |
| workspace_notes | 23.7 | 41.8 | 1.76× |
| workspace_python | 33.6 | 58.9 | 1.75× |
| workspace_script | 74.1 | 126.6 | 1.71× |
| csv_stats | 25.8 | 45.4 | 1.76× |
| template_csv_mean | 31.8 | 55.3 | 1.74× |
| template_csv_plot | 41.8 | 71.8 | 1.72× |
| template_csv_filter | 38.1 | 65.7 | 1.72× |
| template_json_count | 31.4 | 54.3 | 1.73× |
| template_text_upper | 27.4 | 47.7 | 1.74× |
| template_sum_numbers | 32.4 | 56.1 | 1.73× |

- **16/16 passed.**
- HIP v2.1: 11,148 tokens / 952.3 s / **11.71 tok/s**.
- HIP v2.0: 1123.2 s / 9.92 tok/s; **1.18×** faster.
- CUDA v3.1: 11,150 tokens / 547.7 s / 20.36 tok/s; HIP is
  **1.74×** slower.

## Remaining gap

| component | CUDA v3.1 | HIP v2.1 | ratio |
|---|---:|---:|---:|
| decode frame | 17.1 ms | 27.8 ms | 1.62× |
| prefill S=1024 | 378 ms | 1023 ms | 2.71× |
| prefill S=2048 | 1077 ms | 2378 ms | 2.21× |

The prefill attention and the hipBLAS GEMM (~1.9× CUDA) are the next targets,
then the decode layer kernel. The flash attention is 2.2-2.7× the CUDA kernel
on gfx1100 (AMD shuffle/exp path), and `hipblasGemmEx` reaches ~17 TFLOP/s vs
~32 for cuBLAS at these shapes.

## Correctness

- 16/16 tasks; prefill 12095 → decode 13; 2/2 subset.
- The suite checks task outcomes and artifacts, not logits.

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
