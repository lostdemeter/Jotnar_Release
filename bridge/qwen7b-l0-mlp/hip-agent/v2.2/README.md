# HIP agent lane — v2.2 (GQA decode + flash prefill)

Status: 2026-12-06. HIP speed baseline.

| field | value |
|---|---|
| version | **hip-agent-v2.2** |
| tag | **`qwen7b-agent-jotnar-hip-v2.2`** |
| host | mintsession2, 192.168.1.195 |
| GPU | Radeon RX 7900 XTX (gfx1100) |
| task suite | Qwen agent v9, 16 tasks |
| result | **16/16 passed** |
| total wall | **699.8 s** (11.7 min) |
| aggregate | **15.94 tok/s** |

## What changed from v2.1

`QWEN_ATTN_KV` is now a GQA-shared one-pass online-softmax kernel: one block
per KV head (4), 7 warps per block (28 query heads), the K/V row loaded once
into shared per step and reused across the 7 query heads, one pass.

Long-context `_step`: pos 781 55.0 → **38.9 ms**; pos 2000 96.3 → **56.3 ms**.

## Results

| task | CUDA v3.2 s | HIP v2.2 s | HIP/CUDA |
|---|---:|---:|---:|
| plot_explain | 31.0 | 45.6 | 1.47× |
| plot_edges | 34.9 | 51.3 | 1.47× |
| plot_gray_info | 38.8 | 56.1 | 1.45× |
| plot_verify | 29.9 | 43.1 | 1.44× |
| calc_explain | 16.8 | 27.0 | 1.61× |
| remember_recall | 15.0 | 24.2 | 1.61× |
| workspace_notes | 21.3 | 32.4 | 1.52× |
| workspace_python | 29.9 | 44.8 | 1.50× |
| workspace_script | 63.3 | 85.5 | 1.35× |
| csv_stats | 22.9 | 34.2 | 1.49× |
| template_csv_mean | 27.9 | 40.4 | 1.45× |
| template_csv_plot | 36.4 | 51.5 | 1.41× |
| template_csv_filter | 33.2 | 46.6 | 1.40× |
| template_json_count | 27.6 | 39.7 | 1.44× |
| template_text_upper | 24.3 | 36.1 | 1.49× |
| template_sum_numbers | 28.5 | 41.3 | 1.45× |

- **16/16 passed.**
- HIP v2.2: 11,152 tokens / 699.8 s / **15.94 tok/s**.
- HIP v2.1: 952.3 s / 11.71 tok/s; **1.36×** faster.
- CUDA v3.2: 11,152 tokens / 481.7 s / 23.15 tok/s; HIP is
  **1.45×** slower.

## Remaining gap

| component | CUDA v3.2 | HIP v2.2 | ratio |
|---|---:|---:|---:|
| decode pos 0 (GEMV base) | 18.2 ms | 27.7 ms | 1.52× |
| decode pos 2000 | 47.8 ms | 56.3 ms | 1.18× |
| prefill S=2048 | 1077 ms | 2378 ms | 2.21× |

The long-context attention is now close; the remaining is the GEMV base
(per-layer GEMV + grid syncs), the hipBLAS prefill GEMM (~1.9×), and the
host/agent overhead.

## Correctness

- 16/16 tasks; prefill 12095 → decode 13; 2-task subset 2/2.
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
