# Jotnar agent lane — v3.2 (GQA decode + flash prefill)

Status: 2026-12-06. CUDA reference lane with the GQA-shared decode attention.

| field | value |
|---|---|
| version | **agent-v3.2** |
| tag | **`qwen7b-agent-jotnar-v3.2`** |
| host | balrog, NVIDIA RTX 3090 Ti |
| result | **16/16 passed** |
| total wall | **481.7 s** (8.0 min) |
| aggregate | **23.15 tok/s** |

## What changed from v3.1

`QWEN_ATTN_KV` is the GQA-shared one-pass online-softmax kernel: one block per
KV head (4), 7 warps per block (28 query heads), the K/V row loaded once into
shared per step and reused across the 7 query heads, one pass.

Long-context `_step`: pos 781 29.2 ms, pos 2000 47.8 ms (pos 0 18.2 ms).

## Results

| task | CUDA v3.1 s | CUDA v3.2 s | speedup |
|---|---:|---:|---:|
| plot_explain | 35.0 | **31.0** | 1.13× |
| plot_edges | 39.6 | **34.9** | 1.13× |
| plot_gray_info | 44.2 | **38.8** | 1.14× |
| plot_verify | 34.1 | **29.9** | 1.14× |
| calc_explain | 18.4 | **16.8** | 1.10× |
| remember_recall | 16.3 | **15.0** | 1.09× |
| workspace_notes | 23.7 | **21.3** | 1.11× |
| workspace_python | 33.6 | **29.9** | 1.12× |
| workspace_script | 74.1 | **63.3** | 1.17× |
| csv_stats | 25.8 | **22.9** | 1.13× |
| template_csv_mean | 31.8 | **27.9** | 1.14× |
| template_csv_plot | 41.8 | **36.4** | 1.15× |
| template_csv_filter | 38.1 | **33.2** | 1.15× |
| template_json_count | 31.4 | **27.6** | 1.14× |
| template_text_upper | 27.4 | **24.3** | 1.13× |
| template_sum_numbers | 32.4 | **28.5** | 1.14× |

- **16/16 passed.**
- 11,152 tokens / 481.7 s / **23.15 tok/s**.
- v3.1: 547.7 s / 20.36 tok/s; **1.14×** faster.

## Boundaries

- Task outcomes, not logits; one prompt sequence per task.
- Decode is the v3 graph with the GQA attention; `QWEN_LAYER` is HIP-only.

## Reproduce

```sh
R=$PWD
QWEN_BACKEND=jotnar JOTNAR_RUN=$R/runs/agent-jotnar \
  JOTNAR_IO=/tmp/opencode/t2z_direct/decode_merged_io \
  JOTNAR_EMB=/tmp/opencode/gguf_embed_f32.npy \
  JOTNAR_PREFILL_IO_1024=/tmp/opencode/t2z_direct/prefill1024_io \
  JOTNAR_PREFILL_IO_2048=/tmp/opencode/t2z_direct/decode_merged_io \
  python3 bridge/qwen7b-l0-mlp/agent_tasks.py
```
