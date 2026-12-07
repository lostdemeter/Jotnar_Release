# Jotnar agent lane — v2 (batched prefill)

Status: 2026-12-06. Practical agent baseline; experimental lane, HF remains
the default.

| field | value |
|---|---|
| runtime | v12.5.1 (`qwen7b-geometric-v12.5.1`) |
| integration | `f903e1c` (batched prefill via CUDA IPC) |
| task suite | Qwen agent v9, 16 tasks |
| result | **16/16 passed** |
| total wall | **940.0 s** |
| aggregate | **11.86 tok/s** |
| speedup vs v1 | **2.86x** |

## What changed

- `KV_STORE` writes a block of K/V rows into the shared cache.
- The decode exports the 14 GB weights, `HEAD`, and `KC/VC` handles with
  `cudaIpcGetMemHandle`; the prefill imports them with
  `cudaIpcOpenMemHandle`.
- A fixed S=2048 prefill graph runs merged weights, full causal
  `QWEN_ATTN`, `KV_STORE`, `GATHER` last hidden, head + `ARGMAX`.
- `jotnar_agent_service.py --prefill runs/agent-prefill` starts the decode
  and prefill once. Per request: one prefill frame -> `TOK` -> decode.

## Results

| task | v1 s | v2 s | speedup |
|---|---:|---:|---:|
| plot_explain | 139.3 | **62.6** | 2.23x |
| plot_edges | 227.3 | **71.8** | 3.17x |
| plot_gray_info | 220.3 | **76.2** | 2.89x |
| plot_verify | 168.7 | **55.4** | 3.05x |
| calc_explain | 74.3 | **41.1** | 1.81x |
| remember_recall | 80.1 | **39.0** | 2.05x |
| workspace_notes | 137.0 | **45.0** | 3.04x |
| workspace_python | 150.3 | **67.0** | 2.24x |
| workspace_script | 337.0 | **104.7** | 3.22x |
| csv_stats | 156.7 | **47.2** | 3.32x |
| template_csv_mean | 164.1 | **53.2** | 3.08x |
| template_csv_plot | 182.9 | **62.5** | 2.93x |
| template_csv_filter | 176.4 | **59.4** | 2.97x |
| template_json_count | 161.9 | **52.6** | 3.08x |
| template_text_upper | 149.7 | **48.6** | 3.08x |
| template_sum_numbers | 159.0 | **53.7** | 2.96x |

- **16/16 passed.**
- 11,150 generated tokens; 940.0 s wall; **11.86 tok/s**.
- v1: 10,955 tokens / 2685.0 s / 4.08 tok/s.
- Per-task walls: 39.0–104.7 s.

Service counters for the suite:

```text
requests            73
prompt tokens       72,947
prefill frames      73      (one per request)
decode frames       11,150
saved prefill       72,874  (sequential would have been 72,947)
```

Direct generation remains 8/8 on the France prompt.

## Run

```sh
QWEN_BACKEND=jotnar python3 bridge/qwen7b-l0-mlp/agent_tasks.py \
  --out bridge/qwen7b-l0-mlp/jotnar-agent-v2/results.json
```

The service auto-starts `runs/agent-prefill` when it exists.

## Files

- `results.json` — all 16 v2 task records.
- `subset.json` — two-task batched smoke.

## Boundaries

- Task outcomes and artifacts, not logits.
- One prompt sequence per task; the suite is single-session.
- The prefill graph is fixed S=2048; a S=1024 artifact is the next short-prompt
  tuning step.
- The HF v9 lane remains the default; this lane is selected explicitly.
