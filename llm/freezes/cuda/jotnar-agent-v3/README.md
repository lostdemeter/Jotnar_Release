# Jotnar agent lane — v3 (two-tier prefill)

Status: 2026-12-06. Practical agent baseline; experimental lane, HF remains
the default.

| field | value |
|---|---|
| runtime | v12.5.1 (`qwen7b-geometric-v12.5.1`) |
| integration | batched prefill `f903e1c` + two-tier prefill (this commit) |
| task suite | Qwen agent v9, 16 tasks |
| result | **16/16 passed** |
| total wall | **756.9 s** |
| aggregate | **14.73 tok/s** |
| speedup vs v2 | **1.24x** |
| speedup vs v1 | **3.55x** |

## What changed from v2

v2 always ran the fixed S=2048 prefill graph. The average prompt is ~999
tokens, so most requests paid for 2048 positions. v3 builds and selects two
prefill artifacts:

- **S=1024** for prompts ≤ 1024 tokens;
- **S=2048** for longer prompts.

Both import the same CUDA-IPC-shared decode weights and `KC/VC` cache, so
there is still one weight allocation and one resident decode process.

Selection is by encoded prompt length; the service records the tier split.

Full-suite tier split: **41 requests on S=1024, 32 on S=2048**.

## Results

| task | v1 s | v2 s | v3 s | v3 vs v2 |
|---|---:|---:|---:|---:|
| plot_explain | 139.3 | 62.6 | **44.8** | 1.40x |
| plot_edges | 227.3 | 71.8 | **58.1** | 1.24x |
| plot_gray_info | 220.3 | 76.2 | **62.7** | 1.22x |
| plot_verify | 168.7 | 55.4 | **46.4** | 1.19x |
| calc_explain | 74.3 | 41.1 | **23.3** | 1.76x |
| remember_recall | 80.1 | 39.0 | **21.2** | 1.84x |
| workspace_notes | 137.0 | 45.0 | **36.1** | 1.25x |
| workspace_python | 150.3 | 67.0 | **44.8** | 1.50x |
| workspace_script | 337.0 | 104.7 | **100.2** | 1.04x |
| csv_stats | 156.7 | 47.2 | **38.2** | 1.24x |
| template_csv_mean | 164.1 | 53.2 | **44.3** | 1.20x |
| template_csv_plot | 182.9 | 62.5 | **57.9** | 1.08x |
| template_csv_filter | 176.4 | 59.4 | **50.6** | 1.17x |
| template_json_count | 161.9 | 52.6 | **43.8** | 1.20x |
| template_text_upper | 149.7 | 48.6 | **39.7** | 1.22x |
| template_sum_numbers | 159.0 | 53.7 | **44.8** | 1.20x |

- **16/16 passed.**
- v3: 11,148 tokens / 756.9 s / **14.73 tok/s**.
- v2: 11,150 tokens / 940.0 s / 11.86 tok/s.
- v1: 10,955 tokens / 2685.0 s / 4.08 tok/s.
- Per-task walls: 21.2–100.2 s.

Service counters for the suite:

```text
requests            73
prompt tokens       72,942
prefill frames      73
decode frames       11,148
prefill tiers       1024: 41   2048: 32
saved prefill       72,869
```

Independent direct check through the S=1024 tier: prefill token 12095,
prefill 1.77 s (vs 6.15 s at S=2048), decode 8/8 tokens match on the France
prompt.

## Run

```sh
QWEN_BACKEND=jotnar python3 bridge/qwen7b-l0-mlp/agent_tasks.py \\
  --out bridge/qwen7b-l0-mlp/jotnar-agent-v3/results.json
```

`agent_tasks.py` passes both `runs/agent-prefill-1024` and
`runs/agent-prefill` when present. The prefill tiers need their own IO
directories: `/tmp/opencode/t2z_direct/prefill1024_io` and the decode IO.

## Files

- `results.json` — all 16 v3 task records.
- `subset.json` — two-task two-tier smoke (proves the 1024 tier is selected).
- `service-stats.txt` — tier split and direct-check numbers.

## Boundaries

- Task outcomes and artifacts, not logits.
- One prompt sequence per task; single-session service.
- Two fixed prefill sizes (1024, 2048); prompts longer than 2048 are truncated
  as before. A third tier or a dynamic prefill is future work.
- The HF v9 lane remains the default; this lane is selected explicitly.
- Long-context decode still has the O(L) attention slope; tiled GQA/F16 KV
  remains separate work.
