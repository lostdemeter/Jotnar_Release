# Jotnar agent lane — v1

Status: 2026-12-06. Experimental agent backend; the HF lane remains the
default.

| field | value |
|---|---|
| runtime | v12.5.1 (`qwen7b-geometric-v12.5.1`) |
| integration | `0336ca3` |
| backend | `bridge/qwen7b-l0-mlp/jotnar_backend.py` |
| task suite | Qwen agent v9 suite, 16 tasks |
| result | **16/16 passed** |

## Run

```sh
QWEN_BACKEND=jotnar python3 bridge/qwen7b-l0-mlp/agent_tasks.py \
  --out bridge/qwen7b-l0-mlp/jotnar-agent-v1/results.json
```

The runtime is `runs/agent-jotnar` (TMAX=4096, merged/GEMV/graph), the IO is
`/tmp/opencode/t2z_direct/decode_merged_io`, and the embedding table is
`/tmp/opencode/gguf_embed_f32.npy`.

## Results

| task | result | tokens | wall s |
|---|---|---:|---:|
| plot_explain | PASS | 804 | 139.3 |
| calc_explain | PASS | 484 | 74.3 |
| remember_recall | PASS | 400 | 80.1 |
| workspace_notes | PASS | 488 | 137.0 |
| workspace_python | PASS | 781 | 150.3 |
| plot_edges | PASS | 784 | 227.3 |
| plot_gray_info | PASS | 891 | 220.3 |
| plot_verify | PASS | 686 | 168.7 |
| workspace_script | PASS | 1151 | 337.0 |
| csv_stats | PASS | 507 | 156.7 |
| template_csv_mean | PASS | 622 | 164.1 |
| template_csv_plot | PASS | 787 | 182.9 |
| template_csv_filter | PASS | 744 | 176.4 |
| template_json_count | PASS | 608 | 161.9 |
| template_text_upper | PASS | 558 | 149.7 |
| template_sum_numbers | PASS | 660 | 159.0 |

- **16/16 passed.**
- 10,955 generated tokens; 2,685 s wall; **4.08 tok/s aggregate** including
  per-task warm-up and planner re-prefill.
- Per-task wall: 74.3–337.0 s.
- Direct generation on the France prompt: **8/8** tokens.

## Boundaries

- The suite checks task outcomes and artifacts, not logits. Token agreement
  is greedy and backend-specific.
- The HF v9 lane is still the default; this lane is selected explicitly.
- Each task pays a ~13 s weight load and per-call sequential prompt prefill.
  The aggregate rate is not the 53 tok/s pure-decode rate.
- TMAX=4096; agent prompts are truncated at 2048; single session per process.

## Files

- `results.json` — all 16 task records.
- `subset.json` — first 5 tasks.
- `rest.json` — remaining 11 tasks.
