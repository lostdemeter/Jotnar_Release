# ROCm HF baseline — mintsession2

Status: 2026-12-06. HF lane reading on the AMD box. **Not a usable parity
reference as installed.**

## Environment

| field | value |
|---|---|
| host | mintsession2, 192.168.1.195 |
| GPU | Radeon RX 7900 XTX (gfx1100, Navi31) |
| system ROCm | 7.2.4 (`/opt/rocm-7.2.4`, hipcc 7.2) |
| torch | 2.5.1+rocm6.2 |
| transformers | 5.18.0 |
| Rust | 1.100.0 (`~/.cargo/bin`) |
| HF snapshot | Qwen2-7B-Instruct, f2826a00 |
| Python | 3.12.3, venv `~/jotnar-venv` |

## Result

Full v9 agent suite, HF lane:

| metric | value |
|---|---|
| passed | **3/16** |
| total wall | **717.5 s** |
| aggregate | **15.42 tok/s** |

| task | pass | tokens | wall s |
|---|---|---:|---:|
| plot_explain | PASS | 829 | 52.7 |
| plot_edges | FAIL | 552 | 39.0 |
| plot_gray_info | FAIL | 566 | 39.2 |
| plot_verify | FAIL | 511 | 36.0 |
| calc_explain | PASS | 484 | 33.9 |
| remember_recall | PASS | 400 | 30.8 |
| workspace_notes | FAIL | 451 | 33.1 |
| workspace_python | FAIL | 895 | 55.0 |
| workspace_script | FAIL | 1668 | 90.4 |
| csv_stats | FAIL | 627 | 41.7 |
| template_csv_mean | FAIL | 578 | 39.2 |
| template_csv_plot | FAIL | 1174 | 67.8 |
| template_csv_filter | FAIL | 669 | 43.6 |
| template_json_count | FAIL | 447 | 33.5 |
| template_text_upper | FAIL | 691 | 44.7 |
| template_sum_numbers | FAIL | 521 | 36.9 |

## Root cause

The 13 failures all report
`protocol error: invalid JSON: no valid JSON object found`. The model does not
produce malformed JSON from the start; it generates a valid planner object and
then degenerates into a run of token 0 (`!`).

Instrumenting the exact `plot_edges` planner prompt (1,294 tokens):

- greedy decode matches CUDA token-for-token through step 85;
- at step 86 the logits become **NaN** on ROCm, so `argmax` returns 0;
- the run then loops on token 0.

The NaN persists with:

- `float16` and `bfloat16`;
- `install=baseline`, `fp32_resid`, `fp32_kv`, and `both`;
- SDPA and eager attention.

A benign 300-token story prompt runs to completion with finite logits, so the
failure is **prompt-specific** to the long planner prompt, not a general decode
bug.

## Implication

The ROCm HF lane is not a valid parity target as installed: its 3/16 reflects a
torch/ROCm numerical failure, not model or task quality. The CUDA HF lane
remains the reference (it passes the same `plot_edges` task locally).

## Options

1. Install a torch ROCm wheel validated for gfx1100 / ROCm 7.x, then re-run the
   HF baseline.
2. Try transformers 4.x for the HF lane; the ROCm failure is in the 5.18 +
   torch 2.5.1 stack.
3. Use `use_cache=False` for the HF lane (O(n^2), too slow for 16 tasks, but a
   correctness-only reference).

The Jotnar HIP lane is unaffected in principle: it uses its own f32 KV and
kernels, not torch.
