# HIP agent lane — v2.0 (cooperative megakernel)

Status: 2026-12-06. Speed baseline. Functional parity retained.

| field | value |
|---|---|
| version | **hip-agent-v2.0** |
| tag | **`qwen7b-agent-jotnar-hip-v2.0`** |
| host | mintsession2, 192.168.1.195 |
| GPU | Radeon RX 7900 XTX (gfx1100) |
| ROCm | 7.2.4, hipcc 7.2 |
| task suite | Qwen agent v9, 16 tasks |
| result | **16/16 passed** |
| total wall | **1123.2 s** (18.7 min) |
| aggregate | **9.92 tok/s** |

## What changed from v1.1

The decode now uses the cooperative `QWEN_LAYER` op: one kernel per layer with
`grid.sync()` between RMSNorm, QKV GEMV, RoPE/KV/attention, WO GEMV, residual,
RMSNorm, WGU GEMV, SwiGLU, WDOWN GEMV, and the final residual. Split-K partials
are written to a workspace and reduced in a phase. This removes the drain
between the ~140 small serial kernels.

## Results

| task | CUDA v3 s | HIP v1.1 s | HIP v2.0 s | v2.0/v1.1 |
|---|---:|---:|---:|---:|
| plot_explain | 44.8 | 84.5 | **68.3** | 1.24× |
| plot_edges | 58.1 | 101.8 | **84.9** | 1.20× |
| plot_gray_info | 62.7 | 111.2 | **92.5** | 1.20× |
| plot_verify | 46.4 | 83.6 | **69.3** | 1.21× |
| calc_explain | 23.3 | 45.0 | **35.7** | 1.26× |
| remember_recall | 21.2 | 40.0 | **32.3** | 1.24× |
| workspace_notes | 36.1 | 62.0 | **52.1** | 1.19× |
| workspace_python | 44.8 | 82.7 | **67.1** | 1.23× |
| workspace_script | 100.2 | 178.9 | **149.4** | 1.20× |
| csv_stats | 38.2 | 66.1 | **55.6** | 1.19× |
| template_csv_mean | 44.3 | 78.6 | **65.5** | 1.20× |
| template_csv_plot | 57.9 | 102.3 | **85.7** | 1.19× |
| template_csv_filter | 50.6 | 91.7 | **75.9** | 1.21× |
| template_json_count | 43.8 | 77.4 | **64.6** | 1.20× |
| template_text_upper | 39.7 | 69.3 | **58.0** | 1.19× |
| template_sum_numbers | 44.8 | 80.0 | **66.3** | 1.21× |

- **16/16 passed.**
- HIP v2.0: 11,146 tokens / 1123.2 s / **9.92 tok/s**.
- HIP v1.1: 1355.1 s / 8.23 tok/s; **1.21×** faster.
- CUDA v3: 11,148 tokens / 756.9 s / 14.73 tok/s; HIP is
  **1.48×** slower (was 1.79×).
- Decode frame: 46.4 ms → **29.3 ms** (CUDA 18.4 ms; 1.59×).
- Tier split: S=1024 41, S=2048 32.

## Where the remaining gap is

| component | CUDA v3 | HIP v2.0 | ratio |
|---|---:|---:|---:|
| generation (`gen_s` sum) | 711.1 s | 1038.0 s | 1.46× |
| prefill + overhead | 45.8 s | 85.2 s | 1.86× |
| wall | 756.9 s | 1123.2 s | 1.48× |

The decode is now 1.59× and the prefill 1.13×; the remaining wall gap includes
host/agent overhead and the prefill, not just the model kernels.

## Correctness

- 16/16 tasks.
- Fused decode token check: prefill 12095 → decode 13.
- The suite checks task outcomes and artifacts, not logits.

## Open before a formal freeze

- `QWEN_LAYER` has **no interpreter form or capability witness** yet; the HIP
  emitter is the only lowering. This must be closed for the Jotnar contract.
- KV append is an in-place side effect on the shared KC/VC (matches the emitted
  `KV_APPEND`, not modeled by an interpreter).
- The prefill is still the unfused op graph (near parity).
- Qwen2-7B shapes are compile-time in the layer kernel.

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

Generate the fused decode with `KV_FUSED_LAYER=1` in
`scripts/gen_decode_merged.py`.
