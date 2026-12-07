# HIP agent lane — v2.6 (harness startup fix)

Status: 2026-12-07. **Faster than CUDA v3.2 on the suite wall** (0.894×) and
per generated token. Model unchanged from v2.5.1.

| field | value |
|---|---|
| version | **hip-agent-v2.6** |
| tag | **`qwen7b-agent-jotnar-hip-v2.6`** |
| host | mintsession2, 192.168.1.195 |
| GPU | Radeon RX 7900 XTX (gfx1100) |
| task suite | Qwen agent v9, 16 tasks |
| result | **16/16 passed** |
| total wall | **430.4 s** (7.2 min) |
| aggregate | **25.91 tok/s** |

## What changed from v2.5.1

No model or listing change. The per-task harness startup was 5.3 s because
`prompt_loop.py` imported torch, transformers, `precision_probe` and
`sample_text`, then loaded `AutoTokenizer` — before `t_start`, in every task
process. The Jotnar client only needs to **decode** tokens.

- `model_paths.py`: `SNAP` with no torch/transformers.
- `prompt_loop.py`: lazy HF imports; the Jotnar client uses
  `tokenizers.Tokenizer.from_file(SNAP/tokenizer.json)`; `sample_text` only
  in queue mode; the HF `generate_stream` imports torch/`pos_ids` locally.
- `jotnar_agent_service.py`: `SNAP` from `model_paths`.
- `jotnar_backend.py`: profile counters in `stats()`.

Measured: `import prompt_loop` **4.99 s → 0.03 s**; startup **5.3 s → ~0.4 s**
per task. See `../PROFILE.md`.

## Results

| task | CUDA v3.2 s | HIP v2.5.1 s | HIP v2.6 s | v2.6/CUDA |
|---|---:|---:|---:|---:|
| plot_explain | 31.0 | 32.6 | 29.2 | 0.94× |
| plot_edges | 34.9 | 36.5 | 32.0 | 0.92× |
| plot_gray_info | 38.8 | 40.1 | 35.0 | 0.90× |
| plot_verify | 29.9 | 31.5 | 26.6 | 0.89× |
| calc_explain | 16.8 | 21.0 | 16.2 | 0.96× |
| remember_recall | 15.0 | 18.7 | 13.8 | 0.92× |
| workspace_notes | 21.3 | 23.9 | 18.9 | 0.89× |
| workspace_python | 29.9 | 33.0 | 28.1 | 0.94× |
| workspace_script | 63.3 | 59.4 | 54.4 | 0.86× |
| csv_stats | 22.9 | 24.9 | 20.0 | 0.87× |
| template_csv_mean | 27.9 | 29.3 | 24.3 | 0.87× |
| template_csv_plot | 36.4 | 37.4 | 32.5 | 0.89× |
| template_csv_filter | 33.2 | 33.7 | 28.8 | 0.87× |
| template_json_count | 27.6 | 28.9 | 23.9 | 0.87× |
| template_text_upper | 24.3 | 26.4 | 21.5 | 0.88× |
| template_sum_numbers | 28.5 | 30.1 | 25.2 | 0.88× |

- **16/16 passed.**
- HIP v2.6: 11,150 tokens / 430.4 s / **25.91 tok/s**.
- HIP v2.5.1: 11,104 tokens / 507.4 s / 21.88 tok/s.
- CUDA v3.2: 11,152 tokens / 481.7 s / 23.15 tok/s.
- **Wall**: HIP is **0.894×** CUDA, i.e. **1.12× faster**.
- **Generate**: HIP **38.00 ms/token** vs CUDA
  **39.16 ms/token** — 1.03× faster.
- Startup: **6.7 s** (was 84.8 s).

## Wall decomposition (instrumented, v2.6)

| component | s | share |
|---|---:|---:|
| model decode | 367.1 | 85.3% |
| model prefill | 52.9 | 12.3% |
| per-task startup | 6.7 | 1.6% |
| tools / agent | 3.7 | 0.9% |
| **wall** | **430.4** | 100% |

Decode: 11,077 steps, **33.1 ms/token**, average context **1,155** (max
2,057). Prefill: 73 calls, 725 ms, average prompt 999.

## Why this is 25.9 tok/s and not 40–60

The “57” was a **short-context, decode-only** CUDA number (L=0, 18.2 ms). The
suite reads 14.2 GB of weights per token; at the practical 570 GB/s that is
24.9 ms → 40 tok/s even at L=0, and the suite averages L=1,155 (33.1 ms → 30
tok/s). Prefill adds 12%; startup+tools add 2.5%. See `../PROFILE.md` for the
full breakdown and the three tok/s measures.

## Agreement classes

Unchanged from v2.5.1: f16 GEMM output, f16 KV, GEMV split-K order. The
decode attention is bit-identical to v2.4. The startup fix does not touch the
model, listings, or tokenizer encoding.

## Correctness

- 16/16 tasks; H1 prefill 12095 → decode 13; subset 2/2 (calc 16.1 s,
  recall 13.6 s); 108 library tests pass.
- The v2.5.1 identity check still holds (same model binaries).

## Remaining levers

- Decode base at L=0: 24.9 ms vs CUDA 18.2; ~570 vs ~780 GB/s.
- Prefill: at CUDA parity per call (403/1088 vs 378/1077 ms).
- Long context is already faster than CUDA (L=2000 38.2 vs 47.8 ms).

## Reproduce

```sh
cd ~/jotnar
export QWEN_BACKEND=jotnar \
       JOTNAR_RUN=$HOME/jotnar/runs/agent-jotnar \
       JOTNAR_IO=$HOME/jotnar_io \
       JOTNAR_EMB=$HOME/jotnar_emb.npy \
       JOTNAR_PREFILL=$HOME/jotnar/runs/agent-prefill \
       JOTNAR_PREFILL_1024=$HOME/jotnar/runs/agent-prefill-1024 \
       JOTNAR_PREFILL_IO_1024=$HOME/prefill1024_io \
       JOTNAR_PREFILL_IO_2048=$HOME/jotnar_io
~/jotnar-venv/bin/python bridge/qwen7b-l0-mlp/agent_tasks.py
```

`listings/` is unchanged from v2.5.1; the model binaries are the same.

## Boundaries

- Task outcomes and artifacts, not logits.
- CUDA v3.2 (RTX 3090 Ti) is the reference; the ROCm HF lane is not (NaN).
- f16 GEMM, f16 KV, split-K order are agreement classes; not bit-exact vs
  CUDA. The decode attention is bit-identical to v2.4.
