# HIP agent lane — v2.6 freeze

Status: frozen 2026-12-07. **Faster than CUDA v3.2 on the suite wall**
(0.894×) and per generated token. Model unchanged from v2.5.1.

| field | value |
|---|---|
| version | **hip-agent-v2.6** |
| tag | **`qwen7b-agent-jotnar-hip-v2.6`** |
| code state | `2cb9994` |
| host | mintsession2, 192.168.1.195 |
| GPU | Radeon RX 7900 XTX (gfx1100, Navi31) |
| system ROCm | 7.2.4 (`/opt/rocm-7.2.4`), hipcc 7.2 |
| task suite | Qwen agent v9, 16 tasks |
| result | **16/16 passed** |
| total wall | **430.4 s** (7.2 min) |
| aggregate | **25.91 tok/s** |

## Correctness

- v9 agent suite: **16/16**.
- H1 fused decode: prefill **12095** → decode **13**.
- 2-task subset: 2/2 (calc 16.1 s, recall 13.6 s).
- `cargo test --lib`: **108 passed**.
- Model binaries and listings are unchanged from v2.5.1; the v2.5.1
  deterministic identity check (v2.4 vs v2.5.1, 24 greedy tokens) still
  applies. The startup fix does not touch encoding or the model.

## Performance

| metric | HIP v2.5.1 | **HIP v2.6** | CUDA v3.2 |
|---|---:|---:|---:|
| total wall | 507.4 s | **430.4 s** | 481.7 s |
| aggregate | 21.88 tok/s | **25.91 tok/s** | 23.15 tok/s |
| tokens | 11,104 | **11,150** | 11,152 |
| generate ms/token | 38.06 | **38.00** | 39.16 |
| per-task startup | 84.8 s | **6.7 s** | 45.0 s |
| vs CUDA (wall) | 1.053× | **0.894×** | — |
| vs CUDA (generate) | 0.972× | **0.970×** | — |

The wall is now **11% faster than the CUDA v3.2 lane**; generation is 3%
faster per token. Token counts differ by 2 (11,150 vs 11,152), so the
comparison is fair.

## Wall decomposition (instrumented)

| component | s | share |
|---|---:|---:|
| model decode | 367.1 | 85.3% |
| model prefill | 52.9 | 12.3% |
| per-task startup | 6.7 | 1.6% |
| tools / agent | 3.7 | 0.9% |
| **wall** | **430.4** | 100% |

- Decode: 11,077 steps, **33.1 ms/token**, average context **1,155**
  (max 2,057).
- Prefill: 73 calls, 725 ms average, average prompt 999 tokens.
- Startup: **0.4 s/task** (was 5.3). `import prompt_loop` 4.99 s → 0.03 s.
- Tools: <1%. The agent loop is not the cost.

| frame | CUDA v3.2 | HIP v2.5.1 | **HIP v2.6** |
|---|---:|---:|---:|
| prefill S=1024/2048 | 378/1077 ms | 403/1088 ms | 403/1088 ms |
| decode L=0 | 18.2 ms | 24.9 ms | 24.9 ms |
| decode L=2000 | 47.8 ms | 38.2 ms | 38.2 ms |

## Why 25.9 tok/s and not 40–60

The “57” was a short-context, decode-only CUDA number (L=0, 18.2 ms). The
suite reads 14.2 GB of weights per token; at the practical 570 GB/s that is
24.9 ms → 40 tok/s even at L=0, and the suite averages L=1,155 (33.1 ms →
30 tok/s). Prefill adds 12%, startup and tools 2.5%. `PROFILE.md` has the
full breakdown and the three tok/s measures.

## What changed

- `model_paths.py`: `SNAP` with no torch/transformers.
- `prompt_loop.py`: lazy HF imports; the Jotnar client decodes with
  `tokenizers.Tokenizer.from_file(SNAP/tokenizer.json)`; `sample_text` only
  in queue mode; the HF `generate_stream` imports torch/`pos_ids` locally.
- `jotnar_agent_service.py`: `SNAP` from `model_paths`.
- `jotnar_backend.py`: profile counters in `stats()`.
- `PROFILE.md`: the diagnostic and the measured decomposition.

The HF (`QWEN_BACKEND=hf`) path still imports torch/transformers inside its
branch and `generate_stream`; it was not exercised by this suite.

## Agreement classes

Unchanged from v2.5.1: f16 GEMM output, f16 KV, GEMV split-K order. The
decode attention is bit-identical to v2.4. The startup fix does not change
the model, listings, or tokenizer encoding.

## Remaining levers

- **Decode base** at L=0: 24.9 vs 18.2 ms; ~570 vs ~780 GB/s (torch 662).
- **Prefill**: at CUDA parity per call; 12% of the wall.
- Long context is already faster than CUDA (38.2 vs 47.8 ms at L=2000).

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

## Next

1. Decode base GEMV bandwidth (torch 662 GB/s reference; ~570 now).
2. Prefill is at parity; the remaining 12% is the same weight read.
