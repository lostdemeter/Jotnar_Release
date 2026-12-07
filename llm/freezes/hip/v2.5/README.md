# HIP agent lane — v2.5 (tiled decode attention)

Status: 2026-12-06. HIP speed baseline; **1.04× from CUDA v3.2 on the wall,
faster per generated token.**

| field | value |
|---|---|
| version | **hip-agent-v2.5** |
| tag | **`qwen7b-agent-jotnar-hip-v2.5`** |
| host | mintsession2, 192.168.1.195 |
| GPU | Radeon RX 7900 XTX (gfx1100) |
| task suite | Qwen agent v9, 16 tasks |
| result | **16/16 passed** |
| total wall | **500.0 s** (8.3 min) |
| aggregate | **22.30 tok/s** |

## What changed from v2.4

The decode attention (`d_gqa_attn_t`) now:

1. Loads a full eight-token K/V tile with **16-byte `uint4` loads** — 16
   threads per 128-half row, 128 threads for K and 128 for V.
2. Uses **block softmax** over the eight tokens: one max, one `exp2` rescale,
   and one `l`/`ov` update per tile instead of per token.
3. Uses `exp2f(x * log2e)` for the softmax exponentials.

A no-load diagnostic showed the old scalar loads were ~15 ms of the ~24.5 ms
attention at L=2000. See `../ATTN.md`.

## Results

| task | CUDA v3.2 s | HIP v2.4 s | HIP v2.5 s | v2.5/CUDA |
|---|---:|---:|---:|---:|
| plot_explain | 31.0 | 39.6 | 33.6 | 1.08× |
| plot_edges | 34.9 | 43.1 | 35.8 | 1.03× |
| plot_gray_info | 38.8 | 44.2 | 39.2 | 1.01× |
| plot_verify | 29.9 | 37.2 | 31.1 | 1.04× |
| calc_explain | 16.8 | 23.1 | 20.8 | 1.24× |
| remember_recall | 15.0 | 20.5 | 18.5 | 1.23× |
| workspace_notes | 21.3 | 27.2 | 23.5 | 1.10× |
| workspace_python | 29.9 | 38.0 | 32.5 | 1.09× |
| workspace_script | 63.3 | 74.2 | 58.0 | 0.92× |
| csv_stats | 22.9 | 29.0 | 24.5 | 1.07× |
| template_csv_mean | 27.9 | 34.6 | 28.8 | 1.03× |
| template_csv_plot | 36.4 | 44.6 | 36.7 | 1.01× |
| template_csv_filter | 33.2 | 40.6 | 33.1 | 1.00× |
| template_json_count | 27.6 | 34.0 | 28.3 | 1.03× |
| template_text_upper | 24.3 | 30.5 | 26.0 | 1.07× |
| template_sum_numbers | 28.5 | 35.5 | 29.6 | 1.04× |

- **16/16 passed.**
- HIP v2.5: 11,150 tokens / 500.0 s / **22.30 tok/s**.
- HIP v2.4: 11,067 tokens / 595.9 s / 18.57 tok/s.
- CUDA v3.2: 11,152 tokens / 481.7 s / 23.15 tok/s.
- **Wall**: HIP is **1.038×** from CUDA.
- **Generate**: HIP is **37.24 ms/token** vs CUDA
  **39.16 ms/token** — **1.05× faster** per generated token.
- Token counts are effectively equal (11,150 vs 11,152), so the wall
  comparison is fair.

## Controlled frame times

| frame | CUDA v3.2 | HIP v2.4 | **HIP v2.5** | v2.5/CUDA |
|---|---:|---:|---:|---:|
| prefill S=1024 | 378 ms | 403 ms | 403 ms | 1.07× |
| prefill S=2048 | 1077 ms | 1088 ms | 1088 ms | 1.01× |
| decode L=0 | 18.2 ms | 24.8 ms | **24.9 ms** | 1.37× |
| decode L=512 | — | 32.0 ms | **28.0 ms** | — |
| decode L=1024 | — | 39.1 ms | **31.1 ms** | — |
| decode L=2000 | 47.8 ms | 52.7 ms | **37.0 ms** | **0.77×** |

The base (L=0) is still the HIP disadvantage: the GEMV at ~570 GB/s vs
~780 on the 3090 Ti. But the long-context decode is now **faster than the
CUDA lane** (37.0 vs 47.8 ms at L=2000), which is why the suite wall closes
to 1.04×.

## Agreement classes

- f16 GEMM output (prefill); f16 KV; GEMV split order (v2.4).
- **New**: block softmax and `exp2f` change f32 rounding relative to v2.4's
  serial `expf` online softmax. The weighted token set is identical; the
  result is not bit-identical to v2.4.
- Decode activations and accumulation remain f32; not bit-exact vs CUDA.
- Task outcomes and artifacts validate, not logits.

## Correctness

- 16/16 tasks; H1 prefill 12095 → decode 13; 2-task subset 2/2
  (calc 20.8 s, recall 18.4 s); 108 library tests pass.
- The subset exercises full tiles; H1 alone only exercises the <8-token tail.

## Remaining gap

- **Decode base**: 24.9 vs 18.2 ms at L=0. The GEMV is ~570 GB/s; torch's
  f16 GEMV on this card is 662.
- **Host/agent**: the short tasks (calc/recall) are 1.23–1.24×; their wall is
  dominated by non-GPU work.
- Prefill is at parity (1.01–1.07×).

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

The exact listings are in `listings/`; `h1_*` is the TMAX=32/S=16 token check.

## Boundaries

- Task outcomes and artifacts, not logits.
- CUDA v3.2 (RTX 3090 Ti) is the reference; the ROCm HF lane is not (NaN).
- f16 GEMM, f16 KV, split-K order, block softmax/`exp2f` are agreement
  classes; not bit-exact.
