# HIP agent lane — v2.5.1 (bit-identical attention)

Status: 2026-12-06/07. HIP speed baseline with the tiled load and the v2.4
serial softmax. **1.053× from CUDA v3.2 on the wall, faster per generated
token.**

| field | value |
|---|---|
| version | **hip-agent-v2.5.1** |
| tag | **`qwen7b-agent-jotnar-hip-v2.5.1`** |
| host | mintsession2, 192.168.1.195 |
| GPU | Radeon RX 7900 XTX (gfx1100) |
| task suite | Qwen agent v9, 16 tasks |
| result | **16/16 passed** |
| total wall | **507.4 s** (8.5 min) |
| aggregate | **21.88 tok/s** |

## What changed from v2.5

v2.5's attention used an eight-token **block softmax** and `exp2f`, which
changed f32 rounding. v2.5.1 keeps the eight-token **16-byte `uint4` K/V
load** (value-preserving) but restores the serial per-token online update
with `expf`, exactly as v2.4:

```c
for j < nt:
  s = dot(q, k_j); mn = max(m, s);
  alpha = expf(m - mn); e = expf(s - mn);
  l = l*alpha + e;
  ov = ov*alpha + e*v_j;
  m = mn;
```

The tile only changes where K/V are staged, not the arithmetic order. The
decode attention is therefore **bit-identical to v2.4**.

Verified by rebuilding the v2.4 decoder from its tag and running the same
40-token prompt with 24 greedy tokens on both: token IDs are **IDENTICAL**
(`identity.txt`). Code inspection confirms the update body is textually the
same modulo `kvsh` → `ks`.

## Results

| task | CUDA v3.2 s | HIP v2.4 s | HIP v2.5 s | HIP v2.5.1 s | v2.5.1/CUDA |
|---|---:|---:|---:|---:|---:|
| plot_explain | 31.0 | 39.6 | 33.6 | 32.6 | 1.05× |
| plot_edges | 34.9 | 43.1 | 35.8 | 36.5 | 1.05× |
| plot_gray_info | 38.8 | 44.2 | 39.2 | 40.1 | 1.03× |
| plot_verify | 29.9 | 37.2 | 31.1 | 31.5 | 1.05× |
| calc_explain | 16.8 | 23.1 | 20.8 | 21.0 | 1.25× |
| remember_recall | 15.0 | 20.5 | 18.5 | 18.7 | 1.25× |
| workspace_notes | 21.3 | 27.2 | 23.5 | 23.9 | 1.12× |
| workspace_python | 29.9 | 38.0 | 32.5 | 33.0 | 1.10× |
| workspace_script | 63.3 | 74.2 | 58.0 | 59.4 | 0.94× |
| csv_stats | 22.9 | 29.0 | 24.5 | 24.9 | 1.09× |
| template_csv_mean | 27.9 | 34.6 | 28.8 | 29.3 | 1.05× |
| template_csv_plot | 36.4 | 44.6 | 36.7 | 37.4 | 1.03× |
| template_csv_filter | 33.2 | 40.6 | 33.1 | 33.7 | 1.02× |
| template_json_count | 27.6 | 34.0 | 28.3 | 28.9 | 1.05× |
| template_text_upper | 24.3 | 30.5 | 26.0 | 26.4 | 1.09× |
| template_sum_numbers | 28.5 | 35.5 | 29.6 | 30.1 | 1.06× |

- **16/16 passed.**
- HIP v2.5.1: 11,104 tokens / 507.4 s / **21.88 tok/s**.
- HIP v2.5: 11,150 tokens / 500.0 s / 22.30 tok/s.
- HIP v2.4: 11,067 tokens / 595.9 s / 18.57 tok/s.
- CUDA v3.2: 11,152 tokens / 481.7 s / 23.15 tok/s.
- **Wall**: HIP is **1.053×** from CUDA.
- **Generate**: HIP **38.06 ms/token** vs CUDA
  **39.16 ms/token** — HIP is **1.029× faster**.
- v2.5.1 vs v2.5: 1.015× wall, 1.022× per token;
  the serial `expf` update costs ~1.2 ms at L=2000 and removes the new class.

The suite token counts are not a bit-identity oracle: the agent tools include
wall-clock timestamps and paths in their outputs, so the contexts differ
between runs (v2.4 11,067 vs v2.5.1 11,104 tokens). The deterministic
decode test above is the identity proof.

## Controlled frame times

| frame | CUDA v3.2 | HIP v2.4 | HIP v2.5 | **HIP v2.5.1** |
|---|---:|---:|---:|---:|
| prefill S=1024 | 378 ms | 403 ms | 403 ms | 403 ms |
| prefill S=2048 | 1077 ms | 1088 ms | 1088 ms | 1088 ms |
| decode L=0 | 18.2 ms | 24.8 ms | 24.9 ms | 24.9 ms |
| decode L=512 | — | 32.0 ms | 28.0 ms | 28.3 ms |
| decode L=1024 | — | 39.1 ms | 31.1 ms | 31.7 ms |
| decode L=2000 | 47.8 ms | 52.7 ms | 37.0 ms | **38.2 ms** |

## Agreement classes

- f16 GEMM output (prefill); f16 KV; GEMV split-K order — the v2.4 classes.
- **No new attention class**: the decode attention is bit-identical to v2.4.
- Decode activations and accumulation remain f32; not bit-exact vs CUDA.

## Correctness

- 16/16 tasks; H1 prefill 12095 → decode 13; subset 2/2 (calc 21.0 s,
  recall 18.5 s); 108 library tests pass.
- Deterministic identity: v2.4 vs v2.5.1, 24 tokens, exact.

## Remaining gap

- Decode base at L=0: 24.9 vs 18.2 ms (GEMV ~570 GB/s vs ~780).
- Host/agent on the short tasks (calc/recall ~1.25×).
- Prefill at parity (1.01–1.07×).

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

`listings/` holds the exact v2.5.1 listings; `h1_*` is the TMAX=32/S=16 token
check; `identity.txt` is the v2.4 comparison.

## Boundaries

- Task outcomes and artifacts, not logits.
- CUDA v3.2 (RTX 3090 Ti) is the reference; the ROCm HF lane is not (NaN).
- f16 GEMM, f16 KV, split-K order are agreement classes; not bit-exact vs
  CUDA. The decode attention itself is bit-identical to v2.4.
