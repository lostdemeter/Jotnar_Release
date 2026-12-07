# HIP agent lane — v2.5 freeze

Status: frozen 2026-12-06. HIP speed baseline: **1.04× from CUDA v3.2 on the
wall, faster per generated token.**

| field | value |
|---|---|
| version | **hip-agent-v2.5** |
| tag | **`qwen7b-agent-jotnar-hip-v2.5`** |
| code state | `61fc620` |
| host | mintsession2, 192.168.1.195 |
| GPU | Radeon RX 7900 XTX (gfx1100, Navi31) |
| system ROCm | 7.2.4 (`/opt/rocm-7.2.4`), hipcc 7.2 |
| task suite | Qwen agent v9, 16 tasks |
| result | **16/16 passed** |
| total wall | **500.0 s** (8.3 min) |
| aggregate | **22.30 tok/s** |

## Correctness

- v9 agent suite: **16/16**.
- H1 fused decode: prefill **12095** → decode **13**.
- 2-task subset: 2/2 (calc 20.8 s, recall 18.4 s).
- `cargo test --lib`: **108 passed**.
- The subset exercises full attention tiles; H1 alone only reaches the
  `<8`-token partial tile.
- The suite checks task outcomes and artifacts, not logits.

## Performance

| metric | HIP v2.4 | **HIP v2.5** | CUDA v3.2 |
|---|---:|---:|---:|
| total wall | 595.9 s | **500.0 s** | 481.7 s |
| aggregate | 18.57 tok/s | **22.30 tok/s** | 23.15 tok/s |
| tokens | 11,067 | **11,150** | 11,152 |
| generate ms/token | 46.19 | **37.24** | 39.16 |
| vs CUDA (wall) | 1.24× | **1.038×** | — |
| vs v2.4 (wall) | — | **1.19×** faster | — |
| vs CUDA (generate) | 1.18× slower | **1.05× faster** | — |

The token counts are effectively equal (11,150 vs 11,152), so the wall
comparison is fair. HIP's decode generation is faster per token than the
RTX 3090 Ti lane; the residual wall gap is the L=0 base and host/agent time.

| frame | CUDA v3.2 | HIP v2.4 | **HIP v2.5** | v2.5/CUDA |
|---|---:|---:|---:|---:|
| prefill S=1024 | 378 ms | 403 ms | 403 ms | 1.07× |
| prefill S=2048 | 1077 ms | 1088 ms | 1088 ms | 1.01× |
| decode L=0 | 18.2 ms | 24.8 ms | **24.9 ms** | 1.37× |
| decode L=512 | — | 32.0 ms | **28.0 ms** | — |
| decode L=1024 | — | 39.1 ms | **31.1 ms** | — |
| decode L=2000 | 47.8 ms | 52.7 ms | **37.0 ms** | **0.77×** |

Service: 73 requests, 72,947 prompt tokens, 73 prefill frames, 11,150 decode
frames, 72,874 saved prefill frames. Tier split: S=1024 41, S=2048 32.

## What ran

- f16-output GEMM for the prefill (`CONFIG gemm_f16_out 1`) and flash
  attention.
- Cooperative `QWEN_LAYER` decode with f16 KV and the per-shape GEMV
  (2-wide WQKV/WO; 8-wide WGU/WDOWN/HEAD).
- **Tiled decode attention**: eight-token K/V tiles, 16-byte `uint4` loads,
  block softmax, `exp2f`.
- Two-tier prefill, IPC, arena, serve.

## Agreement classes

- f16 GEMM output (prefill); f16 KV; GEMV split-K order (v2.4).
- **Block softmax + `exp2f`** (new): f32 rounding differs from v2.4's serial
  `expf` online softmax. The weighted token set is identical; not bit-exact.
- Decode activations and accumulation remain f32; not bit-exact vs CUDA.
- Task outcomes and artifacts validate, not logits.

## Remaining gap

- **Decode base** (L=0): 24.9 vs 18.2 ms. GEMV ~570 GB/s vs ~780 on the
  3090 Ti; torch's f16 GEMV on this card is 662.
- **Host/agent**: the short tasks (calc/recall) are 1.23–1.24×; their wall is
  dominated by non-GPU work.
- Prefill is at parity (1.01–1.07×).
- Long-context decode is now faster than the CUDA lane (0.77× at L=2000).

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
- Wall/token counts are effectively equal; no stop-point correction needed.

## Next

1. Decode base: GEMV bandwidth (torch 662 GB/s reference; ~570 now).
2. Host/agent overhead on the short tasks.
