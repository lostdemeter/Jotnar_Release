# HIP agent lane — v2.5.1 freeze

Status: frozen 2026-12-06/07. HIP speed baseline with the tiled load and the
**bit-identical v2.4 attention**. 1.053× from CUDA v3.2 on the wall, faster
per generated token.

| field | value |
|---|---|
| version | **hip-agent-v2.5.1** |
| tag | **`qwen7b-agent-jotnar-hip-v2.5.1`** |
| code state | `8498bdf` |
| host | mintsession2, 192.168.1.195 |
| GPU | Radeon RX 7900 XTX (gfx1100, Navi31) |
| system ROCm | 7.2.4 (`/opt/rocm-7.2.4`), hipcc 7.2 |
| task suite | Qwen agent v9, 16 tasks |
| result | **16/16 passed** |
| total wall | **507.4 s** (8.5 min) |
| aggregate | **21.88 tok/s** |

## Correctness

- v9 agent suite: **16/16**.
- H1 fused decode: prefill **12095** → decode **13**.
- 2-task subset: 2/2 (calc 21.0 s, recall 18.5 s).
- `cargo test --lib`: **108 passed**.
- **Deterministic identity**: rebuilt the v2.4 decoder from
  `qwen7b-agent-jotnar-hip-v2.4`, ran a 40-token prompt with 24 greedy tokens
  on both; token IDs are identical (`identity.txt`).
- The suite checks task outcomes and artifacts, not logits.

## Performance

| metric | HIP v2.4 | HIP v2.5 | **HIP v2.5.1** | CUDA v3.2 |
|---|---:|---:|---:|---:|
| total wall | 595.9 s | 500.0 s | **507.4 s** | 481.7 s |
| aggregate | 18.57 tok/s | 22.30 tok/s | **21.88 tok/s** | 23.15 tok/s |
| tokens | 11,067 | 11,150 | **11,104** | 11,152 |
| generate ms/token | 46.19 | 37.24 | **38.06** | 39.16 |
| vs CUDA (wall) | 1.24× | 1.038× | **1.053×** | — |
| vs CUDA (generate) | 1.18× slower | 1.05× faster | **1.03× faster** | — |

v2.5.1 vs v2.5: 1.015× wall / 1.022× per token. The serial `expf` update
costs ~1.2 ms at L=2000 and removes the block-softmax/`exp2f` class.

The suite token counts are not a bit-identity oracle: agent tool outputs
contain wall-clock timestamps and paths, so the contexts differ between runs.
The deterministic decode comparison is the identity proof.

| frame | CUDA v3.2 | HIP v2.4 | HIP v2.5 | **HIP v2.5.1** |
|---|---:|---:|---:|---:|
| prefill S=1024 | 378 ms | 403 ms | 403 ms | 403 ms |
| prefill S=2048 | 1077 ms | 1088 ms | 1088 ms | 1088 ms |
| decode L=0 | 18.2 ms | 24.8 ms | 24.9 ms | 24.9 ms |
| decode L=512 | — | 32.0 ms | 28.0 ms | 28.3 ms |
| decode L=1024 | — | 39.1 ms | 31.1 ms | 31.7 ms |
| decode L=2000 | 47.8 ms | 52.7 ms | 37.0 ms | **38.2 ms** |

Service: 73 requests, 72,947 prompt tokens, 73 prefill frames, 11,104 decode
frames, 72,874 saved prefill frames. Tier split: S=1024 41, S=2048 32.

## What ran

- f16-output GEMM for the prefill (`CONFIG gemm_f16_out 1`) and flash
  attention.
- Cooperative `QWEN_LAYER` decode with f16 KV and the per-shape GEMV
  (2-wide WQKV/WO; 8-wide WGU/WDOWN/HEAD).
- **Tiled load, serial softmax**: eight-token K/V tiles with 16-byte `uint4`
  loads, then the v2.4 per-token `expf` online update.
- Two-tier prefill, IPC, arena, serve.

## Agreement classes

- f16 GEMM output (prefill); f16 KV; GEMV split-K order — the v2.4 classes.
- **No new attention class**: the decode attention is bit-identical to v2.4.
  The `uint4` load only changes staging; the arithmetic order is unchanged.
- Decode activations and accumulation remain f32; not bit-exact vs CUDA.

## Remaining gap

- **Decode base** at L=0: 24.9 vs 18.2 ms. GEMV ~570 GB/s vs ~780 on the
  3090 Ti; torch's f16 GEMV on this card is 662.
- **Host/agent** on the short tasks (calc/recall ~1.25×).
- Prefill at parity (1.01–1.07×).
- Long context is faster than the CUDA lane (38.2 vs 47.8 ms at L=2000).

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

## Next

1. Decode base GEMV bandwidth (torch 662 GB/s reference; ~570 now).
2. Host/agent overhead on the short tasks.
