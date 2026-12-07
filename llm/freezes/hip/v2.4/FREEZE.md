# HIP agent lane — v2.4 freeze

Status: frozen 2026-12-06. HIP speed baseline: f16 GEMM, f16 KV, tuned GEMV.

| field | value |
|---|---|
| version | **hip-agent-v2.4** |
| tag | **`qwen7b-agent-jotnar-hip-v2.4`** |
| code state | `d288934` |
| host | mintsession2, 192.168.1.195 |
| GPU | Radeon RX 7900 XTX (gfx1100, Navi31) |
| system ROCm | 7.2.4 (`/opt/rocm-7.2.4`), hipcc 7.2 |
| task suite | Qwen agent v9, 16 tasks |
| result | **16/16 passed** |
| total wall | **595.9 s** (9.9 min) |
| aggregate | **18.57 tok/s** |

## Correctness

- v9 agent suite: **16/16**.
- H1 fused decode: prefill **12095** → decode **13**.
- 2-task subset: 2/2 (calc 23.1 s, recall 20.4 s).
- `cargo test --lib`: **108 passed**.
- The suite checks task outcomes and artifacts, not logits.

## Performance

| metric | HIP v2.3 | **HIP v2.4** | CUDA v3.2 |
|---|---:|---:|---:|
| total wall | 632.5 s | **595.9 s** | 481.7 s |
| aggregate | 17.63 tok/s | **18.57 tok/s** | 23.15 tok/s |
| generate ms/token | 49.1 | **46.2** | 39.2 |
| vs CUDA (wall) | 1.31× | **1.24×** | — |
| vs v2.3 (per-token) | — | **1.06×** faster | — |

The v2.4 suite generated 11,067 tokens vs 11,152 in v2.3: the f16 KV rounding
and the new split-K reduction order move a few greedy stop points, so the wall
counts are not directly comparable. Per generated token, v2.4 is 1.06× faster.

| frame | CUDA v3.2 | HIP v2.3 | **HIP v2.4** | v2.4/CUDA |
|---|---:|---:|---:|---:|
| prefill S=1024 | 378 ms | 402 ms | 403 ms | 1.07× |
| prefill S=2048 | 1077 ms | 1088 ms | 1088 ms | 1.01× |
| decode L=0 | 18.2 ms | 27.6 ms | **24.8 ms** | 1.36× |
| decode L=2000 | 47.8 ms | 56.3 ms | **52.7 ms** | 1.10× |

Service: 72 requests, 72,706 prompt tokens, 72 prefill frames, 11,067 decode
frames, 72,634 saved prefill frames. Tier split: S=1024 40, S=2048 32.

## What ran

- f16-output GEMM for the prefill (`CONFIG gemm_f16_out 1`).
- Flash-style `QWEN_ATTN` prefill.
- Cooperative `QWEN_LAYER` decode with the GQA attention.
- **f16 KV cache**: `k_qwen_layer_f16`, `k_kv_store_h`, half-sized IPC cache.
- **Per-shape GEMV**: 2-wide split 32 for WQKV/WO; 8-wide `uint4` split 8 for
  WGU and split 48 for WDOWN; `k_gemv_h8` split 2 for HEAD.
- Two-tier prefill, IPC, arena, serve.

## Agreement classes

- **f16 GEMM output** (prefill): each GEMM result is rounded to f16, then
  widened to f32.
- **f16 KV** (new): prompt/decoded K/V are rounded to f16 before attention.
- **GEMV split order** (new): decode partial sums use different split-K
  boundaries, so f32 accumulation is not bit-identical to v2.3.
- Decode activations and accumulation remain f32.
- Not bit-exact against v2.3 or CUDA; the task suite validates outcomes.

## Remaining gap

- **Decode base**: ~6.6 ms/frame behind CUDA. Effective GEMV ~570 GB/s vs
  ~780 on the 3090 Ti; torch's f16 GEMV on this 7900 XTX is 662.
- **Long context**: `d_gqa_attn` is latency-bound (4 blocks, serial token loop,
  two barriers/token). f16 KV removes ~3%; tiling/prefetch is the real lever.
- **Host/agent**: ~34 s of the wall.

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

The exact v2.4 listings are in `listings/`; `decode.asm`,
`prefill1024.asm`, `prefill2048.asm` are built with `gemm_f16_out 1` and
`KV_F16=1`. `h1_*` is the TMAX=32/S=16 token check.

## Boundaries

- Task outcomes and artifacts, not logits.
- CUDA v3.2 (RTX 3090 Ti) is the reference; the ROCm HF lane is not (NaN).
- f16 KV and the GEMV split order are new agreement classes.
- The wall/token-count difference is stop-string movement, not a task change.

## Next

1. Tiled/prefetched decode attention (the latency-bound long-context lever).
2. Any remaining GEMV bandwidth (torch 662 GB/s reference).
