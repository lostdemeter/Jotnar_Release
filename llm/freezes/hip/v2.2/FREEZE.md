# HIP agent lane — v2.2 freeze

Status: frozen 2026-12-06. HIP speed baseline with the GQA decode and flash
prefill.

| field | value |
|---|---|
| version | **hip-agent-v2.2** |
| tag | **`qwen7b-agent-jotnar-hip-v2.2`** |
| code state | `22f5f22` |
| host | mintsession2, 192.168.1.195 |
| GPU | Radeon RX 7900 XTX (gfx1100, Navi31) |
| system ROCm | 7.2.4 (`/opt/rocm-7.2.4`), hipcc 7.2 |
| task suite | Qwen agent v9, 16 tasks |
| result | **16/16 passed** |
| total wall | **699.8 s** (11.7 min) |
| aggregate | **15.94 tok/s** |

## Correctness

- v9 agent suite: **16/16**.
- Fused decode: prefill **12095** → decode **13**.
- 2-task subset: 2/2.
- The suite checks task outcomes and artifacts, not logits.

## Performance

| metric | HIP v2.1 | **HIP v2.2** | CUDA v3.2 |
|---|---:|---:|---:|
| total wall | 952.3 s | **699.8 s** | 481.7 s |
| aggregate | 11.71 tok/s | **15.94 tok/s** | 23.15 tok/s |
| vs v2.1 | — | **1.36×** faster | — |
| vs CUDA | 1.74× | **1.45×** slower | — |

| frame | CUDA v3.2 | HIP v2.2 | ratio |
|---|---:|---:|---:|
| decode pos 0 (GEMV base) | 18.2 ms | 27.7 ms | 1.52× |
| decode pos 781 | 29.2 ms | 38.9 ms | 1.33× |
| decode pos 2000 | 47.8 ms | 56.3 ms | 1.18× |
| prefill S=1024 | 378 ms | 1023 ms | 2.71× |
| prefill S=2048 | 1077 ms | 2378 ms | 2.21× |

Service: 73 requests, 72,947 prompt tokens, 73 prefill frames, 11,152 decode
frames, 72,874 saved prefill frames. Tier split: S=1024 41, S=2048 32.

## What ran

- Cooperative `QWEN_LAYER` decode (v2.0) with the **GQA-shared one-pass
  attention**: 4 blocks (one per KV head), 7 warps each, K/V row loaded once
  per step, online softmax.
- Flash-style `QWEN_ATTN` prefill (v2.1).
- Two-tier prefill, IPC, arena, serve.

## Remaining gap

- Decode pos 0 is 1.52× CUDA: the per-layer GEMV base and the grid syncs.
- Prefill GEMM ~2.2× at S=2048: `hipblasGemmEx` ~17 vs ~32 TFLOP/s.
- Long-context attention is now 1.18× at pos 2000.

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

## Boundaries

- Task outcomes, not logits; one prompt sequence per task.
- CUDA v3.2 is the reference; the ROCm HF lane is not (3/16, NaN).
- Speed parity not reached: 1.45× wall.

## Next

1. Decode GEMV base / layer-kernel tuning (the remaining decode gap).
2. hipBLAS/rocBLAS GEMM tuning for gfx1100.
