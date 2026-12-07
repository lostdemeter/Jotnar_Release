# HIP agent lane — v2.1 freeze

Status: frozen 2026-12-06. HIP speed baseline with the flash-style prefill.

| field | value |
|---|---|
| version | **hip-agent-v2.1** |
| tag | **`qwen7b-agent-jotnar-hip-v2.1`** |
| code state | `7a5f09e` |
| host | mintsession2, 192.168.1.195 |
| GPU | Radeon RX 7900 XTX (gfx1100, Navi31) |
| system ROCm | 7.2.4 (`/opt/rocm-7.2.4`), hipcc 7.2 |
| task suite | Qwen agent v9, 16 tasks |
| result | **16/16 passed** |
| total wall | **952.3 s** (15.9 min) |
| aggregate | **11.71 tok/s** |

## Correctness

- v9 agent suite: **16/16**.
- Fused decode: prefill **12095** → decode **13**.
- 2-task flash subset: 2/2.
- The suite checks task outcomes and artifacts, not logits.

## Performance

| metric | HIP v2.0 | **HIP v2.1** | CUDA v3.1 |
|---|---:|---:|---:|
| total wall | 1123.2 s | **952.3 s** | 547.7 s |
| aggregate | 9.92 tok/s | **11.71 tok/s** | 20.36 tok/s |
| vs v2.0 | — | **1.18×** faster | — |
| vs CUDA | — | **1.74×** slower | — |

| frame | CUDA v3.1 | HIP v2.1 | ratio |
|---|---:|---:|---:|
| decode | 17.1 ms | 27.8 ms | 1.62× |
| prefill S=1024 | 378 ms | 1023 ms | 2.71× |
| prefill S=2048 | 1077 ms | 2378 ms | 2.21× |

Tier split: S=1024 41, S=2048 32. Service: 73 requests, 72,943 prompt tokens,
73 prefill frames, 11,148 decode frames, 72,870 saved prefill frames.

## What ran

- Cooperative `QWEN_LAYER` decode (v2.0), with the interpreter and HIP
  capability witness (`4e34893`, `afe7633`).
- Flash-style `QWEN_ATTN` prefill: warp-per-query, 8 queries per block, online
  softmax, no block syncs. S=1024 1795 → 1023 ms; S=2048 6818 → 2378 ms.
- Two-tier prefill, IPC, arena, serve as before.

## Remaining gap

- Prefill attention is 2.2-2.7× CUDA on gfx1100 (AMD shuffle/exp path).
- The hipBLAS GEMM is ~1.9× CUDA (~17 vs ~32 TFLOP/s at these shapes);
  `HIPBLAS_GEMM_DEFAULT` is the only algorithm exposed here.
- Decode is 1.62× CUDA.
- Host/agent overhead is included in the wall.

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
- CUDA v3.1 is the reference; the ROCm HF lane is not (3/16, NaN).
- Speed parity not reached: 1.74× wall, 1.62× decode.

## Next

1. AMD attention tuning (`exp2f`, query tile, vectorized K/V).
2. hipBLAS/rocBLAS GEMM tuning for gfx1100.
3. Decode layer-kernel tuning.
