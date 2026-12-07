# HIP agent lane — v1.1 freeze

Status: frozen 2026-12-06. Functional parity retained; best HIP speed result.

| field | value |
|---|---|
| version | **hip-agent-v1.1** |
| tag | **`qwen7b-agent-jotnar-hip-v1.1`** |
| code state | `0516f03` |
| host | mintsession2, 192.168.1.195 |
| GPU | Radeon RX 7900 XTX (gfx1100, Navi31) |
| system ROCm | 7.2.4 (`/opt/rocm-7.2.4`), hipcc 7.2 |
| torch (HF lane only) | 2.5.1+rocm6.2 |
| task suite | Qwen agent v9, 16 tasks |
| result | **16/16 passed** |
| total wall | **1355.1 s** (22.6 min) |
| aggregate | **8.23 tok/s** |

## Correctness

- v9 agent suite: **16/16**.
- Token-level: S=16 prefill → **12095**, one decode step → **13**, matching
  CUDA (`../H1.md`).
- Serve/IPC/arena + graph: prefill 12095, decode 13 (`../H2.md`, serve check).
- Synthetic op checks all pass (`scripts/hip_synth_check.py`), including the
  m=1 GEMV case.
- The suite checks task outcomes and artifacts; it does not compare logits.

## Performance

| metric | HIP v1.0 | **HIP v1.1** | CUDA v3 |
|---|---:|---:|---:|
| total wall | 1610.6 s | **1355.1 s** | 756.9 s |
| aggregate | 6.92 tok/s | **8.23 tok/s** | 14.73 tok/s |
| vs v1.0 | — | **1.19×** faster | — |
| vs CUDA | — | **1.79×** slower | — |

| component | CUDA v3 | HIP v1.1 | ratio |
|---|---:|---:|---:|
| generation (`gen_s` sum) | 711.1 s | 1269.9 s | 1.79× |
| prefill + overhead | 45.8 s | 85.2 s | 1.86× |
| wall | 756.9 s | 1355.1 s | 1.79× |

Tier split: S=1024 41, S=2048 32. Service: 73 requests, 72,942 prompt tokens,
73 prefill frames, 11,153 decode frames, 72,869 saved prefill frames.

## What changed from v1.0

- **m=1 GEMV** (`k_gemv_h` + `k_gemv_reduce`, split-K, half weights) for every
  decode `MATMUL_F16`: the main speed win (v1.0 → v1.1, 1.19×).
- **hipGraph capture** (`-fgpu-default-stream=per-thread`, capture on
  `hipStreamPerThread`, `hipGraphInstantiate`/`hipGraphLaunch`): neutral on
  this workload, but closes the CUDA feature gap.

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

Decode artifact configs: `gemv 1`, `graph 1`, `nosync 1`, `half_inputs`,
`ipc_export`, `serve_inputs X,POS,LEN`, `serve_outputs TOK`. Prefill tiers:
`cuda_arena 1`, `ipc_import`, `serve_inputs P_X,P_POS,P_MASK,P_IDX`.

## Boundaries

- Task outcomes, not logits; one prompt sequence per task.
- CUDA v3 is the reference; the ROCm HF lane is not (3/16, NaN).
- Speed parity not reached: 1.79× gap, evenly split decode/prefill.
- The gap is kernel-level, not host-seam.

## Next

1. Decode attention (`QWEN_ATTN_KV`): the one-warp-per-head loop is the next
   target for gfx1100 tiling/vectorization.
2. Prefill GEMM: tune hipblas/rocBLAS shapes or a custom tiled f16 GEMM.
3. Re-freeze when the gap narrows.
