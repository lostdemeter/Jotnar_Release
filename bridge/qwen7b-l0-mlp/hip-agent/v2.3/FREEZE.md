# HIP agent lane — v2.3 freeze

Status: frozen 2026-12-06. HIP speed baseline; prefill at CUDA parity.

| field | value |
|---|---|
| version | **hip-agent-v2.3** |
| tag | **`qwen7b-agent-jotnar-hip-v2.3`** |
| code state | `6595e7e` |
| host | mintsession2, 192.168.1.195 |
| GPU | Radeon RX 7900 XTX (gfx1100, Navi31) |
| system ROCm | 7.2.4 (`/opt/rocm-7.2.4`), hipcc 7.2 |
| task suite | Qwen agent v9, 16 tasks |
| result | **16/16 passed** |
| total wall | **632.5 s** (10.5 min) |
| aggregate | **17.63 tok/s** |

## Correctness

- v9 agent suite: **16/16**.
- Fused decode: prefill **12095** → decode **13**.
- 2-task subset: 2/2.
- The suite checks task outcomes and artifacts, not logits.

## Performance

| metric | HIP v2.2 | **HIP v2.3** | CUDA v3.2 |
|---|---:|---:|---:|
| total wall | 699.8 s | **632.5 s** | 481.7 s |
| aggregate | 15.94 tok/s | **17.63 tok/s** | 23.15 tok/s |
| vs v2.2 | — | **1.11×** faster | — |
| vs CUDA | 1.45× | **1.31×** slower | — |

| frame | CUDA v3.2 | HIP v2.3 | ratio |
|---|---:|---:|---:|
| prefill S=1024 | 378 ms | 402 ms | 1.06× |
| prefill S=2048 | 1077 ms | 1088 ms | 1.01× |
| decode pos 0 | 18.2 ms | 27.6 ms | 1.52× |
| decode pos 2000 | 47.8 ms | 56.3 ms | 1.18× |

Service: 73 requests, 72,947 prompt tokens, 73 prefill frames, 11,152 decode
frames, 72,874 saved prefill frames. Tier split: S=1024 41, S=2048 32.

## What ran

- f16-output GEMM for the prefill (`CONFIG gemm_f16_out 1`): the m>1
  `MATMUL_F16` writes f16 with `HIPBLAS_R_16F`, then `k_half_to_float` widens
  to the f32 stream. rocBLAS f16→f32 is ~20.5 TFLOP/s; f16→f16 is ~104.
- Flash-style `QWEN_ATTN` prefill.
- Cooperative `QWEN_LAYER` decode with the GQA-shared one-pass attention.
- Two-tier prefill, IPC, arena, serve.

## Agreement class

The f16 GEMM output rounds each GEMM result to f16 and widens it to f32. This
is a **different agreement class** from the v2.2 f32-output lane. The model is
f16-native and the suite validates the outcomes, but it is not the same class
as the f32 lane and not bit-exact.

## Remaining gap

- **Decode GEMV**: cold DRAM ~600 vs CUDA ~900 GB/s; the decode is 27.6 vs
  18.2 ms at pos 0. Torch's f16 GEMV is 662 GB/s on the same card.
- Host/agent: ~45 s.
- The prefill is at parity; the attention at pos 2000 is 1.18×.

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
- The f16 GEMM output is a new agreement class; the decode remains f32.

## Next

1. Decode GEMV: f16 activations or a gfx-tuned GEMV (torch f16 GEMV 662 GB/s).
2. Host-component reduction.
