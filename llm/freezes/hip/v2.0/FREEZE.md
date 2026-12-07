# HIP agent lane — v2.0 freeze

Status: frozen 2026-12-06. HIP speed baseline with the cooperative megakernel.

| field | value |
|---|---|
| version | **hip-agent-v2.0** |
| tag | **`qwen7b-agent-jotnar-hip-v2.0`** |
| code state | `d69fa7e` |
| host | mintsession2, 192.168.1.195 |
| GPU | Radeon RX 7900 XTX (gfx1100, Navi31) |
| system ROCm | 7.2.4 (`/opt/rocm-7.2.4`), hipcc 7.2 |
| task suite | Qwen agent v9, 16 tasks |
| result | **16/16 passed** |
| total wall | **1123.2 s** (18.7 min) |
| aggregate | **9.92 tok/s** |

## Correctness

- v9 agent suite: **16/16**.
- Fused decode token check: S=16 prefill → **12095**, one decode → **13**.
- 2-task subset over 884 decode frames: 2/2.
- The suite checks task outcomes and artifacts, not logits.

## Performance

| metric | HIP v1.1 | **HIP v2.0** | CUDA v3 |
|---|---:|---:|---:|
| total wall | 1355.1 s | **1123.2 s** | 756.9 s |
| aggregate | 8.23 tok/s | **9.92 tok/s** | 14.73 tok/s |
| decode frame | 46.4 ms | **29.3 ms** | 18.4 ms |
| vs v1.1 | — | **1.21×** faster | — |
| vs CUDA | — | **1.48×** slower | — |

| component | CUDA v3 | HIP v2.0 | ratio |
|---|---:|---:|---:|
| generation (`gen_s` sum) | 711.1 s | 1038.0 s | 1.46× |
| prefill + overhead | 45.8 s | 85.2 s | 1.86× |
| wall | 756.9 s | 1123.2 s | 1.48× |

Tier split: S=1024 41, S=2048 32. Service: 73 requests, 72,943 prompt tokens,
73 prefill frames, 11,146 decode frames, 72,870 saved prefill frames.

## What ran

- Cooperative `QWEN_LAYER` decode: one launch per layer, `grid.sync()` between
  RMSNorm, QKV GEMV, RoPE/KV/attention, WO GEMV, residual, RMSNorm, WGU GEMV,
  SwiGLU, WDOWN GEMV, and the final residual.
- Split-K GEMV partials in a 653 KB workspace; reduce phases.
- Fixed cooperative grid from `hipOccupancyMaxActiveBlocksPerMultiprocessor`
  (capped at 384), 16 KB dynamic shared memory.
- Unfused two-tier prefill (S=1024/2048), IPC, serve, arena as in v1.1.

## Open before a formal Jotnar freeze

- `QWEN_LAYER` has **no interpreter form or capability witness**. The HIP
  emitter is the only lowering. This must be closed for the Jotnar contract.
- KV append is an in-place side effect on the shared KC/VC, matching the
  emitted `KV_APPEND` but not modeled by an interpreter.
- The prefill is still the unfused op graph (near parity).
- Qwen2-7B shapes are compile-time in the layer kernel.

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

Generate the fused decode with `KV_FUSED_LAYER=1` in
`scripts/gen_decode_merged.py`; build the other artifacts with
`scripts/hip_build_agent.sh`.

## Boundaries

- Task outcomes, not logits; one prompt sequence per task.
- CUDA v3 is the reference; the ROCm HF lane is not (3/16, NaN).
- The megakernel is a prototype lowering until the interpreter/witness exists.

## Next

1. Add the `QWEN_LAYER` interpreter and witness.
2. Fuse the prefill if it is worth it (currently 1.13×).
3. Further decode tuning (attention, GEMV split in the layer kernel).
