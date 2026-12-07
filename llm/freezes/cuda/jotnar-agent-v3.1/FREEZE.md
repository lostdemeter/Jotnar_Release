# Jotnar agent lane — v3.1 freeze

Status: frozen 2026-12-06. CUDA reference lane with the flash-style prefill.

| field | value |
|---|---|
| version | **agent-v3.1** |
| tag | **`qwen7b-agent-jotnar-v3.1`** |
| code state | `7a5f09e` |
| host | balrog, NVIDIA RTX 3090 Ti |
| runtime | v12.5.1 (`qwen7b-geometric-v12.5.1`) |
| task suite | Qwen agent v9, 16 tasks |
| result | **16/16 passed** |
| total wall | **547.7 s** (9.1 min) |
| aggregate | **20.36 tok/s** |

## What changed from v3.0

`QWEN_ATTN` is the warp-per-query flash-style online-softmax kernel: 8 queries
per 256-thread block, no block syncs, q/o in registers, K/V rows shared across
the 8 warps.

| frame | v3.0 | **v3.1** |
|---|---:|---:|
| prefill S=1024 | 1583 ms | **378 ms** |
| prefill S=2048 | 6074 ms | **1077 ms** |
| suite wall | 756.9 s | **547.7 s** |
| aggregate | 14.73 tok/s | **20.36 tok/s** |

## Correctness

- v9 suite: **16/16**.
- The suite checks task outcomes and artifacts, not logits.

## Service

73 requests, 72,942 prompt tokens, 73 prefill frames, 11,150 decode frames,
72,869 saved prefill frames. Tier split: S=1024 41, S=2048 32.

## Reproduce

```sh
R=$PWD
QWEN_BACKEND=jotnar JOTNAR_RUN=$R/runs/agent-jotnar \
  JOTNAR_IO=/tmp/opencode/t2z_direct/decode_merged_io \
  JOTNAR_EMB=/tmp/opencode/gguf_embed_f32.npy \
  JOTNAR_PREFILL_IO_1024=/tmp/opencode/t2z_direct/prefill1024_io \
  JOTNAR_PREFILL_IO_2048=/tmp/opencode/t2z_direct/decode_merged_io \
  python3 bridge/qwen7b-l0-mlp/agent_tasks.py
```

## Boundaries

- Task outcomes, not logits; one prompt sequence per task.
- Decode is the v3 cooperative-free graph (no `QWEN_LAYER` on CUDA yet).
- The ROCm HF lane is not a reference (3/16, NaN).

## Next

1. Port `QWEN_LAYER` to the CUDA emitter (the HIP megakernel analogue).
2. Continue HIP prefill GEMM/attention tuning toward parity.
