# Jotnar agent lane — v3.2 freeze

Status: frozen 2026-12-06. CUDA reference lane with the GQA decode and flash
prefill.

| field | value |
|---|---|
| version | **agent-v3.2** |
| tag | **`qwen7b-agent-jotnar-v3.2`** |
| code state | `22f5f22` |
| host | balrog, NVIDIA RTX 3090 Ti |
| runtime | v12.5.1 (`qwen7b-geometric-v12.5.1`) |
| task suite | Qwen agent v9, 16 tasks |
| result | **16/16 passed** |
| total wall | **481.7 s** (8.0 min) |
| aggregate | **23.15 tok/s** |

## What changed from v3.1

`QWEN_ATTN_KV` is the GQA-shared one-pass online-softmax kernel: 4 blocks (one
per KV head), 7 warps each, K/V row loaded once into shared per step, one pass.

Long-context `_step`: pos 781 29.2 ms, pos 2000 47.8 ms (pos 0 18.2 ms).

| metric | v3.1 | **v3.2** |
|---|---:|---:|
| suite wall | 547.7 s | **481.7 s** |
| aggregate | 20.36 tok/s | **23.15 tok/s** |
| speedup | — | **1.14×** |

## Correctness

- v9 suite: **16/16**.
- The suite checks task outcomes and artifacts, not logits.

## Service

73 requests, 72,947 prompt tokens, 73 prefill frames, 11,152 decode frames,
72,874 saved prefill frames. Tier split: S=1024 41, S=2048 32.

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
- Decode is the v3 graph with the GQA attention; `QWEN_LAYER` is HIP-only.
- The ROCm HF lane is not a reference (3/16, NaN).

## Next

1. Port `QWEN_LAYER` to CUDA (the HIP megakernel analogue).
2. Continue HIP decode/prefill tuning.
