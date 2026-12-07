# Jotnar agent lane — v3.1 (flash prefill)

Status: 2026-12-06. CUDA reference lane with the flash-style prefill attention.

| field | value |
|---|---|
| version | **agent-v3.1** |
| tag | **`qwen7b-agent-jotnar-v3.1`** |
| host | balrog, RTX 3090 Ti |
| task suite | Qwen agent v9, 16 tasks |
| result | **16/16 passed** |
| total wall | **547.7 s** (9.1 min) |
| aggregate | **20.36 tok/s** |

## What changed from v3.0

`QWEN_ATTN` is the same warp-per-query flash-style kernel as the HIP lane.
Prefill frames: S=1024 1583 → **378 ms**; S=2048 6074 → **1077 ms**.
v3.0 was 756.9 s / 14.73 tok/s; v3.1 is **1.38×** faster.

## Results

- **16/16 passed.**
- 11,150 tokens / 547.7 s / **20.36 tok/s**.
- Tier split: S=1024 41, S=2048 32.

## Reproduce

```sh
QWEN_BACKEND=jotnar JOTNAR_RUN=$PWD/runs/agent-jotnar \
  JOTNAR_IO=/tmp/opencode/t2z_direct/decode_merged_io \
  JOTNAR_EMB=/tmp/opencode/gguf_embed_f32.npy \
  JOTNAR_PREFILL_IO_1024=/tmp/opencode/t2z_direct/prefill1024_io \
  JOTNAR_PREFILL_IO_2048=/tmp/opencode/t2z_direct/decode_merged_io \
  python3 bridge/qwen7b-l0-mlp/agent_tasks.py
```
