# HIP agent lane — v1.0 freeze

Status: frozen 2026-12-06. Functional parity with the CUDA v3 agent lane.

| field | value |
|---|---|
| version | **hip-agent-v1.0** |
| tag | **`qwen7b-agent-jotnar-hip-v1.0`** |
| code state | `e886b60` |
| host | mintsession2, 192.168.1.195 |
| GPU | Radeon RX 7900 XTX (gfx1100, Navi31) |
| system ROCm | 7.2.4 (`/opt/rocm-7.2.4`), hipcc 7.2 |
| torch (HF lane only) | 2.5.1+rocm6.2 |
| Python | 3.12.3, venv `~/jotnar-venv` |
| task suite | Qwen agent v9, 16 tasks |
| result | **16/16 passed** |
| total wall | **1610.6 s** (26.8 min) |
| aggregate | **6.92 tok/s** |

## Correctness

- v9 agent suite: **16/16**.
- Token-level: S=16 prefill → **12095**, one decode step → **13**, both
  matching CUDA (`../H1.md`).
- Serve/IPC/arena: prefill 12095 in 0.25 s, decode 13 in 0.11 s (`../H2.md`).
- The suite checks task outcomes and artifacts; it does not compare logits.

The ROCm **HF** lane is not a usable reference: it NaNs on long planner
prompts and scores 3/16 (`../ROCM_HF_BASELINE.md`). Parity is measured against
the CUDA Jotnar v3 lane (`../../jotnar-agent-v3/`).

## Performance

| metric | CUDA v3 (3090 Ti) | **HIP v1.0 (7900 XTX)** |
|---|---:|---:|
| total wall | 756.9 s | **1610.6 s** |
| aggregate | 14.73 tok/s | **6.92 tok/s** |
| wall ratio | — | **2.13×** slower |

Tier split: S=1024 41, S=2048 32. Service: 73 requests, 72,944 prompt tokens,
73 prefill frames, 11,149 decode frames, 72,871 saved prefill frames.

The gap is speed, not correctness. HIP runs eagerly: no CUDA graph and no m=1
GEMV specialization; every `MATMUL_F16` goes through `hipblasGemmEx`.

## What ran

- `MATMUL_F16` via `hipblasGemmEx` (f16 weights, f32 compute).
- `QWEN_ATTN`, `QWEN_ATTN_KV`, `KV_APPEND`, `KV_STORE`, `ADD_BIAS`.
- `serve_inputs` / `serve_outputs` frame loop.
- `ipc_share` / `ipc_export` / `ipc_import` over `hipIpcMemHandle_t`.
- `cuda_arena` liveness pool for S=1024/2048 prefill.
- S=1024 and S=2048 prefill tiers selected by prompt length.

## Environment notes

- system `python3` has numpy 1.26.4 + matplotlib 3.6.3 for trusted templates
  (apt `python3-numpy`, `python3-matplotlib`).
- the bwrap sandbox binds `/etc/alternatives` (libblas) and
  `/etc/matplotlibrc`.
- `kv_common.py` honors `JOTNAR_EMB`.

## Reproduce

```sh
# on mintsession2, with ~/jotnar_io (14 GB weights), ~/jotnar_emb.npy,
# ~/prefill1024_io, and the HIP artifacts in ~/jotnar/runs/
cd ~/jotnar
export QWEN_BACKEND=jotnar \
       JOTNAR_RUN=$HOME/jotnar/runs/agent-jotnar \
       JOTNAR_IO=$HOME/jotnar_io \
       JOTNAR_EMB=$HOME/jotnar_emb.npy \
       JOTNAR_PREFILL_IO_1024=$HOME/prefill1024_io \
       JOTNAR_PREFILL_IO_2048=$HOME/jotnar_io
~/jotnar-venv/bin/python bridge/qwen7b-l0-mlp/agent_tasks.py
```

The artifacts are built with:

```sh
HIP_ARCH=gfx1100 target/release/jotnar build <listing>.asm \
  --payload <shapes>.json --outputs <outs> --target hip --shape-only --opt=2 \
  --workdir runs/<name> --name model
```

for the decode (`runs/agent-jotnar`, outputs `TOK`), prefill S=1024
(`runs/agent-prefill-1024`, `P_TOK`), and prefill S=2048
(`runs/agent-prefill`, `P_TOK`).

## Boundaries

- Task outcomes, not logits; one prompt sequence per task.
- No graph and no GEMV yet; eager hipblas decode.
- The ROCm HF lane is not a reference (3/16, NaN).
- This is a functional baseline, not a speed baseline.

## Next

1. GEMV port (m=1) to cut decode cost; measure the 2-task subset and full suite.
2. Graph capture if `hipGraph` stream capture works on gfx1100.
3. Re-freeze as the HIP speed baseline once the gap narrows.
