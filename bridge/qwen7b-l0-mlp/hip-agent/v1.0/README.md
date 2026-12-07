# HIP agent lane — v1.0

Status: 2026-12-06. Functional parity with the CUDA v3 agent lane.

| field | value |
|---|---|
| version | **hip-agent-v1.0** |
| tag | **`qwen7b-agent-jotnar-hip-v1.0`** |
| host | mintsession2, 192.168.1.195 |
| GPU | Radeon RX 7900 XTX (gfx1100) |
| ROCm | 7.2.4, hipcc 7.2 |
| torch (HF lane only) | 2.5.1+rocm6.2 |
| task suite | Qwen agent v9, 16 tasks |
| result | **16/16 passed** |
| total wall | **1610.6 s** (26.8 min) |
| aggregate | **6.92 tok/s** |

## What this is

The CUDA v12.5.1 decode runtime and the two-tier prefill lane, re-emitted for
HIP and run through the same resident service:

- `MATMUL_F16` via `hipblasGemmEx` (f16 weights, f32 compute);
- `QWEN_ATTN`, `QWEN_ATTN_KV`, `KV_APPEND`, `KV_STORE`, `ADD_BIAS`;
- `serve_inputs` / `serve_outputs` frame loop;
- `ipc_share` / `ipc_export` / `ipc_import` over `hipIpcMemHandle_t`;
- `cuda_arena` liveness pool for S=1024/2048 prefill;
- S=1024 and S=2048 prefill tiers selected by prompt length.

## Results

| task | CUDA v3 s | HIP v1.0 s | ratio |
|---|---:|---:|---:|
| plot_explain | 44.8 | **103.0** | 2.30× |
| plot_edges | 58.1 | **119.3** | 2.05× |
| plot_gray_info | 62.7 | **131.7** | 2.10× |
| plot_verify | 46.4 | **99.5** | 2.14× |
| calc_explain | 23.3 | **56.2** | 2.41× |
| remember_recall | 21.2 | **49.3** | 2.33× |
| workspace_notes | 36.1 | **73.2** | 2.03× |
| workspace_python | 44.8 | **100.6** | 2.25× |
| workspace_script | 100.2 | **209.5** | 2.09× |
| csv_stats | 38.2 | **77.7** | 2.03× |
| template_csv_mean | 44.3 | **92.9** | 2.10× |
| template_csv_plot | 57.9 | **120.3** | 2.08× |
| template_csv_filter | 50.6 | **108.7** | 2.15× |
| template_json_count | 43.8 | **91.3** | 2.08× |
| template_text_upper | 39.7 | **82.2** | 2.07× |
| template_sum_numbers | 44.8 | **95.2** | 2.12× |

- **16/16 passed.**
- HIP: 11,149 tokens / 1610.6 s / **6.92 tok/s**.
- CUDA v3: 11,148 tokens / 756.9 s / 14.73 tok/s.
- Wall ratio: **2.13×**; the gap is speed, not correctness.
- Tier split: S=1024 41, S=2048 32.
- Service: 73 requests, 72,944 prompt tokens, 73 prefill frames, 11,149
  decode frames, 72,871 saved prefill frames.

## Correctness reference

The ROCm HF lane is **not** the reference: it NaNs on long planner prompts and
scores 3/16 (`../ROCM_HF_BASELINE.md`). The parity target is the CUDA Jotnar v3
lane (`../../jotnar-agent-v3/`), which this run matches task-for-task.

Token-level checks: S=16 prefill → 12095, one decode step → 13, both matching
CUDA (`../H1.md`). Serve/IPC/arena check: prefill 12095 in 0.25 s, decode 13 in
0.11 s (`../H2.md`).

## Environment notes

- system `python3` needs numpy + matplotlib for the trusted templates; apt
  `python3-numpy` 1.26.4 and `python3-matplotlib` 3.6.3 are installed.
- the bwrap sandbox binds `/etc/alternatives` (libblas) and
  `/etc/matplotlibrc`.

## Speed gap

HIP runs eagerly: no CUDA graph and no m=1 GEMV specialization yet. Every
`MATMUL_F16` goes through `hipblasGemmEx`. The next step is the GEMV port (work
in progress), then graph capture if `hipGraph` behaves on gfx1100.

## Run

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
