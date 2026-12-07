# Jotnar backend for the Qwen agent harness

Status: 2026-12-06. Experimental lane; the HF lane remains the default.

## What this is

The v12.5.1 Jotnar runtime (merged QKV/gate-up, m=1 GEMV, CUDA graph,
persistent KV) fitted underneath the existing Qwen agent harness. The host
still owns tokenization, orchestration, and tooling; the model processing runs
in the resident Jotnar process.

`QWEN_BACKEND=jotnar` switches `prompt_loop.py` from the HF fp16/fp32-residual
lane to `jotnar_backend.JotnarBackend`. The agent protocol, memory, tools,
workspace, sandbox, and task checks are unchanged.

## Surface

`JotnarBackend.generate_stream(tok, text, n, stream, stops)` matches the
existing `prompt_loop.generate_stream` contract:

- tokenize with the HF Qwen2 tokenizer;
- feed prompt embeddings one token at a time with `POS`/`LEN` (sequential
  prefill into the resident KV cache);
- greedy decode from the last prompt token;
- return the generated token ids and stream the decoded text.

The runtime process is started once per `prompt_loop.py` invocation and kept
alive for all planner/actor/reflect calls in that task. A warm-up frame pays
the 14 GB weight load and captures the CUDA graph.

## Build the runtime

```sh
KV_TMAX=4096 python3 scripts/gen_merged_weights.py
KV_TMAX=4096 KV_ASM_OUT=/tmp/opencode/t2z_direct/decode_merged/agent.asm \
  python3 scripts/gen_decode_merged.py
./target/debug/jotnar build /tmp/opencode/t2z_direct/decode_merged/agent.asm \
  --payload /tmp/opencode/t2z_direct/decode_merged/shapes.json \
  --outputs TOK --target cuda --shape-only --opt=2 \
  --workdir runs/agent-jotnar --name model
```

The backend expects `runs/agent-jotnar`, `decode_merged_io`, and the
`gguf_embed_f32.npy` table (all external to the repo).

## Run

```sh
QWEN_BACKEND=jotnar python3 bridge/qwen7b-l0-mlp/agent_tasks.py \
  --only calc_explain,remember_recall,workspace_notes,workspace_python,plot_explain
```

The HF control is the same command with `QWEN_BACKEND` unset.

## Results

Direct generation: `The capital of France is` → **8/8** tokens
(`12095 13 1084 374 279 1429 94451 3283`). Warm-up 13.0 s; the 5 prefill +
8 decode frames take 0.286 s.

Representative agent subset:

| task | pass | tokens | wall s |
|---|---|---:|---:|
| plot_explain | PASS | 804 | 139.3 |
| calc_explain | PASS | 484 | 74.3 |
| remember_recall | PASS | 400 | 80.1 |
| workspace_notes | PASS | 488 | 137.0 |
| workspace_python | PASS | 781 | 150.3 |

**5/5 passed**, including PNG generation, memory recall, bwrap workspace
notes, and sandboxed Python.

Full v9 suite: **16/16 passed.** The remaining 11 tasks:

| task | pass | tokens | wall s |
|---|---|---:|---:|
| plot_edges | PASS | 784 | 227.3 |
| plot_gray_info | PASS | 891 | 220.3 |
| plot_verify | PASS | 686 | 168.7 |
| workspace_script | PASS | 1151 | 337.0 |
| csv_stats | PASS | 507 | 156.7 |
| template_csv_mean | PASS | 622 | 164.1 |
| template_csv_plot | PASS | 787 | 182.9 |
| template_csv_filter | PASS | 744 | 176.4 |
| template_json_count | PASS | 608 | 161.9 |
| template_text_upper | PASS | 558 | 149.7 |
| template_sum_numbers | PASS | 660 | 159.0 |

Aggregate: **10,955 tokens / 2,685 s / 4.08 tok/s** including per-task
warm-up and planner re-prefill. Record:
`bridge/qwen7b-l0-mlp/jotnar-agent-v1/`.

## Resident service and prefix cache

`jotnar_agent_service.py` holds one warm backend and serves `generate` requests
over a Unix socket. `agent_tasks.py` starts it once, sets `JOTNAR_SOCKET`, and
all task subprocesses use `JotnarClient`. The per-task 13 s weight load becomes
one service warm-up (5.5 s on a warm disk).

The backend also reuses the longest common prefix with the previous request.
Measured on two tasks through one service:

```text
requests           8
prompt tokens      4629
prefill frames     4396
decode frames      884
saved prefill      233  (5%)
```

| task | per-task backend | resident service |
|---|---:|---:|
| calc_explain | 74.3 s | **64.9 s** |
| remember_recall | 80.1 s | **71.1 s** |

The prefix cache is only 5% because the agent alternates planner/actor/cycle
prompts and the planner puts the variable `GOAL` near the top; the stable
instructions/tool tips come after it. The next real win is the batched prefill,
not more prefix reuse.

## Batched prefill (CUDA IPC)

The service now uses a fixed-S prefill graph instead of token-by-token prefill:

- `KV_STORE` writes a block of K/V rows into the shared cache; `ADD_BIAS`
  handles the QKV bias at m=S.
- The decode artifact exports the 14 GB shared weights, `HEAD`, and the
  `KC/VC` buffers with `cudaIpcGetMemHandle`; the prefill artifact imports them
  with `cudaIpcOpenMemHandle` (`CONFIG ipc_export` / `ipc_import` / `ipc_share`).
- Two fixed prefill graphs are built and selected by prompt length: **S=1024**
  for prompts <= 1024 tokens and **S=2048** for longer prompts. Each runs merged
  weights, full causal `QWEN_ATTN`, `KV_STORE`, `GATHER` the last hidden, head +
  `ARGMAX`.
- `jotnar_agent_service.py --prefill-1024 runs/agent-prefill-1024
  --prefill-2048 runs/agent-prefill` starts the decode and both prefill
  processes once. Per request: one prefill frame (`P_X,P_POS,P_MASK,P_IDX`) ->
  `TOK` -> decode.

Two-task measurement through one resident decode + prefill service:

| task | per-task HF lane | service + sequential prefill | service + batched prefill |
|---|---:|---:|---:|
| calc_explain | 74.3 s | 64.9 s | **41.1 s** |
| remember_recall | 80.1 s | 71.1 s | **39.0 s** |

**2/2 passed.** Prefill frames dropped from **4,396** to **8** for those two
tasks; 4,621 prompt tokens reused by the batched pass.

Full 16-task suite with the single S=2048 tier (v2): **16/16 in 940.0 s**,
11.86 tok/s. With the two-tier S=1024/S=2048 selection (v3): **16/16 in
756.9 s**, **14.73 tok/s**, **1.24×** faster than v2 and **3.55×** faster than
the sequential v1 lane. 41 requests used S=1024 and 32 used S=2048. The service
made 73 prefill frames and 11,148 decode frames over 72,942 prompt tokens.
Per-task walls: 21.2–100.2 s. Direct check through S=1024: prefill token 12095,
decode 8/8, prefill 1.77 s (vs 6.15 s at S=2048). Records:
`bridge/qwen7b-l0-mlp/jotnar-agent-v2/` and `.../jotnar-agent-v3/`.

Limits: two fixed prefill sizes, so prompts just over 1024 still pay the full
S=2048 pass; one prefill process per tier, one session at a time; the prefill
and decode share the same GPU.

## Known limits

- **One service warm start.** `agent_tasks.py` starts one decode+prefill
  service (~5.7 s); task subprocesses are clients. The per-task weight load is
  gone.
- **Prefill is batched in the service** (S=2048, IPC-shared weights). The
  standalone `JotnarBackend` fallback still uses sequential prefill.
- **Attention slope.** The one-warp KV attention grows with context; a tiled
  GQA / FlashAttention kernel and F16 KV are the next exact performance work.
- **TMAX=4096**, prompt truncation at 2048, single session per process. The
  agent harness is single-threaded, so one process is sufficient for the suite.
- **Throughput in the agent harness is 11.86 tok/s aggregate** with the
  batched service, versus 4.08 tok/s sequential. The pure decode remains
  53 tok/s; the remaining gap is the fixed-S prefill (S=2048) and one request
  per prefill.

## Files

- `jotnar_backend.py` — the backend and client.
- `jotnar_agent_service.py` — the resident service.
- `scripts/gen_prefill_merged.py` — the S=2048 prefill graph generator.
- `demos/qwen2-7b/prefill-model-merged-f16.asm` — the committed prefill graph.
- `prompt_loop.py` — `QWEN_BACKEND=jotnar` switch.
- `agent_tasks.py` — `--only` selector for practical subsets.
