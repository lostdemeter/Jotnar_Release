# Jotnar agent lane — v3.0 freeze

Status: frozen 2026-12-06. Practical agent baseline for the CUDA lane.

| field | value |
|---|---|
| version | **agent-v3.0** |
| tag | **`qwen7b-agent-jotnar-v3.0`** |
| code state | `aad8dd5` |
| runtime | **v12.5.1** (`qwen7b-geometric-v12.5.1`) |
| task suite | Qwen agent v9, 16 tasks |
| result | **16/16 passed** |
| total wall | **756.9 s** (12.6 min) |
| aggregate | **14.73 tok/s** |
| GPU | RTX 3090 Ti, driver 595.99.02, CUDA 13.4 |
| toolchain | torch 2.14.1+cu130, rustc/cargo 1.99.1 |

## What this is

The v12.5.1 Jotnar decode runtime under the Qwen agent harness, with a
resident service and **two-tier prefill**:

- one warm decode process (merged QKV/gate-up, m=1 GEMV, CUDA graph,
  persistent KV);
- two warm prefill processes: **S=1024** for prompts <= 1024 tokens and
  **S=2048** for longer prompts, each with full causal `QWEN_ATTN`,
  `KV_STORE`, `GATHER` last hidden, head + `ARGMAX`;
- both prefills import the decode's 14 GB weights, `HEAD`, and `KC/VC` via
  CUDA IPC; no second weight allocation;
- per request: select the tier by encoded length, one prefill frame
  (`P_X,P_POS,P_MASK,P_IDX`) -> `TOK` -> decode frames.

## Correctness

- v9 agent suite: **16/16** (plot, edges/gray, verify, workspace, CSV,
  templates, memory, sandboxed Python).
- Direct greedy check through the S=1024 tier: prefill token **12095**,
  decode **8/8** tokens on the France prompt.
- v12.5.1 1,024-step decode remains **1025/1025** with flat host/device memory.

The suite checks task outcomes and artifacts; it does not compare logits.

## Performance

| metric | v1 (sequential) | v2 (S=2048) | **v3 (two-tier)** |
|---|---:|---:|---:|
| total wall | 2,685.0 s | 940.0 s | **756.9 s** |
| aggregate | 4.08 tok/s | 11.86 tok/s | **14.73 tok/s** |
| speedup vs v2 | — | — | **1.24×** |
| speedup vs v1 | — | 2.86× | **3.55×** |
| per-task wall | 74.3–337.0 s | 39.0–104.7 s | **21.2–100.2 s** |

Tier split over the full suite: **S=1024: 41 requests; S=2048: 32 requests.**

Service counters:

```text
requests            73
prompt tokens       72,942
prefill frames      73
decode frames       11,148
saved prefill       72,869
```

Single prefill timings on the France prompt (5 tokens):

| tier | prefill time |
|---|---:|
| S=1024 | **1.769 s** |
| S=2048 | 6.145 s |

Per-task table and raw records: `results.json`; v2 comparison:
`../jotnar-agent-v2/results.json`.

## Artifacts and hashes

| artifact | sha256 |
|---|---|
| `results.json` | `fd809a371590e093a6ef1e3402fcd993eb9023d36aca9bbb2c8e787a128ddf1c` |
| `README.md` | `dbd6f803a013cbf8266b0a1c0adc40668adce670c7d0d337904cd5997b9df494` |
| `subset.json` | `06aef8b8da880fc2c4b0eaccf4eb82a9a9f86dcc8fac583c48e26a359644df69` |
| `service-stats.txt` | `383815b5a6b61682491e33bde3a151fae9e54364d61d0a80e67854db1e004954` |
| `JOTNAR_BACKEND.md` | `5195437674df1cfc658b01ab8e041cbabdabb3050ceed99d6f061cad27cf40b3` |
| `jotnar_backend.py` | `0fdecef6c37eef49643b79153616fb9f692208f75bce330cdf397c86a6e7340a` |
| `jotnar_agent_service.py` | `9ccd93df88ba1536b29aa542fad57157b27903f8a7d0505512ac5f76505d9517` |
| `agent_tasks.py` | `811fc6963a2c7d0c4140888bf4191edf17188f4ba80b1aae13d2236c10de649b` |
| `gen_prefill_merged.py` | `7eac1cf8c141c1a87e365955dc2dc343a04757c1229462a98f2a40d38071c119` |
| `gen_decode_merged.py` | `517563a605d493513b044d734d69b635160d16062083e66af38f04b85f0214a0` |
| `prefill-model-merged-f16.asm` (S=2048) | `09ce51b2b996e9700a1711f148db9937df80ea795086089a807b667e634c012c` |
| `prefill-model-merged-f16-s1024.asm` (S=1024) | `9bd575d6d5c90f04a77601d1d797e4d95987ccac6583ceef47bffcbdbff88b64` |

## Reproduce

```sh
# runtime artifacts (external weights in /tmp/opencode/t2z_direct)
KV_TMAX=4096 python3 scripts/gen_merged_weights.py

# decode artifact (exports IPC)
KV_TMAX=4096 KV_ASM_OUT=/tmp/opencode/t2z_direct/decode_merged/agent_ipc.asm \
  python3 scripts/gen_decode_merged.py
./target/debug/jotnar build /tmp/opencode/t2z_direct/decode_merged/agent_ipc.asm \
  --payload /tmp/opencode/t2z_direct/decode_merged/shapes.json \
  --outputs TOK --target cuda --shape-only --opt=2 \
  --workdir runs/agent-jotnar --name model

# S=2048 prefill (imports IPC)
KV_TMAX=4096 KV_PREFILL_S=2048 \
  KV_ASM_OUT=/tmp/opencode/t2z_direct/prefill_merged/prefill.asm \
  python3 scripts/gen_prefill_merged.py
./target/debug/jotnar build /tmp/opencode/t2z_direct/prefill_merged/prefill.asm \
  --payload /tmp/opencode/t2z_direct/prefill_merged/shapes.json \
  --outputs P_TOK --target cuda --shape-only --opt=2 \
  --workdir runs/agent-prefill --name model

# S=1024 prefill (imports IPC, own IO dir)
PIO=/tmp/opencode/t2z_direct/prefill1024_io; mkdir -p "$PIO"
for i in $(seq 0 27); do
  for n in LN1 LN2 BQKV; do
    ln -sf "/tmp/opencode/t2z_direct/decode_merged_io/L${i}_${n}.f32" "$PIO/L${i}_${n}.f32"
  done
done
ln -sf /tmp/opencode/t2z_direct/decode_merged_io/R.f32 "$PIO/R.f32"
KV_TMAX=4096 KV_PREFILL_S=1024 KV_PREFILL_IO="$PIO" \
  KV_ASM_OUT=/tmp/opencode/t2z_direct/prefill_merged/prefill1024.asm \
  python3 scripts/gen_prefill_merged.py
./target/debug/jotnar build /tmp/opencode/t2z_direct/prefill_merged/prefill1024.asm \
  --payload /tmp/opencode/t2z_direct/prefill_merged/shapes.json \
  --outputs P_TOK --target cuda --shape-only --opt=2 \
  --workdir runs/agent-prefill-1024 --name model

QWEN_BACKEND=jotnar python3 bridge/qwen7b-l0-mlp/agent_tasks.py
```

## Boundaries

- Task outcomes, not logits; one prompt sequence per task; single-session
  service.
- Two fixed prefill sizes; prompts just over 1024 pay the full S=2048 pass,
  and prompts over 2048 are truncated as before.
- The HF v9 lane remains the default; this lane is selected explicitly.
- 757 s for 16 tasks is a batch-agent baseline, not interactive latency.
- Long-context decode still has the O(L) attention slope; tiled GQA/F16 KV is
  separate work.

## Next

1. Deploy to `mintsession2` (192.168.1.195): RX 7900 XTX, ROCm 7.2.4,
   hipcc 7.2, Rust 1.100 available; HF model snapshot and T2Z container are
   not yet present.
2. Establish the HF baseline on mintsession2, then port the Qwen lane to
   `--target hip`: `MATMUL_F16`, `KV_STORE`, `KV_APPEND`, `QWEN_ATTN`,
   `QWEN_ATTN_KV`, `ADD_BIAS`, `half_inputs`, `gemv`, arena and IPC.
3. Freeze HIP milestones as parity is approached.
