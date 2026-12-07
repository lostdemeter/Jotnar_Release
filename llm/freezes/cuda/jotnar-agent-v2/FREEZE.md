# Jotnar agent lane — v2.0 freeze

Status: frozen 2026-12-06. Practical agent baseline for the CUDA lane.

| field | value |
|---|---|
| version | **agent-v2.0** |
| tag | **`qwen7b-agent-jotnar-v2.0`** |
| code state | `bad1731` |
| integration | `f903e1c` (batched prefill via CUDA IPC) |
| runtime | **v12.5.1** (`qwen7b-geometric-v12.5.1`) |
| task suite | Qwen agent v9, 16 tasks |
| result | **16/16 passed** |
| total wall | **940.0 s** (15.7 min) |
| aggregate | **11.86 tok/s** |
| GPU | RTX 3090 Ti, driver 595.99.02, CUDA 13.4 |
| toolchain | torch 2.14.1+cu130, rustc/cargo 1.99.1 |

## What this is

The v12.5.1 Jotnar decode runtime fitted under the Qwen agent harness, with a
resident service:

- one warm decode process (merged QKV/gate-up, m=1 GEMV, CUDA graph,
  persistent KV);
- one warm prefill process (S=2048, full causal `QWEN_ATTN`, `KV_STORE`,
  `GATHER` last hidden, head + `ARGMAX`);
- the prefill imports the decode's 14 GB weights, `HEAD`, and `KC/VC` via
  CUDA IPC; no second weight load;
- per request: one prefill frame (`P_X,P_POS,P_MASK,P_IDX`) -> `TOK` ->
  decode frames.

## Correctness

- v9 agent suite: **16/16** (plot, edges/gray, verify, workspace, CSV,
  templates, memory, sandboxed Python).
- Direct greedy generation: **8/8** tokens on the France prompt.
- The earlier v12.5.1 1,024-step decode remains **1025/1025** with flat
  host/device memory over two runs.

The suite checks task outcomes and artifacts; it does not compare logits.

## Performance

| metric | v1 (sequential) | **v2 (batched prefill)** |
|---|---:|---:|
| total wall | 2,685.0 s | **940.0 s** |
| aggregate | 4.08 tok/s | **11.86 tok/s** |
| speedup | — | **2.86×** |
| per-task wall | 74.3–337.0 s | **39.0–104.7 s** |

Service counters:

```text
requests            73
prompt tokens       72,947
prefill frames      73
decode frames       11,150
saved prefill       72,874
```

Per-task table and raw records: `results.json`; v1 comparison:
`../jotnar-agent-v1/results.json`.

## Artifacts and hashes

| artifact | sha256 |
|---|---|
| `results.json` | `2841368734f204fda35dd9e5238d0aa981c87ebfaa28968445f2353987704b42` |
| `README.md` | `ff42f06acba3d6e941cb1806a191f120876b1121f4887ba56ee67e63824c5a05` |
| `subset.json` | `eca2984468f76ef56db7bc91bb0fb1d2e700dedb62707fb4582d312bdcaf70ee` |
| `JOTNAR_BACKEND.md` | `8eaec97f443ff6a5c716ec299c253bac64ac22c9e7902367393895efd090c3bc` |
| `jotnar_backend.py` | `306defce0c2d6ff8e3777fc37a297ba48ed4515186c7bbe9510f2babcaaee031` |
| `jotnar_agent_service.py` | `6677bdfd0c114c60ac9f27680d9df3106a425d4f82893969773d84a394e417f7` |
| `agent_tasks.py` | `1fb90a8821ca89df7c8e4602d22317b07033918b96ac7ab7d295ae934f4423c7` |
| `gen_prefill_merged.py` | `3f905511d08658dd88ee0926f99285366bc3cd594b3b552fbfda23187b3b9dfa` |
| `gen_decode_merged.py` | `517563a605d493513b044d734d69b635160d16062083e66af38f04b85f0214a0` |
| `prefill-model-merged-f16.asm` | `09ce51b2b996e9700a1711f148db9937df80ea795086089a807b667e634c012c` |

## Reproduce

```sh
# runtime artifacts (external weights in /tmp/opencode/t2z_direct)
KV_TMAX=4096 python3 scripts/gen_merged_weights.py
KV_TMAX=4096 KV_ASM_OUT=/tmp/opencode/t2z_direct/decode_merged/agent_ipc.asm \
  python3 scripts/gen_decode_merged.py
./target/debug/jotnar build /tmp/opencode/t2z_direct/decode_merged/agent_ipc.asm \
  --payload /tmp/opencode/t2z_direct/decode_merged/shapes.json \
  --outputs TOK --target cuda --shape-only --opt=2 \
  --workdir runs/agent-jotnar --name model
KV_TMAX=4096 KV_PREFILL_S=2048 \
  KV_ASM_OUT=/tmp/opencode/t2z_direct/prefill_merged/prefill.asm \
  python3 scripts/gen_prefill_merged.py
./target/debug/jotnar build /tmp/opencode/t2z_direct/prefill_merged/prefill.asm \
  --payload /tmp/opencode/t2z_direct/prefill_merged/shapes.json \
  --outputs P_TOK --target cuda --shape-only --opt=2 \
  --workdir runs/agent-prefill --name model

QWEN_BACKEND=jotnar python3 bridge/qwen7b-l0-mlp/agent_tasks.py
```

## Boundaries

- Task outcomes, not logits; one prompt sequence per task; single-session
  service.
- The prefill graph is fixed S=2048; the average prompt is ~999 tokens, so an
  S=1024 tier is the next short-prompt tuning step.
- The HF v9 lane remains the default; this lane is selected explicitly.
- 940 s for 16 tasks is a batch-agent baseline, not interactive latency.
- Long-context decode still has the O(L) attention slope; tiled GQA/F16 KV is
  separate work.

## Next

1. **Two-tier prefill** (S=1024 for short prompts, S=2048 for long); if 16/16,
   freeze as the next agent baseline.
2. Deploy to `mintsession2` (192.168.1.195) and build the HIP/ROCm lane with
   the same baseline-first process.
