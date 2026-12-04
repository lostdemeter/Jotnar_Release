# Freeze — `qwen7b-agent-v6`

Status: 2026-12-04. Frozen agent stack on the frozen v2 lane
(`qwen7b-cache-resid-v1.1`). Tag `qwen7b-agent-v6` points at the commit
containing this file.

v6 adds **template coverage** for the data/code failures found in Experiments
A, A2, and A3.

## What is frozen

| layer | version |
|---|---|
| model lane | fp16 body + fp32 residual/norm + fp32 head + fp16 KV, greedy |
| protocol | JSON plan / execute / verify / reflect; loop-owned todo |
| memory | L0/L1/L2+, root consolidation, prune/archive, rotation |
| tools | calc, now, remember, recall, plot, image, workspace, verify, data |
| templates | csv_mean, csv_group_mean, csv_filter, csv_plot, json_summary, text_upper, sum_numbers, text_wordcount |
| sandbox | bubblewrap: namespaces, no net, ro system, rw workspace |
| MCP | 17 tools, mcp 1.x and 2.x |
| task suite | **16/16** |

## Experiments

| experiment | result |
|---|---|
| A: raw code forms | oneline syntax 8/8, task 5/8; lines 6/8; template 2/2 |
| A2: planner serialization | `code` syntax 3/8; `code_lines` 7/8; `file` prompt artifact |
| A3: planner repair | first 4/8, final **7/8**; templates close the last task |

The key finding: raw one-liner syntax is fine; the **planner JSON envelope**
collapses `code` syntax, and `code_lines` restores it. The remaining failures
are semantic and are covered by templates.

## Frozen results

| check | result |
|---|---|
| task suite | **16/16** |
| task cost | 387–1249 tokens, 15–35 s per task |
| lane throughput | 362 tok/s at b=8, 620 tok/s at b=16 (128 tokens) |
| memory brief | 0–456 chars real; capped at 1500 |
| root consolidation | L3:5 (6/4), L3:4 (3/2) at 1000 cycles |
| sandbox | network + `/etc/passwd` blocked; numpy/matplotlib import |
| MCP | 17 tools registered under MCP 2.x |

## Hashes

| file | sha256 |
|---|---|
| `agent_protocol.py` | `3a8287e32f609db97bf43375203276cf1984651512dcde3e799fd65864f5220f` |
| `prompt_loop.py` | `83e31f621ce60f2030ca1de10c21ceb43992aa0b73760016ce855c00d68317a2` |
| `agent_tasks.py` | `1dacbcc33ff2ba84a21e290e3e6a50b2242e9622b20f80cce1b2ebe83dc2e8c0` |
| `mcp_server.py` | `b9a60c4bc42fc62607bafb23604555be131ab4b32532e6429760ec6d3942507f` |
| `TASK_SUITE.md` | `11b7b6fa100b38fa077c193cccd3fdfae76970a47803f94afc0352411e7ca6d5` |
| `WORKSPACE_VERIFY.md` | `0c12f7a753557549f04fc0e3d73fae406e2587c0275ef5ee74d2400513f4035b` |
| `AGENT_PROTOCOL.md` | `0b038b050c68b5e4ff995e14a1f22371af70f1d2c19e6f7a2ef581f55f98f19c` |
| `CODE_FORM_BENCH.md` | `9c8954510e8f266412c7030cdc2e9036fe6ed5ce7b00314c7b576dc36a3495b8` |
| `PLANNER_SERIALIZATION.md` | `9c3dfce8f640cb7d97d4adb62bddd46510503a9ce402ec593c0fb2bf45f2a9e3` |
| `PLANNER_REPAIR.md` | `10f1640eebf2c02da2b224fedf8b4261bcd7d04da968a8e36903f06b48c73bc0` |

## Reproduce

```bash
export TMPDIR=/tmp/opencode/tmp
export TRITON_CACHE_DIR=/tmp/opencode/triton_cache
export CPATH=$HOME/.local/pydev/include/python3.12:$HOME/.local/pydev/include
export CPLUS_INCLUDE_PATH=$CPATH

python3 bridge/qwen7b-l0-mlp/agent_tasks.py

# experiments
python3 bridge/qwen7b-l0-mlp/code_form_bench.py
python3 bridge/qwen7b-l0-mlp/planner_serialization_bench.py
python3 bridge/qwen7b-l0-mlp/planner_repair_bench.py
```

## Caveats

- Free-form novel code still relies on repair or a template; the model’s
  semantic code quality is the remaining gap.
- MCP is stdio-only by default; no auth or remote exposure.
- bubblewrap is per-task isolation, not a multi-tenant boundary; no GPU.
- The yarn ball’s empirical bridge to model weights/activations remains open;
  these experiments do not claim weight/activation manipulation.

## Tag map

| tag | meaning |
|---|---|
| `qwen7b-fp32-head-v1` | full-forward fp32-head lane |
| `qwen7b-cache-resid-v1` / `v1.1` | cache + fp32 residual lane / + stress |
| `qwen7b-agent-v1` | protocol + memory + plot/image, 5/5 |
| `qwen7b-agent-v2` | + workspace + verify, 8/8 |
| `qwen7b-agent-v3` | + bubblewrap sandbox, 8/8 |
| `qwen7b-agent-v4` | + MCP + data/templates + auto-verify, 11/11 |
| `qwen7b-agent-v5` | + syntax preflight + failed-tool repair, 12/12 |
| **`qwen7b-agent-v6`** | + template coverage, 16/16 |
