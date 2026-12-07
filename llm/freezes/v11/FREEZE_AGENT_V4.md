# Freeze — `qwen7b-agent-v4`

Status: 2026-12-04. Frozen agent stack on the frozen v2 lane
(`qwen7b-cache-resid-v1.1`). Tag `qwen7b-agent-v4` points at the commit
containing this file.

v4 adds three things: **MCP wrappers**, a **data/template layer**, and
**deterministic auto-verification**.

## What is frozen

| layer | version |
|---|---|
| model lane | fp16 body + fp32 residual/norm + fp32 head + fp16 KV, greedy |
| protocol | JSON plan / execute / verify / reflect; loop-owned todo |
| memory | L0/L1/L2+, root consolidation, prune/archive, rotation |
| tools | calc, now, remember, recall, plot, image, workspace, verify, data |
| sandbox | bubblewrap: namespaces, no net, ro system, rw workspace |
| MCP | 17 tools, mcp 1.x (`FastMCP`) and 2.x (`MCPServer`) |
| task suite | **11/11** |

## Data + verification

- `csv_stats` — count/sum/mean/min/max/stdev for a numeric CSV column;
  grouped means; optional summary file.
- `template_list` / `template_run` — safe fixed scripts: `csv_mean`,
  `csv_group_mean`, `csv_plot`, `text_wordcount`; run under bwrap.
- **Auto-verify:** `verify <path> contains '<text>'`,
  `verify <path> is W pixels wide and H pixels high`, and
  `verify <path> exists` are parsed and executed deterministically.
- A failed check queues `Fix the failed verification: …`.

## MCP

- 17 tools: `calc`, `now`, `echo`, `workspace_list/read/write/run`, `verify`,
  `csv_stats`, `template_list`, `template_run`, `plot`, `image`, `remember`,
  `recall`, `agent_tools`, `agent_run`.
- Setup: `python3 -m venv --system-site-packages /tmp/opencode/mcp_venv` then
  `/tmp/opencode/mcp_venv/bin/pip install mcp`.
- Verified: 17 tools registered under MCP 2.x; workspace/write → csv_stats →
  verify; template mean and plot; `agent_run` end-to-end.
- stdio transport by default; no auth.

## Frozen results

| check | result |
|---|---|
| task suite | **11/11** |
| task cost | 356–746 tokens, 14–25 s per task |
| lane throughput | 362 tok/s at b=8, 620 tok/s at b=16 (128 tokens) |
| memory brief | 0–456 chars real; capped at 1500 |
| root consolidation | L3:5 (6/4), L3:4 (3/2) at 1000 cycles |
| sandbox | network + `/etc/passwd` blocked; numpy/matplotlib import |

## Hashes

| file | sha256 |
|---|---|
| `agent_protocol.py` | `476185868b0696120ade9cd3554fb453ebfe58684dca2d4b1a57b00b7f6220d4` |
| `prompt_loop.py` | `f580f9d94357787dea6bddf7f724e1615861b73a1ef324fe6f4422ad9ab511c2` |
| `agent_tasks.py` | `010c91f0aa703ed67fd58b0d3cc963437515eb04ffb4c76832b7fdb5b335768a` |
| `mcp_server.py` | `b9a60c4bc42fc62607bafb23604555be131ab4b32532e6429760ec6d3942507f` |
| `MCP.md` | `aba8be341f0cdb9ca830a73725f3e9fa8bc7f2f5ac570ba7bb682f987ace591c` |
| `TASK_SUITE.md` | `9ec1ad24d7238d7a830fe50c3f1a285cf37cefcc5f60697f2a275f32ae7e231d` |
| `WORKSPACE_VERIFY.md` | `cbfd63fcbe8745a5ef2ec920676b1adf291fb6292bf182760d85d071aa3553d0` |
| `AGENT_PROTOCOL.md` | `0bfbfb9086dc369760afa6550979d21838f0a87bcbeb6e96ec872ba0e7e0bba2` |

## Reproduce

```bash
export TMPDIR=/tmp/opencode/tmp
export TRITON_CACHE_DIR=/tmp/opencode/triton_cache
export CPATH=$HOME/.local/pydev/include/python3.12:$HOME/.local/pydev/include
export CPLUS_INCLUDE_PATH=$CPATH

python3 bridge/qwen7b-l0-mlp/agent_tasks.py

# MCP server
python3 -m venv --system-site-packages /tmp/opencode/mcp_venv
/tmp/opencode/mcp_venv/bin/pip install mcp
/tmp/opencode/mcp_venv/bin/python bridge/qwen7b-l0-mlp/mcp_server.py
```

## Caveats

- MCP is stdio-only by default; no auth or remote exposure.
- The MCP server runs in its venv; sandboxed scripts use `/usr/bin/python3`
  plus `PYTHONPATH` to `~/.local`.
- bubblewrap is per-task isolation, not a multi-tenant boundary; no GPU.
- The 7B planner still occasionally repeats a tool instead of switching to
  `next`; auto-verify and the caps bound the damage.
- Free-form CSV → code → summary remains a planner/codegen gap; the data layer
  covers common cases.

## Tag map

| tag | meaning |
|---|---|
| `qwen7b-fp32-head-v1` | full-forward fp32-head lane |
| `qwen7b-cache-resid-v1` / `v1.1` | cache + fp32 residual lane / + stress |
| `qwen7b-agent-v1` | protocol + memory + plot/image, 5/5 |
| `qwen7b-agent-v2` | + workspace + verify, 8/8 |
| `qwen7b-agent-v3` | + bubblewrap sandbox, 8/8 |
| **`qwen7b-agent-v4`** | + MCP + data/templates + auto-verify, 11/11 |
