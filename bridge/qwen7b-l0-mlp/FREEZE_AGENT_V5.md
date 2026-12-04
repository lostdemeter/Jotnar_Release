# Freeze — `qwen7b-agent-v5`

Status: 2026-12-04. Frozen agent stack on the frozen v2 lane
(`qwen7b-cache-resid-v1.1`). Tag `qwen7b-agent-v5` points at the commit
containing this file.

v5 closes the free-form code gap at the control level: **syntax preflight**,
**failed-tool repair**, and a reliable **script-file path**.

## What is frozen

| layer | version |
|---|---|
| model lane | fp16 body + fp32 residual/norm + fp32 head + fp16 KV, greedy |
| protocol | JSON plan / execute / verify / reflect; loop-owned todo |
| memory | L0/L1/L2+, root consolidation, prune/archive, rotation |
| tools | calc, now, remember, recall, plot, image, workspace, verify, data |
| sandbox | bubblewrap: namespaces, no net, ro system, rw workspace |
| MCP | 17 tools, mcp 1.x and 2.x |
| task suite | **12/12** |

## Code path

- `workspace_run` preflights `ast.parse`; a bad one-liner returns `ok:false`
  with a `SyntaxError` and a hint, without executing.
- A **failed tool call does not pop the subgoal**. The loop queues
  `Fix the tool error: …` and retries within the round cap.
- Reliable route: `workspace_write` with `lines`, then `workspace_run` with
  `file`. `workspace_script` exercises this end-to-end.
- Common CSV work avoids code entirely via `csv_stats` and templates.

## Frozen results

| check | result |
|---|---|
| task suite | **12/12** |
| task cost | 356–1194 tokens, 14–34 s per task |
| lane throughput | 362 tok/s at b=8, 620 tok/s at b=16 (128 tokens) |
| memory brief | 0–456 chars real; capped at 1500 |
| root consolidation | L3:5 (6/4), L3:4 (3/2) at 1000 cycles |
| sandbox | network + `/etc/passwd` blocked; numpy/matplotlib import |
| MCP | 17 tools registered under MCP 2.x |

## Hashes

| file | sha256 |
|---|---|
| `agent_protocol.py` | `38af8cb1bf6b77c953f47b75f22cf48683dacd6dee57dbe937863345112cba91` |
| `prompt_loop.py` | `83e31f621ce60f2030ca1de10c21ceb43992aa0b73760016ce855c00d68317a2` |
| `agent_tasks.py` | `29f752b3fe757bac41ebf968108c37194fa7f3d6e67c467ec1b0c11f326c72f4` |
| `mcp_server.py` | `b9a60c4bc42fc62607bafb23604555be131ab4b32532e6429760ec6d3942507f` |
| `TASK_SUITE.md` | `d2b4d031606bc0f69e05e391ed90d0796299bc314d507b9c022a8067e1b99e25` |
| `WORKSPACE_VERIFY.md` | `bb243cb396d23c904a116e4801554ee9a657c668ace04ce315f2fb837dd6e758` |
| `AGENT_PROTOCOL.md` | `2e859b1a2cfdae9d361a05129f144aed416f896191f471f5f001e6d5a16d4f9f` |
| `MCP.md` | `aba8be341f0cdb9ca830a73725f3e9fa8bc7f2f5ac570ba7bb682f987ace591c` |

## Reproduce

```bash
export TMPDIR=/tmp/opencode/tmp
export TRITON_CACHE_DIR=/tmp/opencode/triton_cache
export CPATH=$HOME/.local/pydev/include/python3.12:$HOME/.local/pydev/include
export CPLUS_INCLUDE_PATH=$CPATH

python3 bridge/qwen7b-l0-mlp/agent_tasks.py
```

## Caveats

- Free-form one-liner code is still fragile; use `lines`/`file`, `csv_stats`,
  or a template.
- MCP is stdio-only by default; no auth or remote exposure.
- bubblewrap is per-task isolation, not a multi-tenant boundary; no GPU.
- The 7B planner still occasionally repeats a tool instead of switching to
  `next`; the failed-tool repair and caps bound the damage.

## Tag map

| tag | meaning |
|---|---|
| `qwen7b-fp32-head-v1` | full-forward fp32-head lane |
| `qwen7b-cache-resid-v1` / `v1.1` | cache + fp32 residual lane / + stress |
| `qwen7b-agent-v1` | protocol + memory + plot/image, 5/5 |
| `qwen7b-agent-v2` | + workspace + verify, 8/8 |
| `qwen7b-agent-v3` | + bubblewrap sandbox, 8/8 |
| `qwen7b-agent-v4` | + MCP + data/templates + auto-verify, 11/11 |
| **`qwen7b-agent-v5`** | + syntax preflight + failed-tool repair, 12/12 |
