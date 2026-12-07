# Freeze — `qwen7b-agent-v2`

Status: 2026-12-04. Frozen agent stack on the frozen v2 lane
(`qwen7b-cache-resid-v1.1`). Tag `qwen7b-agent-v2` points at the commit
containing this file.

v2 adds the two missing capabilities: a real workspace and first-class
verification.

## What is frozen

| layer | version |
|---|---|
| model lane | fp16 body + fp32 residual/norm + fp32 head + fp16 KV, greedy |
| protocol | strict JSON plan / execute / verify / reflect |
| planning | plan decomposition, multi-`then` split, per-cycle reflection |
| memory | L0/L1/L2+, root consolidation, prune/archive, rotation |
| tools | calc, now, remember, recall, plot, image, workspace, verify |
| task suite | **8 end-to-end tasks** |

## Frozen results

| check | result |
|---|---|
| task suite | **8/8** |
| task cost | 356–927 tokens, 14–27 s per task |
| lane throughput | 362 tok/s at b=8, 620 tok/s at b=16 (128 tokens) |
| memory brief | 0–456 chars real; capped at 1500 |
| root consolidation | L3:5 (6/4) and L3:4 (3/2) at 1000 cycles |
| active memory with prune | 23 recs / 7.8 KB (6/4), 14 / 4.7 KB (3/2) |

## Workspace + verification

- `workspace_write` supports `lines`; `workspace_run` supports `code`,
  `code_lines`, or `file`.
- `workspace_run` is Python `-I`, minimal env, 10 s default timeout, 20k output
  cap, `cwd` in the workspace.
- `verify` checks file, image, json, text, value, python, and all.
- `action=verify` is first-class; a failed check queues
  `Fix the failed verification: …` as the next subgoal.
- Writes stay under `QWEN_WORKSPACE`; reads also allow `QWEN_PLOT_DIR`.

**Security note:** this is a convenience sandbox, not a security boundary.
There is no network isolation or OS confinement; do not expose it to untrusted
input.

## Hashes

| file | sha256 |
|---|---|
| `agent_protocol.py` | `d0588434d9b4a1ca7ab689abc9b21a0a7e64e571a147be5f4c2e7281495cc3a4` |
| `prompt_loop.py` | `073bea9fb2518db92bdbf742a6d87bc8fc9df1ceac67d63627804cd111c42ce1` |
| `agent_tasks.py` | `cf7384812457025388f6270392ae8c1889061e4979f8262bfa4a4a981ae80ab7` |
| `memory_growth_bench.py` | `7d0f237c50c47e13deadc769f4ba0c1c8784b4ca6d414c0234d1f1d1cd8a358d` |
| `AGENT_PROTOCOL.md` | `6c06e06da9f04ecb0934787415e4c3b129b4e64c553cdc2a9e9788713f8d1e25` |
| `TASK_SUITE.md` | `e8deda705269f0974cb3cdf188e39cace6df44b4374a824e7098d86b7405bc61` |
| `WORKSPACE_VERIFY.md` | `0631adb78298d5ca4c8b4d749285431201827e41f63d1d68ff7b8d5d110b6eac` |

## Reproduce

```bash
export TMPDIR=/tmp/opencode/tmp
export CPATH=$HOME/.local/pydev/include/python3.12:$HOME/.local/pydev/include
export CPLUS_INCLUDE_PATH=$CPATH
export TRITON_CACHE_DIR=/tmp/opencode/triton_cache

python3 bridge/qwen7b-l0-mlp/agent_tasks.py
```

## Known gap

A harder CSV → mean → summary → verify task still fails on the 7B planner
(malformed one-line CSV, invalid `with` after a semicolon, wrong verify check,
repeated bad code). The workspace tools worked; the limitation is
planner/code generation. Mitigations: `lines`/`code_lines`/`file`, explicit
goals, verify examples, and dedicated data tools.

## Not included

- OS-level sandbox / network isolation.
- MCP wrappers for the workspace/verify tools.
- A dedicated `csv_stats` / code-template registry.
