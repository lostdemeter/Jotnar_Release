# Freeze — `qwen7b-agent-v1`

Status: 2026-12-04. Frozen agent stack on the frozen v2 lane
(`qwen7b-cache-resid-v1.1`). Tag `qwen7b-agent-v1` points at the commit
containing this file.

This is the agent layer, not a new numeric lane: the model and cache are still
the v2 lane.

## What is frozen

| layer | version |
|---|---|
| model lane | fp16 body + fp32 residual/norm + fp32 head + fp16 KV, greedy |
| protocol | strict JSON plan / execute / reflect; loop-owned todo |
| planning | plan decomposition, `then`-clause split, per-cycle reflection |
| memory | L0/L1/L2+, root consolidation at max level, prune/archive, rotation |
| tools | `calc`, `now`, `remember`, `recall`, `plot`, `image`, `last_artifact` |
| task suite | 5 end-to-end tasks |

## Frozen results

| check | result |
|---|---|
| task suite | **5/5** (plot/explain, plot/edges, plot/grayscale/info, calc, memory) |
| task cost | 412–756 tokens, 15–24 s per task |
| lane throughput | 362 tok/s at b=8, 620 tok/s at b=16 (128 tokens) |
| memory brief | 0–456 chars real; capped at 1500 |
| planner prompt | 1.9–2.6k chars (~475–651 tokens) |
| root consolidation | L3:5 (6/4) and L3:4 (3/2) at 1000 cycles |
| active memory with prune | 23 recs / 7.8 KB (6/4), 14 / 4.7 KB (3/2) |

## Hashes

| file | sha256 |
|---|---|
| `agent_protocol.py` | `efe2b3f85f26598f40eee911f61f6ec35aa84494a25ac704f9d75c2400fe6617` |
| `prompt_loop.py` | `63415e7d08d163d4b9dc24715c230fb7957dcd5dc15a709fd915cdbe2fe41fbe` |
| `agent_tasks.py` | `35e1501c41158ea5768566967c1c935d92cc32284eeecfe9244bb5d06cd9361c` |
| `memory_growth_bench.py` | `7d0f237c50c47e13deadc769f4ba0c1c8784b4ca6d414c0234d1f1d1cd8a358d` |
| `AGENT_PROTOCOL.md` | `0237547511b1b0a0091697b055c36f21f8d51390962f0766567e20941dd7ee23` |
| `TASK_SUITE.md` | `5b4e9bcbf772532c2c275c1f07945205db4b084226f200f1ce27b243b65477a0` |
| `MEMORY_GROWTH.md` | `3cf6f7d5f3a538791c8e321d883a2644df6df110d8fdbbfdab6af4928f29bd03` |

## Reproduce

```bash
export CPATH=$HOME/.local/pydev/include/python3.12:$HOME/.local/pydev/include
export CPLUS_INCLUDE_PATH=$CPATH
export TRITON_CACHE_DIR=/tmp/opencode/triton_cache

# end-to-end suite
python3 bridge/qwen7b-l0-mlp/agent_tasks.py

# single chained task
python3 bridge/qwen7b-l0-mlp/prompt_loop.py \
  --goal "Use the plot tool to plot y = x**2, then apply an edge filter, then explain." \
  --mode agent --rounds 4 --tools plot,image,calc

# memory growth
python3 bridge/qwen7b-l0-mlp/memory_growth_bench.py
```

## Not included (next)

- `workspace` (sandboxed file I/O and Python).
- `verify` (first-class checks and a verification step).
- MCP wrappers for the new tools.

## Caveats

- The 7B planner still occasionally duplicates or omits steps; the loop-owned
  todo and `then` split mitigate it, but do not eliminate it.
- Task-suite checks are smoke tests, not correctness proofs.
- The workspace is not yet sandboxed because it does not exist in this tag.
- Exact T2 remains the guaranteed reference; this is the agent stack.
