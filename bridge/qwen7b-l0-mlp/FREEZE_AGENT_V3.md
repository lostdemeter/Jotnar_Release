# Freeze — `qwen7b-agent-v3`

Status: 2026-12-04. Frozen agent stack on the frozen v2 lane
(`qwen7b-cache-resid-v1.1`). Tag `qwen7b-agent-v3` points at the commit
containing this file.

v3 adds the isolation layer: `workspace_run` executes under **bubblewrap** by
default.

## What is frozen

| layer | version |
|---|---|
| model lane | fp16 body + fp32 residual/norm + fp32 head + fp16 KV, greedy |
| protocol | strict JSON plan / execute / verify / reflect |
| planning | plan decomposition, multi-`then` split, per-cycle reflection |
| memory | L0/L1/L2+, root consolidation, prune/archive, rotation |
| tools | calc, now, remember, recall, plot, image, workspace, verify |
| sandbox | bubblewrap: namespaces, no net, ro system, rw workspace |
| task suite | **8/8 under bwrap** |

## Sandbox policy

| item | setting |
|---|---|
| namespaces | `--unshare-all` (user, pid, net, ipc, uts, cgroup) |
| caps | `--cap-drop ALL` |
| env | `--clearenv`, `HOME=/workspace` |
| system | `/usr`, `/lib`, `/lib64`, `/bin`, `/sbin` ro |
| packages | `~/.local` ro; `PYTHONPATH` to site-packages |
| runtime | `/etc/ld.so.cache`, `/etc/fonts` ro |
| workspace | **rw**, bind-mounted at `/workspace` |
| network | **none** |
| limits | CPU, 2 GB AS, 64 MB file, 256 fds |
| timeout | 10 s default, max 60 s |

`workspace_run` fails closed if `bwrap` is missing. `QWEN_SANDBOX=auto` uses it
when available; `off` is the unsandboxed debug path.

## Verified

| check | result |
|---|---|
| cwd | `/workspace` |
| numpy / matplotlib | 2.5.3 / 3.11.2 import |
| network | blocked (`OSError`) |
| `/etc/passwd` | blocked (`FileNotFoundError`) |
| host write | workspace file appears |
| full task suite | **8/8** |

## Frozen results

| check | result |
|---|---|
| task suite | **8/8** |
| task cost | 356–927 tokens, 14–27 s per task |
| lane throughput | 362 tok/s at b=8, 620 tok/s at b=16 (128 tokens) |
| memory brief | 0–456 chars real; capped at 1500 |
| root consolidation | L3:5 (6/4), L3:4 (3/2) at 1000 cycles |
| active memory with prune | 23 recs / 7.8 KB (6/4), 14 / 4.7 KB (3/2) |

## Hashes

| file | sha256 |
|---|---|
| `agent_protocol.py` | `7d6f6010261939655404456547ea8ced9c93478b7ad21081de1c9c27ff466bee` |
| `prompt_loop.py` | `f66ed411fa17927d6dfc4966cf265575d9552d5ae3efa5633c528d0a81f4acdc` |
| `agent_tasks.py` | `238982e8c10e5dcc7957131398fe6b8d1170cfe46e1b175e1ce8b936a3cc7331` |
| `SANDBOX.md` | `5df98976a13e83d7f867a0e0c53ed24a0461acd37765ca791116265a8d621e70` |
| `WORKSPACE_VERIFY.md` | `c3c7a49d78d2eb467efe4f615f14c70beda8e684316609beb2546575b22bf94c` |
| `TASK_SUITE.md` | `f74988756cffd9da16681038552d8df43c778b5d3be27a9ab195aa09dd723c71` |
| `AGENT_PROTOCOL.md` | `353924ae8c1b1ce5eac3e3e4f3d00ca0404a3aec41c74b8e49eef418b4716351` |

## Reproduce

```bash
export TMPDIR=/tmp/opencode/tmp
export CPATH=$HOME/.local/pydev/include/python3.12:$HOME/.local/pydev/include
export CPLUS_INCLUDE_PATH=$CPATH
export TRITON_CACHE_DIR=/tmp/opencode/triton_cache

# suite (runs workspace_exec under bwrap)
python3 bridge/qwen7b-l0-mlp/agent_tasks.py

# explicit sandbox mode
python3 bridge/qwen7b-l0-mlp/prompt_loop.py --goal "..." \
  --mode agent --sandbox bwrap
```

## Caveats

- `~/.local` is read-only bound so numpy/matplotlib work; a production
  deployment should use a dedicated venv.
- No GPU devices are bound; CUDA/torch scripts are not expected to work.
- Per-task isolation, not a multi-tenant security boundary; it does not defend
  against kernel exploits.
- A harder CSV → mean → summary → verify task still fails on the 7B planner
  (codegen/format), not the sandbox.

## Tag map

| tag | meaning |
|---|---|
| `qwen7b-fp32-head-v1` | full-forward fp32-head lane |
| `qwen7b-cache-resid-v1` / `v1.1` | cache + fp32 residual lane / + stress |
| `qwen7b-agent-v1` | protocol + memory + plot/image, 5/5 |
| `qwen7b-agent-v2` | + workspace + verify, 8/8 |
| **`qwen7b-agent-v3`** | + bubblewrap sandbox, 8/8 |
