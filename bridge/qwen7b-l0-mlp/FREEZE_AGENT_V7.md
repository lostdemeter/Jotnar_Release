# Freeze — `qwen7b-agent-v7`

Status: 2026-12-04. Frozen agent stack on the frozen v2 lane
(`qwen7b-cache-resid-v1.1`). Tag `qwen7b-agent-v7` points at the commit
containing this file.

v7 adds the **stdlib import gate**, **structured verify details**, and the
first **φ-lattice probe**.

## What is frozen

| layer | version |
|---|---|
| model lane | fp16 body + fp32 residual/norm + fp32 head + fp16 KV, greedy |
| protocol | JSON plan / execute / verify / reflect; loop-owned todo |
| memory | L0/L1/L2+, root consolidation, prune/archive, rotation |
| tools | calc, now, remember, recall, plot, image, workspace, verify, data |
| templates | csv_mean, csv_group_mean, csv_filter, csv_plot, json_summary, text_upper, sum_numbers, text_wordcount |
| sandbox | bubblewrap + stdlib import allowlist |
| MCP | 17 tools, mcp 1.x and 2.x |
| task suite | **16/16** |

## New in v7

- **Stdlib import allowlist:** `workspace_run` parses imports and rejects
  non-stdlib packages before executing, with a repair hint. Workspace-local
  modules are allowed; `template_run` is trusted (matplotlib templates work).
  Dynamic imports are not caught.
- **Structured verify details:** expected/actual image dimensions, text sample,
  JSON missing keys, value delta, and python stdout/stderr. Auto-verify and
  failed-tool repair consume these details.
- **φ-lattice probe:** `phi_lattice_probe.py` encodes Qwen2 weights and
  activations in the T2 φ form, checks ×φ / ÷φ closure, and compares bases at
  matched spacing.

## Frozen results

| check | result |
|---|---|
| task suite | **16/16** |
| A3 (planner repair) | first 4/8, final **7/8**; templates close the last |
| stdlib gate | pandas/numpy blocked before execution |
| φ closure | level 1.0000, mantissa 1.0000 (×φ and ÷φ) |
| φ fit | competitive but **not best** on this sample; residual entropy 5.6–6.0 / 6 |
| lane throughput | 362 tok/s at b=8, 620 tok/s at b=16 (128 tokens) |
| sandbox | network + `/etc/passwd` blocked; numpy/matplotlib import |

## Hashes

| file | sha256 |
|---|---|
| `agent_protocol.py` | `500e815b545c2fb4dd6ad2c009ecd81be4eb5772bd1535a3970bcc5123d47ee5` |
| `prompt_loop.py` | `83e31f621ce60f2030ca1de10c21ceb43992aa0b73760016ce855c00d68317a2` |
| `agent_tasks.py` | `1dacbcc33ff2ba84a21e290e3e6a50b2242e9622b20f80cce1b2ebe83dc2e8c0` |
| `mcp_server.py` | `b9a60c4bc42fc62607bafb23604555be131ab4b32532e6429760ec6d3942507f` |
| `SANDBOX.md` | `62c4509579578b744a32f57eaaf902951c5e0ea3fdc66d531dc7c61829a212af` |
| `WORKSPACE_VERIFY.md` | `479c289d4f2f0345c26dc088e0a11d88668f901418d62ee1b1214b0dd3987d03` |
| `AGENT_PROTOCOL.md` | `1ba7a77ce3d7d948dcc3938d2a62dd90b6e91bc187de913fc50b8422847306d2` |
| `TASK_SUITE.md` | `5a8fc236188948293d2ae99d03ce0120f41aba3ee09fd3f8e697d8ae7894ef36` |
| `PHI_LATTICE_PROBE.md` | `5fa8ad87aab9debfb7d5c540a87ae065a3b792d63b0fff0f96d613a2a44b22c1` |
| `code_form_bench.py` | `4427db22be77e7c09d69acac3f1f300ff70229f09238910ea742cd7b7c7efc97` |
| `planner_repair_bench.py` | `e919d079659d0f9959d698fce856ce7632ff4b87356c0f88a4a2c47c3e0baa7f` |

## Reproduce

```bash
export TMPDIR=/tmp/opencode/tmp
export TRITON_CACHE_DIR=/tmp/opencode/triton_cache
export CPATH=$HOME/.local/pydev/include/python3.12:$HOME/.local/pydev/include
export CPLUS_INCLUDE_PATH=$CPATH

python3 bridge/qwen7b-l0-mlp/agent_tasks.py
python3 bridge/qwen7b-l0-mlp/phi_lattice_probe.py
```

## Caveats

- The stdlib gate is AST-level; dynamic imports are not caught.
- `template_run` is trusted; templates may use matplotlib.
- The φ probe is a 4k–5k sample, one prompt for activations, level-only fit.
  It does **not** claim model automorphy or a manipulation handle.
- MCP is stdio-only by default; bubblewrap is per-task isolation, not a
  multi-tenant boundary.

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
| `qwen7b-agent-v6` | + template coverage, 16/16 |
| **`qwen7b-agent-v7`** | + stdlib gate + verify details + φ probe, 16/16 |
