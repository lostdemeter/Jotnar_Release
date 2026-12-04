# Workspace and verification

Status: 2026-12-04. The two capabilities the agent was missing: a real
workspace and a first-class way to check its own work.

## Workspace

| tool | what |
|---|---|
| `workspace_list` | list files under the workspace |
| `workspace_read` | read a text file (workspace or plot root) |
| `workspace_write` | write/append text or a `lines` array under the workspace |
| `workspace_run` | run Python (`-I`) with a timeout; `code`, `code_lines`, or `file` |

- `QWEN_WORKSPACE` is the write root; reads also allow `QWEN_PLOT_DIR`.
- Paths are resolved and must stay under the allowed roots.
- `workspace_run` runs under **bubblewrap** by default: user/pid/net/ipc/uts/
  cgroup namespaces, `--cap-drop ALL`, read-only system, read-write workspace,
  **no network**, tmpfs `/tmp`, CPU/memory/file limits, 10 s default timeout,
  20k output caps.
- `QWEN_SANDBOX=bwrap|auto|off`; `bwrap` fails closed. See `SANDBOX.md`.
- It is per-task isolation, not a multi-tenant security boundary.

## Verification

`verify` checks:

| check | example |
|---|---|
| `file` | `{"check":"file","path":"notes.txt","min_bytes":1}` |
| `image` | `{"check":"image","path":"plot.png","width":840,"height":540}` |
| `json` | `{"check":"json","path":"out.json","keys":["id"]}` |
| `text` | `{"check":"text","path":"summary.txt","contains":"mean: 6"}` |
| `value` | `{"check":"value","value":6,"expected":6,"tol":0}` |
| `python` | `{"check":"python","code":"assert open('x').read()==... "}` |
| `all` | a list of checks |

The planner protocol now has a first-class `verify` action:

```json
{"action": "verify",
 "checks": [{"check": "text", "path": "summary.txt",
             "contains": "mean: 6"}]}
```

If a check fails, the loop replaces the current subgoal with
`Fix the failed verification: <detail>` so the next action repairs it. If it
passes, the subgoal is popped. This is bounded by the normal round/token/time
caps.

## Suite — 8/8

| task | pass | checks |
|---|---|---|
| `plot_explain` | PASS | plot + explanation |
| `plot_edges` | PASS | plot → edge image → explanation |
| `plot_gray_info` | PASS | plot → grayscale → dimensions |
| `plot_verify` | PASS | plot → **verify image 840×540** |
| `calc_explain` | PASS | calc `= 3136` |
| `remember_recall` | PASS | durable note + recall |
| `workspace_notes` | PASS | write `alpha/beta/gamma` → read → **verify contains “beta”** |
| `workspace_python` | PASS | write `print(2+2)` → run → state `4` |

The suite now writes per-task workspaces and full outputs:
`/tmp/opencode/jobs/task_suite/<task>/workspace/`,
`.../out.txt`, `.../memory.jsonl`, and `results.json`.

## The hard task we tried

Goal: write `data.csv` (x,y), run Python to compute the mean of y, write
`summary.txt`, and verify it contains `mean: 6`.

The 7B planner produced a malformed one-line CSV, then invalid Python (`with`
after a semicolon), chose a `file` check instead of a content check, and
repeated the same bad code. The files `data.csv` and `script.py` were created,
but `summary.txt` was not.

This is a **planner/code-generation limit**, not a workspace-tool failure. The
mitigations are:
- `lines` / `code_lines` / `file` for multi-line inputs (already added),
- explicit goals with the exact script lines,
- verification examples in the planner prompt,
- dedicated data tools (`csv_stats`) or a code-template registry for reliable
  data tasks.

## Caveats

- bubblewrap is per-task isolation, not a multi-tenant security boundary;
  `~/.local` is read-only bound for packages, and no GPU devices are bound.
  Keep untrusted input out.
- Verify checks are structural (bytes, dimensions, text, JSON keys, exit code);
  they do not prove semantic correctness.
- The suite is a smoke gate; the hard codegen task remains a known gap.

## Artifacts

- `agent_tasks.py` — 8-task suite.
- `agent_protocol.py` — workspace tools, verify checks, verify action.
- `prompt_loop.py` — workspace env, verify action, repair-on-failure.
- `/tmp/opencode/jobs/task_suite/results.json` + per-task outputs.
