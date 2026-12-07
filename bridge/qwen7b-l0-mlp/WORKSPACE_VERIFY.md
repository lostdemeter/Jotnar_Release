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
| `audio` | `{"check":"audio","path":"speech.wav","min_seconds":1.0,"sample_rate":22050}` |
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

## Auto-verification

Explicit `verify …` subgoals are parsed deterministically and executed without
asking the planner to choose an action:

- `verify <path> contains '<text>'`
- `verify <path> is W pixels wide and H pixels high`
- `verify <path> is W x H`
- `verify <path> exists`

The loop runs the check, pops the subgoal on success, or queues
`Fix the failed verification: …` on failure. This makes verification stable
even when the 7B planner drifts.

## Data tools

| tool | what |
|---|---|
| `csv_stats` | count/sum/mean/min/max/stdev for a numeric CSV column; grouped means; summary file |
| `template_list` | list safe templates and schemas |
| `template_run` | run `csv_mean`, `csv_group_mean`, `csv_filter`, `csv_plot`, `json_summary`, `text_upper`, `sum_numbers`, `text_wordcount` in bwrap |

Templates are fixed scripts, not generated code. They read
`.template_args.json` and write only inside the workspace. `csv_plot` produces
a 840×540 PNG at the default figure size.

## Code path

- `workspace_run` preflights `ast.parse` and a **stdlib import allowlist**
  before executing. Syntax and third-party imports return `ok:false` with a
  hint and do not start a subprocess.
- A **failed tool call does not pop the subgoal**. The loop queues
  `Fix the tool error: …` and retries within the round cap.
- The reliable route is a script file: `workspace_write` with `lines`, then
  `workspace_run` with `file`.
- `workspace_script` exercises exactly that: write `data.csv` + `script.py`,
  run the file, verify `mean: 6`.

## Check details

`verify` now returns structured detail, not just `ok`:

| check | detail |
|---|---|
| `file` | `exists`, `bytes`, `min_bytes`, hint |
| `image` | `expected` vs `actual` width/height/mode |
| `audio` | `seconds`, `sample_rate`, `channels`, `sample_width`, `bytes` |
| `json` | `keys`, `missing` |
| `text` | `found`, `chars`, `sample` (first 200 chars) |
| `value` | `delta` |
| `python` | `returncode`, `stdout`, `stderr` |
| `all` | per-check results |

A failed auto-verify queues `Fix the failed verification: <detail>`.

**A3 note:** richer task-check details were added to the repair prompt, but A3
remained 7/8. The remaining `csv_group` failure was an f-string newline plus
missing grouping; the `csv_group_mean` template closes it. Details help, but
they do not replace a template for known patterns.

## Suite — 16/16

See `TASK_SUITE.md`. The data tasks now cover stats, mean, group mean, filter,
plot, JSON count, upper, and sum, alongside the plot, workspace, verify, calc,
and memory tasks.

## The hard task we tried

Goal: write `data.csv` (x,y), run Python to compute the mean of y, write
`summary.txt`, and verify it contains `mean: 6`.

The 7B planner produced a malformed one-line CSV, then invalid Python (`with`
after a semicolon), chose a `file` check instead of a content check, and
repeated the same bad code. The files `data.csv` and `script.py` were created,
but `summary.txt` was not.

This is a **planner/code-generation limit**, not a workspace-tool failure. The
data layer now covers the common cases without codegen; the reliable script
route is `lines` + `workspace_run file`. For free-form code, the mitigations
are:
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
