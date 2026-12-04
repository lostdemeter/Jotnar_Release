# Task suite — 16/16 end-to-end

Status: 2026-12-04. Each task runs the frozen v2 lane with the JSON protocol,
a fresh memory file, a fresh workspace, and a fresh plot directory. Checks are
on the process, artifacts, output keywords, memory, and verification.

| task | pass | tokens | wall s | checks |
|---|---|---:|---:|---|
| `plot_explain` | PASS | 756 | 23.3 | plot + explanation |
| `plot_edges` | PASS | 694 | 22.4 | plot → edge filter → explanation |
| `plot_gray_info` | PASS | 895 | 26.8 | plot → grayscale → dimensions |
| `plot_verify` | PASS | 686 | 21.9 | plot → **verify 840×540** |
| `calc_explain` | PASS | 484 | 16.8 | calc `= 3136` |
| `remember_recall` | PASS | 387 | 14.8 | note stored + recalled |
| `workspace_notes` | PASS | 504 | 17.6 | write → read → **verify “beta”** |
| `workspace_python` | PASS | 781 | 23.9 | write → run `print(2+2)` → `4` |
| `workspace_script` | PASS | 1249 | 35.0 | CSV → script file → run → **verify mean 6** |
| `csv_stats` | PASS | 470 | 17.0 | CSV stats → **verify mean 6** |
| `template_csv_mean` | PASS | 547 | 18.8 | `csv_mean` → verify mean 6 |
| `template_csv_plot` | PASS | 748 | 24.1 | `csv_plot` → **verify 840×540** |
| `template_csv_filter` | PASS | 741 | 23.1 | `csv_filter` → **verify “4,16”** |
| `template_json_count` | PASS | 700 | 22.2 | `json_summary` → **verify “count: 3”** |
| `template_text_upper` | PASS | 558 | 19.0 | `text_upper` → **verify “HELLO WORLD”** |
| `template_sum_numbers` | PASS | 574 | 19.4 | `sum_numbers` → **verify “sum: 15”** |

**16/16 passed**, no protocol errors, no fallback.

## Data layer

| template | what |
|---|---|
| `csv_mean` | mean of a numeric CSV column; optional summary file |
| `csv_group_mean` | grouped mean |
| `csv_filter` | filter rows by `> >= < <= == != contains`; write CSV |
| `csv_plot` | plot two CSV columns to PNG |
| `json_summary` | JSON type/count/keys; optional `count: N` |
| `text_upper` | uppercase a text file |
| `sum_numbers` | sum whitespace-separated integers |
| `text_wordcount` | line/word/char counts |

All templates are fixed scripts, run under bwrap, read
`.template_args.json`, and write only inside the workspace.

`csv_stats` remains the non-template stats path.

## Code path

- `workspace_run` preflights `ast.parse`; a bad one-liner returns `ok:false`
  with a hint, without executing.
- A failed tool call does not pop the subgoal. The loop queues
  `Fix the tool error: …` and retries within the round cap.
- Non-stdlib imports are rejected by the **AST allowlist** before execution,
  with a repair hint. Templates are trusted and may use matplotlib.
- For control flow, the planner is instructed to use `code_lines` (one
  statement per line), not a single-line `code` string.
- A3 measured: first pass 4/8, final 7/8 with repair; the remaining semantic
  failure is covered by `csv_group_mean`. Templates bring the system to 8/8 on
  that set.

## Verification

- `verify` supports file/image/json/text/value/python/all.
- `action=verify` is first-class.
- **Auto-verify:** explicit `verify …` subgoals are parsed deterministically
  (`contains`, `is W×H`, `exists`) and executed without planner drift.
- A failed check queues a repair.

## Workspace and sandbox

- `workspace_write` supports `lines`; `workspace_run` supports `code`,
  `code_lines`, or `file`.
- `workspace_run` is bubblewrap-isolated: no network, read-only system, rw
  workspace, CPU/memory/file limits. See `SANDBOX.md`.

## Run

```bash
export TMPDIR=/tmp/opencode/tmp
export TRITON_CACHE_DIR=/tmp/opencode/triton_cache
python3 bridge/qwen7b-l0-mlp/agent_tasks.py
```

Artifacts: `/tmp/opencode/jobs/task_suite/<task>/workspace/`,
`.../out.txt`, `.../memory.jsonl`, and `results.json`.
