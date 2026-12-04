# Task suite — 12/12 end-to-end

Status: 2026-12-04. Each task runs the frozen v2 lane with the JSON protocol,
a fresh memory file, a fresh workspace, and a fresh plot directory. Checks are
on the process, artifacts, output keywords, memory, and verification.

| task | pass | tokens | wall s | checks |
|---|---|---:|---:|---|
| `plot_explain` | PASS | 784 | 23.8 | plot + explanation |
| `plot_edges` | PASS | 790 | 24.5 | plot → edge filter → explanation |
| `plot_gray_info` | PASS | 718 | 22.8 | plot → grayscale → dimensions |
| `plot_verify` | PASS | 686 | 21.9 | plot → **verify 840×540** |
| `calc_explain` | PASS | 370 | 14.3 | calc `= 3136` |
| `remember_recall` | PASS | 356 | 14.1 | note stored + recalled |
| `workspace_notes` | PASS | 538 | 18.3 | write → read → **verify “beta”** |
| `workspace_python` | PASS | 572 | 19.3 | write → run `print(2+2)` → `4` |
| `workspace_script` | PASS | 1194 | 33.7 | CSV → script file → run → **verify mean 6** |
| `csv_stats` | PASS | 630 | 20.5 | CSV stats → **verify mean 6** |
| `template_csv_mean` | PASS | 677 | 21.7 | `template_run csv_mean` → verify |
| `template_csv_plot` | PASS | 746 | 24.0 | CSV → plot template → **verify 840×540** |

**12/12 passed**, no protocol errors, no fallback.

## Code path

The free-form code gap is handled at the control level:

- `workspace_run` **preflights syntax** with `ast.parse`; a bad one-liner
  returns `ok:false` with a `SyntaxError` and a hint, without executing.
- A **failed tool call does not pop the subgoal**. The loop queues
  `Fix the tool error: …` and retries within the round cap.
- The reliable route is a script file: `workspace_write` with `lines`, then
  `workspace_run` with `file`. `workspace_script` exercises exactly that
  (write `data.csv` + `script.py`, run, verify `mean: 6`).
- For common CSV work, `csv_stats` and the templates avoid code entirely.

## Data layer

- `csv_stats` — count/sum/mean/min/max/stdev, grouped means, summary file.
- `template_list` / `template_run` — `csv_mean`, `csv_group_mean`,
  `csv_plot`, `text_wordcount`; run under bwrap.
- `csv_plot` produces a 7×4.5 in PNG; the suite verifies 840×540.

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
