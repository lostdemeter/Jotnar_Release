# Task suite — 11/11 end-to-end

Status: 2026-12-04. Each task runs the frozen v2 lane with the JSON protocol,
a fresh memory file, a fresh workspace, and a fresh plot directory. Checks are
on the process, artifacts, output keywords, memory, and verification.

| task | pass | tokens | wall s | checks |
|---|---|---:|---:|---|
| `plot_explain` | PASS | 784 | 24.0 | plot + explanation |
| `plot_edges` | PASS | 790 | 24.6 | plot → edge filter → explanation |
| `plot_gray_info` | PASS | 718 | 22.8 | plot → grayscale → dimensions |
| `plot_verify` | PASS | 686 | 21.9 | plot → **verify 840×540** |
| `calc_explain` | PASS | 370 | 14.5 | calc `= 3136` |
| `remember_recall` | PASS | 356 | 14.2 | note stored + recalled |
| `workspace_notes` | PASS | 538 | 18.4 | write → read → **verify “beta”** |
| `workspace_python` | PASS | 572 | 19.3 | write → run `print(2+2)` → `4` |
| `csv_stats` | PASS | 630 | 20.5 | CSV stats → **verify mean 6** |
| `template_csv_mean` | PASS | 677 | 21.7 | `template_run csv_mean` → verify |
| `template_csv_plot` | PASS | 746 | 24.1 | CSV → plot template → **verify 840×540** |

**11/11 passed**, no protocol errors, no fallback.

## Data layer

- `csv_stats` — count/sum/mean/min/max/stdev for a numeric column, optional
  grouped means and a summary file.
- `template_list` / `template_run` — safe fixed scripts:
  `csv_mean`, `csv_group_mean`, `csv_plot`, `text_wordcount`.
- Templates run under bwrap, read args from `.template_args.json`, and write
  only inside the workspace.
- `csv_plot` produces a 7×4.5 in PNG; the suite verifies 840×540.

## Verification

- `verify` supports file/image/json/text/value/python/all.
- `action=verify` is first-class.
- **Auto-verify:** an explicit `verify …` subgoal is parsed deterministically
  (`contains`, `is W×H`, `exists`) and executed without asking the planner to
  choose an action. This is why the verification tasks are stable.
- A failed check queues `Fix the failed verification: …` as the next subgoal.

## Workspace and sandbox

- `workspace_write` supports `lines`; `workspace_run` supports `code`,
  `code_lines`, or `file`.
- `workspace_run` is bubblewrap-isolated: no network, read-only system, rw
  workspace, CPU/memory/file limits. See `SANDBOX.md`.
- The suite runs with `QWEN_SANDBOX=bwrap`.

## Known gap

A free-form CSV → code → summary task still fails on the 7B planner
(malformed one-line CSV, invalid `with` after a semicolon, wrong verify check).
The data layer (`csv_stats`, templates) removes that need for common cases.

## Run

```bash
export TMPDIR=/tmp/opencode/tmp
export TRITON_CACHE_DIR=/tmp/opencode/triton_cache
python3 bridge/qwen7b-l0-mlp/agent_tasks.py
```

Artifacts: `/tmp/opencode/jobs/task_suite/<task>/workspace/`,
`.../out.txt`, `.../memory.jsonl`, and `results.json`.
