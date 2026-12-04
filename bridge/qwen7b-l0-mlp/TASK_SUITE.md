# Task suite — 8/8 end-to-end

Status: 2026-12-04. Each task runs the frozen v2 lane with the JSON protocol,
a fresh memory file, a fresh workspace, and a fresh plot directory. Checks are
on the process, artifacts, output keywords, memory, and verification.

| task | pass | tokens | wall s | checks |
|---|---|---:|---:|---|
| `plot_explain` | PASS | 786 | 23.9 | plot + explanation |
| `plot_edges` | PASS | 830 | 25.3 | plot → edge filter → explanation |
| `plot_gray_info` | PASS | 927 | 27.4 | plot → grayscale → dimensions |
| `plot_verify` | PASS | 680 | 21.7 | plot → **verify 840×540** |
| `calc_explain` | PASS | 370 | 14.4 | calc `= 3136` |
| `remember_recall` | PASS | 356 | 14.1 | note stored + recalled |
| `workspace_notes` | PASS | 648 | 21.0 | write → read → **verify “beta”** |
| `workspace_python` | PASS | 756 | 23.2 | write → run `print(2+2)` → `4` |

**8/8 passed**, no protocol errors, no fallback.

## Tasks

1. **plot_explain** — plot `y = x**2`, explain the parabola.
2. **plot_edges** — plot, edge filter, explain the edge image.
3. **plot_gray_info** — plot `sin(x)`, grayscale, report 840×540.
4. **plot_verify** — plot, then `verify` the image is 840×540.
5. **calc_explain** — `(17*3+5)**2 = 3136`.
6. **remember_recall** — store/recall “The sky is blue”.
7. **workspace_notes** — write `alpha/beta/gamma`, read it, verify `beta`.
8. **workspace_python** — write `print(2+2)`, run it, state `4`.

## Workspace and verification

- Workspace tools: `workspace_list`, `workspace_read`, `workspace_write`
  (supports `lines`), `workspace_run` (`code`, `code_lines`, or `file`).
- The suite runs with `QWEN_SANDBOX=bwrap`; `workspace_run` is bubblewrap
  isolated (no network, read-only system, rw workspace). See `SANDBOX.md`.
- `verify` checks: file, image, json, text, value, python, all.
- `action=verify` is first-class; a failed check queues
  `Fix the failed verification: …` as the next subgoal.

See `WORKSPACE_VERIFY.md` for the full design and caveats.

## Chained artifacts

`plot` and `image` maintain a **LAST ARTIFACT** pointer; the planner prompt
includes it, and `image` falls back to it when `input_path` is omitted or
`"last"`. That is what makes plot → edges → explain a real chain.

## Known gap

A harder task — CSV → mean → `summary.txt` → verify `mean: 6` — failed on the
7B planner: malformed one-line CSV, invalid `with` after a semicolon, wrong
verify check, repeated bad code. The workspace tools worked; the limitation is
planner/code generation. Mitigations: `lines`/`code_lines`/`file`, explicit
goals, verify examples, and dedicated data tools.

## Run

```bash
python3 bridge/qwen7b-l0-mlp/agent_tasks.py
```

Artifacts: `/tmp/opencode/jobs/task_suite/<task>/workspace/`,
`.../out.txt`, `.../memory.jsonl`, and `results.json`.
