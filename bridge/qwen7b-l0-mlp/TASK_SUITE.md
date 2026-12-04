# Task suite — 5/5 end-to-end

Status: 2026-12-04. Each task runs the frozen v2 lane with the fixed JSON
protocol, a fresh memory file, and a fresh plot directory. Checks are on the
process, artifacts, output keywords, and memory.

| task | pass | PNGs | tokens | wall s | what it checks |
|---|---|---:|---:|---:|---|
| `plot_explain` | PASS | 1 | 560 | 18.9 | plot tool, plot explanation |
| `plot_edges` | PASS | 2 | 717 | 22.7 | plot → edge filter → explanation |
| `plot_gray_info` | PASS | 2 | 756 | 23.6 | plot → grayscale → dimensions |
| `calc_explain` | PASS | 0 | 425 | 15.4 | calc `(17*3+5)**2 = 3136` |
| `remember_recall` | PASS | 0 | 412 | 15.2 | durable note stored and recalled |

**5/5 passed**, no protocol errors, no fallback.

## Tasks

1. **plot_explain** — plot `y = x**2`, 0–10, 11 points; explain the parabola.
2. **plot_edges** — plot, then apply an edge filter; explain the edge image.
3. **plot_gray_info** — plot `sin(x)` 0–6.28, convert to grayscale, report
   width/height (840×540).
4. **calc_explain** — compute `(17*3+5)**2` with `calc`; explain `3136`.
5. **remember_recall** — store “The sky is blue” with `remember`, retrieve it
   with `recall`, state it.

## Chained artifacts

The `plot` and `image` tools maintain a **LAST ARTIFACT** pointer:

- `plot` sets it to the PNG path and the planner prompt includes it.
- `image` accepts `input_path` or falls back to the last artifact when the
  argument is omitted or `"last"`.
- `image` returns the new path, dimensions, mode, and mean intensity, so the
  next step can operate on the transformed image.

For `plot_edges`, the planner used the plot path returned by the first tool
call, then `image` produced the edge PNG. The edge image is
`/tmp/opencode/jobs/task_suite/plot_edges/plots/..._image_edges.png`; the
grayscale sine plot is
`/tmp/opencode/jobs/task_suite/plot_gray_info/plots/..._image_grayscale.png`.

## Notes

- The plan split guard now handles multiple `then` clauses, so
  plot → image → explain becomes three subgoals even when the model proposes
  two.
- The suite runs each task in a subprocess with a per-task `QWEN_PLOT_DIR` and
  memory file; the model reloads per task, so wall time is 15–24 s/task.
- Checks are intentionally modest: clean exit, no protocol error, expected
  artifact count, expected keyword, and memory content. They are a smoke
  suite, not a correctness proof.
- Artifacts and raw results:
  `/tmp/opencode/jobs/task_suite/`, `results.json`.

## Run

```bash
python3 bridge/qwen7b-l0-mlp/agent_tasks.py
```
