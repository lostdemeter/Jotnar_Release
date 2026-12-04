# Experiment A2 — planner serialization

Status: 2026-12-04. Same 8 tasks as Experiment A, but the model must emit a
planner JSON tool call instead of raw code. This isolates the **serialization**
gap from raw code generation.

## Forms

- **code** — `workspace_run {"code": "<one-line program>"}`
- **code_lines** — `workspace_run {"code_lines": ["line 1", "line 2"]}`
- **file** — a bare two-step prompt: `workspace_write {"lines": [...]}` then
  `workspace_run {"file": "script.py"}`

## Results

| form | JSON | args | syntax | runs | task |
|---|---:|---:|---:|---:|---:|
| **code** | 8/8 | 8/8 | **3/8** | 2/8 | 2/8 |
| **code_lines** | 8/8 | 8/8 | **7/8** | 4/8 | 4/8 |
| file | 7/8 | 4/8 | 0/8 | 0/8 | 0/8 |

**The `file` row is not a valid measurement.** The bare two-step prompt made the
model treat it as a multi-step plan: it invented `workspace_read`, `python`,
`cat`, and `parse` tools. The actual `workspace_write` + `workspace_run` path is
handled by the agent loop, and `workspace_script` passes 12/12.

## Why `code` collapsed

The raw code prompt in Experiment A produced **8/8 syntactically valid
one-liners**. The same tasks inside the planner JSON envelope produced **3/8**.
The failures are all the same shape:

```python
with open('input.txt') as f: data = f.read() with open('out.txt', 'w') as g: ...
```

The model compresses control flow into a single JSON string and puts
`with`/`for`/`if` after `;`, which Python rejects. Examples:

- `csv_group`: `import csv; with open(...) as f: ...; with open(...) as g: for ...`
- `json_count`: `import json; with open(...) as f: data=...; with open(...) as f: ...`
- `word_count`, `sum_numbers`, `copy_rename`: the same pattern.

`code_lines` restores syntax to **7/8**: the remaining syntax failure is an
indentation error in `text_upper`. The other failures are semantic:

- `csv_mean`, `csv_filter`, `csv_group`: `import pandas` despite “standard
  library only.” The sandbox has no pandas.
- `text_upper`: indentation error.
- Two tasks pass cleanly.

## Fix applied

Planner rules added:

- For code with `with`/`for`/`if`/`def`/`class`, plan a **`code_lines`** call,
  one statement per line.
- Use `code` only for a single simple statement; never put a compound statement
  after `;`.

Re-gated the 12-task suite: **12/12 still pass**.

## Findings

1. **The planner JSON envelope is the serialization gap.** Raw one-liners were
   8/8 syntactically valid; the same code in a `code` argument was 3/8.
2. **`code_lines` is the canonical representation.** It restores syntax to 7/8
   and keeps the tool call simple. It should be the default for control flow.
3. **The remaining gap is semantic/instruction-following.** pandas imports and
   one indentation error are model behavior, not serialization.
4. **Templates remain the reliable path for data.** They avoid both the
   serialization and the semantic failure.
5. **No evidence for weight/activation manipulation.** The fix is at the
   representation/planner layer, and it is already gated.

## Yarn-ball reading

- The ideal code object is a valid program. The bounded representation is the
  one-line JSON string. The gap fiber is the set of control-flow programs that
  cannot be compressed into that representation.
- `code_lines` is the canonical form; `ast.parse` + run + task check are the
  gates.
- The model’s residual semantic errors are the “interior” of the bounded
  object; they are not closed by representation alone.

## Next

1. **A3:** runtime repair on the planner `code` form with 2–3 rounds; measure
   whether semantic errors (pandas, indentation) get fixed.
2. **Template coverage:** `csv_filter`, `json_summary`, `text_upper`,
   `sum_numbers`.
3. **Stdlib-only prompt/repair:** explicitly reject imports outside a small
   allowlist in the workspace preflight, with a repair hint.
4. **B:** φ-lattice closure probe; **C:** steering/fine-tune only if A3 and
   templates leave a capability gap.

## Artifacts

- `planner_serialization_bench.py`
- `/tmp/opencode/jobs/planner_ser/results.json`
- `CODE_FORM_BENCH.md` (Experiment A)
