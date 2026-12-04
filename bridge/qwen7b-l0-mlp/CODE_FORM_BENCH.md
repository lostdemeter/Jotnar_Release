# Experiment A — code-form benchmark

Status: 2026-12-04. Direct code-generation comparison on 8 held-out small
tasks. This is a measurement, not a certificate; the sample is small.

## Setup

- Model: the frozen v2 lane (fp16 body + fp32 residual/norm + fp32 head).
- Each task: a natural-language spec, input files, and an output check.
- Forms:
  - **oneline** — “respond with only a single-line Python program”
  - **lines** — “respond with only a JSON array of lines”
  - **template** — `template_run` where a safe template exists
  - **repair** — if the oneline program fails, feed the error back once and
    ask for a corrected multi-line program
- Execution: `workspace_run` under bwrap, with `ast.parse` preflight.
- Tasks: CSV mean, CSV filter, CSV group mean, JSON count, text upper,
  word count, number sum, copy/rename.

## Results

| form | syntax | runs | task | avg tokens |
|---|---:|---:|---:|---:|
| **oneline** | **8/8** | 5/8 | 5/8 | 192 |
| lines | 6/8 | 6/8 | 6/8 | 448 |
| **template** | **2/2** | **2/2** | **2/2** | 0 |
| repair | 3/3 | 2/3 | 2/3 | 448 |

Per-task task success:

| task | oneline | lines | template | repair |
|---|---|---|---|---|
| csv_mean | ✗ | ✓ | ✓ | ✓ |
| csv_filter | ✗ | ✓ | — | ✓ |
| csv_group | ✗ | ✗ | ✓ | ✗ |
| json_count | ✓ | ✓ | — | — |
| text_upper | ✓ | ✓ | — | — |
| word_count | ✓ | ✓ | — | — |
| sum_numbers | ✓ | ✗ | — | — |
| copy_rename | ✓ | ✓ | — | — |

## What failed

- **csv_mean (oneline):** parsed the CSV header as floats, then indexed an
  `int`; runtime `ValueError`. Repair fixed it with `csv.reader`.
- **csv_filter (oneline):** `import pandas` — the sandbox has no pandas, and
  the prompt said standard library only. Repair fixed it with `csv.DictReader`.
- **csv_group (oneline):** no grouping at all, and formatted a string with
  `:.2f`; runtime `ValueError`. One repair fixed neither the grouping nor the
  type. The template solved it.
- **csv_group (lines):** the line array contained a literal newline inside an
  f-string, producing an unterminated string.
- **sum_numbers (lines):** the JSON array was truncated / never closed, even at
  448 tokens.

## Findings

1. **One-liner syntax is not the gap.** In a direct code prompt, the model
   produced syntactically valid one-liners **8/8**. The agent’s earlier failure
   (`with` after `;`) was a specific serialization/planning artifact, not a
   general inability to write one-liners.
2. **Semantic/task success is the bottleneck.** Oneline 5/8, lines 6/8.
   The model makes logic errors and violates “standard library only.”
3. **The `lines` representation is not strictly better.** It fixes some
   sequencing but introduces JSON/truncation/newline failures. Representation
   matters, but the best representation is task-dependent.
4. **Templates are the canonical form for data tasks.** `csv_mean` and
   `csv_group_mean` were 2/2 with zero model tokens. This is the reliable path.
5. **One runtime repair recovers simple errors, not missing logic.** 2/3
   failures fixed (header parsing, pandas); the grouping failure remained.
   The agent loop already supports multiple repair rounds.

## Yarn-ball reading

- The ideal object is a valid, correct program; the bounded representation is
  the one-line completion or the JSON line array.
- The **gap fiber** here is semantic and representational, not syntactic:
  header parsing, missing stdlib constraint, unterminated f-strings, truncated
  JSON.
- The **canonical form** (template/script file) plus a gate (`ast.parse`, run,
  task check) closes most of the gap for common data tasks.
- This experiment does **not** justify weight/activation manipulation. It shows
  the interface and canonical-form layer is still the highest-leverage fix.
- The yarn ball’s open empirical bridge — do weights/activations respect the
  φ-lattice? — remains untested and separate.

## Next

1. **A2: planner serialization benchmark.** Compare the agent’s tool-call JSON
   with `code` vs `code_lines`/`file` on the same tasks. That isolates the
   agent’s actual failure mode from raw code generation.
2. **Template coverage.** Add `csv_filter`, `json_summary`, `text_upper`,
   `sum_numbers` templates so the semantic failures become canonical.
3. **Multi-repair.** Measure 2–3 repair rounds in the agent loop; the current
   loop supports it but the benchmark used one.
4. **B: φ-lattice closure probe** on a sample of Qwen2 weights/activations,
   only as a measurement.
5. **C: steering/fine-tune** only if A2 + templates leave a capability gap,
   with a held-out syntax + task-success gate.

## Artifacts

- `code_form_bench.py`
- `/tmp/opencode/jobs/code_form/results.json` (code, errors, checks)
