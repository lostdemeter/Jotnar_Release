# Experiment A3 — planner runtime repair

Status: 2026-12-04. `code_lines` planner calls with up to **3 attempts**. A
failed attempt feeds the previous program, the error, and a stdlib-only hint
back to the model. Measures first-pass vs final task success.

## Results

| task | first | final | fixed | rounds | tokens |
|---|---|---|---|---|---:|
| csv_mean | ✗ | ✓ | ✓ | 3 | 1344 |
| csv_filter | ✗ | ✓ | ✓ | 2 | 896 |
| csv_group | ✗ | ✗ | ✗ | 3 | 1344 |
| json_count | ✓ | ✓ | — | 1 | 448 |
| text_upper | ✗ | ✓ | ✓ | 2 | 896 |
| word_count | ✓ | ✓ | — | 1 | 448 |
| sum_numbers | ✓ | ✓ | — | 1 | 448 |
| copy_rename | ✓ | ✓ | — | 1 | 448 |

**First pass: 4/8. Final: 7/8. Fixed after first pass: 3.**

Per-attempt aggregate:

| attempt | n | syntax | runs | task |
|---|---:|---:|---:|---:|
| 0 | 8 | 7/8 | 4/8 | 4/8 |
| 1 | 4 | 4/4 | 3/4 | 2/4 |
| 2 | 2 | 1/2 | 1/2 | 1/2 |

## What repair fixed

- **csv_mean:** first attempt parsed the header as data; repaired within 3
  attempts.
- **csv_filter:** first attempt imported pandas; the stdlib hint produced a
  `csv.DictReader` solution.
- **text_upper:** indentation error; repaired to nested `with` blocks.

## What repair did not fix

**csv_group**:

- attempt 0: pandas → `ModuleNotFoundError`;
- attempt 1: switched to `csv`, but printed each row instead of grouping;
  `task check failed`;
- attempt 2: regressed to the schema placeholders `line 1`, `line 2`.

The remaining gap is **semantic aggregation logic**, not serialization. The
safe template `csv_group_mean` already passes this task (2/2 in Experiment A).
So the system-level result is: repair + template = 8/8 on this task set; the
model alone = 7/8.

## Findings

1. **Runtime repair is effective for imports, indentation, and simple logic.**
   3/4 first-pass failures were fixed.
2. **The residual gap is semantic**, and it is exactly what templates cover.
   Repeated repair can regress; cap attempts at 2–3 and prefer a template for
   known patterns.
3. **The agent loop already has this policy:** a failed tool call queues
   `Fix the tool error: …` instead of advancing the subgoal.
4. **The stdlib hint matters.** The sandbox error plus “no pandas/numpy” is
   enough to move the model to `csv`.
5. **No evidence for weight manipulation.** Repair + canonical form + templates
   close the observed failures; the remaining work is semantic coverage.

## Yarn-ball reading

- Repair is a **gate-driven contraction of the gap fiber**: the gate says no,
  the error becomes the next input, and the representation is retried.
- The remaining fiber is semantic (grouping), not representational; a template
  closes it deterministically.
- The model’s raw code syntax was never the main gap; the planner envelope and
  semantic logic were.

## Next

1. **Template coverage:** `csv_filter`, `json_summary`, `text_upper`,
   `sum_numbers` (and `csv_group_mean`, already present).
2. **Stdlib import allowlist preflight:** reject third-party imports with a
   repair hint before running.
3. **Check-detail feedback** for task failures (careful about leaking answers).
4. **B:** φ-lattice closure probe; **C:** steering/fine-tune only if repair +
   templates leave a capability gap.

## Artifacts

- `planner_repair_bench.py`
- `/tmp/opencode/jobs/planner_repair/results.json`
- `PLANNER_SERIALIZATION.md` (A2), `CODE_FORM_BENCH.md` (A)
