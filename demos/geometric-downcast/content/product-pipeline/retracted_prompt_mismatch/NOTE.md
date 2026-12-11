# Retracted run — training/evaluation prompt mismatch

`product_invalid.json`, `log_invalid.txt`.

The first product-pipeline run reported trained product **0.30** (base 0.60) and was read at first
as "coverage destroys the product." It is invalid. The failure signature is in the log: base has
`no_expr` 0 on every shape, trained has `no_expr` 26/40, 40/40, 31/40, … — the trained model stopped
producing parseable completions.

## Cause

Training used the battery/prospective prompt:

    <q>\nWrite one line of Python: print(      +      <expr>)\n

Evaluation used a different prompt and a different extractor:

    <q>\nWrite exactly one line of Python: print(<arithmetic expression>). No prose.
    ... fcr.extract(completion, "code")        # expects a `print(` inside the completion

So the model was trained to continue `expr)` after `print(`, then graded on a prompt that asks it to
emit a whole `print(...)` line and parsed with a function that looks for `print(` in the completion.
It emitted continuations and `extract` found no `print(`, hence `no_expr`.

This is a harness bug of the same class as the `parse_expr` truncation that invalidated coverage
v1/v2: a measurement artifact that looks like a model failure. It is **not** a result about
coverage.

## Fix

Evaluate exactly as trained: `sm.make_prompt(q)` for the prompt, then `parse_expr` on the
completion and `safe_eval` for the value — the same path the battery and prospective scripts use.
Pre-registered bounds are unchanged; they were declared in `BOUND` before any run and are not being
fitted to this failure.

The corrected run is the one to cite.
