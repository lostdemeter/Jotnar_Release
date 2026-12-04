# Geometric gate on a preflight-hard suite

Status: 2026-12-04. Experiment, not a certificate. All heads are Jotnar
listings trained by `jotnar-fit` (interpreter VJP + host Adam) on frozen
Qwen2-7B hidden states. No LoRA, no SFT, no PEFT, no steering, no templates.

## Why a harder suite

On the generated suite, `runs == task` and the agent's existing preflight
(AST parse + stdlib allowlist) matched success on 188/192 and 94/96 plans. A
gate that learned the preflight looked perfect, but it was not a semantic
model. See `GEO_GATE.md`.

This suite removes that shortcut:

- 6 families × 8 variants = 48 tasks.
- Each task has one correct program and 3–4 **runnable-but-wrong** siblings:
  wrong column, `sum` vs `mean`, `>=` vs `>`, count-1, wrong aggregation,
  wrong output filename, lowercase/title/reverse instead of uppercase, etc.
- Every candidate is verified in the sandbox: the reference runs and passes;
  every wrong candidate runs (so it passes preflight) and fails the checker.
- 208 candidates total, 48 correct.

Because all candidates pass the AST/stdlib preflight, `preflight` features are
constant. A head fed only those must be at chance.

## Heads

| head | input |
|---|---|
| `preflight` | parsed, ast_ok, stdlib_only, non-stdlib count, import count |
| `struct` | preflight + line count, control-flow count, writes, f-string, paren balance, lengths |
| `hidden` | PCA-64 of the last-token hidden state of `prompt + plan` |
| `both` | hidden + struct |

Same listing (`softmax(F @ W)`, MSE-to-onehot), `d=64`, `lr=0.05`, 200 steps.

Metrics are tie-robust: **strict top** = correct candidate is the unique argmax;
**mean rank** = normalized rank of the correct candidate (0 best, 1 worst; a
constant head sits at ~0.62 for this candidate count).

## Results

5-fold task CV (new instances, all families seen):

| head | AUC | strict top | mean rank |
|---|---:|---:|---:|
| preflight | 0.507 | 0/48 | 0.617 |
| struct | 0.521 | 0/48 | 0.621 |
| **hidden** | **0.961** | **46/48** | **0.248** |
| both | 0.961 | 46/48 | 0.248 |

Leave-one-family-out (train on 5 families, score the 6th):

| head | AUC | strict top | mean rank |
|---|---:|---:|---:|
| preflight | 0.500 | 0/48 | 0.617 |
| struct | 0.467 | 0/48 | 0.621 |
| hidden | 0.525 | 0/48 | 0.592 |
| both | 0.525 | 0/48 | 0.592 |

## Reading

1. **The hidden state carries semantic signal beyond the preflight.** On seen
   families it ranks the correct program above its runnable-but-wrong siblings
   in 46/48 tasks, AUC 0.961, while preflight-only is at 0.507. This is the
   first result in this line that is clearly not a static check.
2. **It still does not transfer to an unseen family.** AUC 0.525, 0/48 strict.
   The linear probe learns family-specific semantic directions.
3. `both` equals `hidden`; the structural block adds nothing once the hidden
   state is present.

So: a genuine model-level, geometric semantic selector **within** seen
families; open question **across** families.

## Caveats

- Wrong candidates are controlled mutations of the reference, not Qwen's own
  errors. They are runnable and semantically wrong, but their distribution is
  synthetic.
- Hidden states are computed on a canonical plan JSON, not the exact whitespace
  the model samples.
- Linear probe, 208 samples, 48 tasks; the OOD estimate is noisy.
- "Strict top" counts a task only when the correct candidate is the unique
  maximum; ties are not credited.

## Next

- A **text n-gram baseline** would say whether the semantic contrast is
  learnable across families from the plan tokens at all. If it generalizes and
  the hidden head does not, the bottleneck is the representation/probe; if it
  also fails, the contrast is family-specific.
- A **nonlinear hidden head** (`MATMUL → SILU → MATMUL`) is the natural next
  Jotnar listing and tests whether a linear probe is the limit.
- More families would test the same question with less variance.

## Reproduce

```sh
python3 bridge/qwen7b-l0-mlp/freeform_hard.py --verify
export TMPDIR=/tmp/opencode/tmp
python3 bridge/qwen7b-l0-mlp/geo_gate_hard.py
```

## Does not prove

- That the gate can catch Qwen's own semantic errors; the wrong set is
  synthetic.
- Transfer to unseen families; LOFO is at chance.
- Any end-to-end agent improvement; this is offline candidate selection.
