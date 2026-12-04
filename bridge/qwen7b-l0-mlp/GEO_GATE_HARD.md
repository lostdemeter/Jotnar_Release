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

## Diagnostics: capacity vs representation vs data

Four heads on the same hard suite (saved features, no Qwen re-run). Text
features are hashed word unigrams/bigrams + char 3-grams of the plan code
(256-d); this is a diagnostic baseline, not the deliverable.

| head | CV AUC | CV strict | CV rank | LOFO AUC | LOFO strict | LOFO rank |
|---|---:|---:|---:|---:|---:|---:|
| hidden-linear | 0.961 | 46/48 | 0.248 | 0.500 | 0/48 | 0.612 |
| hidden-mlp | 0.953 | 46/48 | 0.252 | 0.473 | 0/48 | 0.629 |
| text-linear | 0.853 | 48/48 | 0.233 | 0.566 | 29/48 | 0.375 |
| text-mlp | 0.556 | 32/48 | 0.325 | 0.518 | 0/48 | 0.633 |

- **Nonlinearity is not the limit.** The two-layer SILU head matches the linear
  head in-distribution and is still at chance out-of-family.
- **Text tokens transfer partially.** A linear head on hashed n-grams gets
  29/48 strict out-of-family (rank 0.375), versus 0/48 for the hidden state.
  Per family: count 8/8, group 8/8, mean 8/8, filter 5/8, upper 0/8, words 0/8.
- So the semantic contrast *is* partially learnable across families from the
  plan tokens, but the **last-token hidden state does not expose it in a
  transferable way**. The bottleneck is the representation/pooling, not probe
  capacity.

## Pooling does not fix transfer

Re-ran the 208 forwards and kept four pools: last token, mean/max over the last
160 tokens (the plan), and mean over the whole sequence. Each is PCA-64 and fed
to the same linear Jotnar head.

| features | CV AUC | CV strict | CV rank | LOFO AUC | LOFO strict | LOFO rank |
|---|---:|---:|---:|---:|---:|---:|
| last | 0.961 | 46/48 | 0.248 | 0.525 | 0/48 | 0.592 |
| tail_mean | 0.953 | 46/48 | 0.252 | 0.530 | 0/48 | 0.602 |
| tail_max | 0.959 | 46/48 | 0.250 | 0.500 | 0/48 | 0.617 |
| all_mean | 0.935 | 46/48 | 0.258 | 0.533 | 0/48 | 0.600 |
| last+tail_mean | 0.953 | 46/48 | 0.252 | 0.474 | 0/48 | 0.623 |
| tail_mean+tail_max | 0.959 | 46/48 | 0.250 | 0.550 | 0/48 | 0.596 |
| all four | 0.941 | 46/48 | 0.256 | 0.550 | 0/48 | 0.592 |

Pooling and concatenation do not recover out-of-family transfer. The
in-distribution signal is robust to pooling; the OOD failure is not a
last-token artifact. Together with the nonlinear-head result, this rules out
probe capacity and token-position choice as the cause.

The remaining contrast with the text baseline (29/48 OOD) says the transferable
signal is in **token identity**, not in the pooled hidden state as probed.

## Next

The pure hidden-state line now has a clear boundary:

- in-distribution: strong semantic selector (AUC 0.961, 46/48 strict);
- out-of-family: chance, regardless of pooling or nonlinearity;
- token n-grams: partial transfer (29/48), so the signal exists, but not in the
  probed hidden state.

Options from here:

- **Hybrid head** (hidden + token features): likely the best OOD numbers, but
  the token part is hand-crafted; call it a hybrid, not a pure model-level win.
- **More families**: test whether the representation learns invariant
  directions with more variety.
- **Wire the in-distribution gate into the loop** for known families and
  measure end-to-end success and sampling cost.
- Otherwise record the boundary and stop this line.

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
