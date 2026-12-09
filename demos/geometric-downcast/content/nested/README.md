# Nested ideals and navigation

`llm/tools/nested_navigation.py`, Qwen2.5-1.5B-Instruct layer 14.

Hypothesis: every within-topic ideal is contained in a larger ideal, and the
space is navigable by composing axes.

## A. Nesting — shallow

Within-topic sentiment directions v_t vs the global v_global (24 topics):

| metric | value |
|---|---:|
| mean cos(v_t, v_global) | **0.957** (min 0.928) |
| residual vs topic axis | 0.014 |
| residual as a sentiment direction (transfer) | **0.348** (min 0.174) |

The within-topic ideal is essentially the **global** sentiment ideal. The residual
is orthogonal to the topic axis and does **not** transfer as sentiment — so it is
not a second-level ideal. The hierarchy is **one level deep**: within-topic
⊂ global, with small unstructured per-topic deviations. "Every within-topic ideal
is within some other ideal" holds in the weak containment sense, but there is no
recursive nesting in the residual here.

## B. Navigation — additive (centered parallelogram)

For topics A, B:

```
(A,pos) − (A,neg) + (B,neg)  ≈  (B,pos)      (after removing the global mean)
```

| metric | value |
|---|---:|
| centered parallelogram cosine | **0.930** (min 0.860) |
| style-difference cosine (A vs B) | 0.913 |
| random control | **0.166** |

The law holds strongly and the control drops, so navigation along the style axis
is **additive/commutative across topics**: move sentiment then topic, or topic
then sentiment, and you land in the same cell.

## C. Modality — a modest EN ↔ code translation direction

16 paired descriptions / Python statements; `code_dir = mean(code) − mean(NL)`.

| direction | NL→code | code→NL |
|---|---:|---:|
| none (baseline) | 0.625 | ~0.5 |
| **+ code_dir** | **0.8125** (α=0.25–0.5) | **0.75** (α=0.5) |
| random direction | 0.56–0.69 | — |

The code direction moves a description representation to the matching code (and
back) better than a random direction. This is a small, real cross-modality
navigation effect — consistent with the prior "style translates EN ↔ code"
observation, though the effect is modest and the control is close at some α.

## What this says

- **Nesting**: one level (within-topic ⊂ global style); the residual is not a
  deeper ideal in this data.
- **Navigation**: additive along style across topics (parallelogram 0.93 vs
  random 0.17) — a genuine traversal law.
- **Modality**: a code direction gives a modest EN↔code translation, so
  navigation can cross a modality boundary, not just a topic boundary.

Together: the space is navigable by **composing shared style axes**, and style is
a shared (nested) ideal; but the "every ideal inside another ideal" picture is
shallow here — there is no evidence of a deep recursive ideal tree in the
within-topic residuals.

## Honest limits

- 24 template topics; 16 hand-written EN/code pairs; one model/layer.
- The modality effect is small and the random control is not always far.
- The residual could be a deeper ideal of a factor we did not test (intensity,
  certainty); we only ruled out topic and sentiment.
- Measurement, not a certificate.

## Re-run

```
python llm/tools/nested_navigation.py --layer 14 --out target/nested
```
