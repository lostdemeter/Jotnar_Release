# Atlas matrix — mostly diagonal, with named entanglements and fragile frames

`llm/tools/negation_certify_atlas.py`; six architectures. Artifacts:
`neg_atlas_<model>.json` and the merged `neg_atlas_all.json`.

Extends the 3×3 syntactic matrix (6bf) to the whole atlas. For every frame a
**direction** is the last-token mean difference of its pairs; for every frame with a
usable common prefix a **decision** is `(common prefix, first-diverging token)`, margin
`logit(pos) − logit(neg)`. `M[f][g]` = effect of direction *f* on decision *g*,
held-out. Frames: negation, certainty, tense, number (grammar); sentiment,
formality, politeness (style). Politeness diverges at token 0 → **direction row only**.

## Reference matrix (Qwen-Instruct, ×1e3; rows = direction, cols = decision)

| dir | negation | certainty | tense | number | sentiment | formality |
|---|---:|---:|---:|---:|---:|---:|
| negation | **+104.1** | +11.9 | −7.7 | +0.3 | +96.3 | −0.8 |
| certainty | +1.4 | **+136.1** | −9.5 | +2.9 | +25.8 | +3.7 |
| tense | +20.8 | −6.6 | **+99.7** | −2.0 | +16.1 | −3.7 |
| number | −23.0 | +28.4 | −20.6 | **+9.4** | +15.4 | −5.8 |
| sentiment | +48.1 | −43.6 | +33.1 | +1.6 | **+100.7** | +4.8 |
| formality | −4.6 | +6.6 | +15.5 | +1.6 | +17.8 | **+28.4** |
| politeness | −1.0 | +1.2 | +17.2 | +2.9 | +27.5 | +6.2 |

## Cross-model summary

| model | diagonal-dominant | fails | off-diag max |
|---|---|:--:|---:|
| Mistral-7B | 6/6 | — | 0.79 |
| Pythia-1.4B | 6/6 | — | 0.74 |
| Qwen-base | 6/6 | — | 0.99 |
| Qwen-Instruct | 6/6 | — | 0.96 |
| Qwen-Coder | 5/6 | **formality** | **1.23** |
| TinyLlama | 5/6 | **formality** | **1.48** |

## Findings

- **Mostly diagonal-dominant**: on 4/6 models every decision's top mover is its own
  frame's direction; on Coder and TinyLlama **formality fails** (certainty/tense move
  it more than formality does).
- **A named shared axis: negation ↔ sentiment.** On Qwen-Instruct/base the negation
  direction moves the sentiment decision **0.96–0.99** of the way the sentiment
  direction does; the reverse is ~0.5. On Mistral it flips (sentiment→negation 0.79,
  negation→sentiment 0.38). A real positivity/affirmation overlap, asymmetric.
- **Entangled models**: Coder off-diagonal **1.23**, TinyLlama **1.48** (other
  directions move a decision *more* than its own). Cleanest: Mistral 0.79, Pythia 0.74.
- **Fragile frames**: `number` and `formality` have weak diagonals (small effects) and
  are the ones that fail — they are not reliably separable.

## The reading

> The atlas is **mostly a separable functional structure** — a diagonal-dominant
> directions × decisions matrix — but not cleanly: `formality` fails on two models,
> Coder/TinyLlama are heavily entangled (off-diagonal > 1), and `negation ↔ sentiment`
> share a strong, asymmetric positivity axis. The frame structure is **partly real,
> partly overlapping** — which is the honest state of the atlas, not a tidy diagonal.

This is a *weaker* claim than the negation-only certificate (6bf, 6/6): the structure
generalises to the strong frames (negation, certainty, tense, sentiment) on all six,
but not to the weak register frames, and the cross-talk is substantial.

## Honest limits

- Decisions use the first-diverging token; for whole-sentence style pairs this is the
  register word, but it is one token, not the full register.
- `number`'s decision is the noun form at position 1 (singular/plural) — early and
  weak; `formality`'s is the register word after "Please".
- Column-normalised (÷ diagonal); raw magnitudes across decisions are not comparable.
- One layer (`0.6·n`), ≤8 held-out prompts per decision. Measurement/acceptance.

## Re-run

```
python llm/tools/negation_certify_atlas.py --models qwen25-1.5b-instruct,qwen25-1.5b-base,qwen25-coder-1.5b,tinyllama-1.1b
python llm/tools/negation_certify_atlas.py --models mistral-7b,pythia-1.4b
```
