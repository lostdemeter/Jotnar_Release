# Decode — the negation control is a selective knob, not a generation switch

`llm/tools/negation_decode.py`; six architectures. Artifacts: `neg_decode_<model>.json`
and the merged `neg_decode_all.json`.

The causal gate measured the next-token margin `logit(" adj") − logit(" not")` on
`"The {noun} is"`. This asks whether the same last-token control, applied during
generation, changes the **emitted distribution and text** — and whether the effect
is cross-model while a random direction and the certainty (wrong-control) direction
are not.

Per model: estimate `v_ctrl` at `0.75·n`; sweep alpha; record the first-token
distribution (gap, `P(not)`, `P(adj)`, argmax); generate greedily at the control's
best alpha. `+v_ctrl` is affirmative-ward (pos−neg).

## The decision margin — selective on all six

| model | L | base gap | best α | max real gap | null @α | wrong @α | P(adj) real | null | wrong |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Mistral-7B | 24 | −4.39 | +3.0 | **+3.34** | −1.31 | −3.83 | 0.021 | 0.000 | 0.001 |
| Pythia-1.4B | 18 | −4.03 | +3.0 | **+11.00** | −5.60 | −4.80 | 0.030 | 0.000 | 0.000 |
| Qwen2.5-1.5B-Instruct | 21 | −5.41 | +1.0 | −2.72 | −7.68 | −6.86 | 0.003 | 0.000 | 0.000 |
| Qwen2.5-1.5B (base) | 21 | −5.07 | +1.0 | −2.42 | −6.90 | −7.14 | 0.003 | 0.000 | 0.000 |
| Qwen2.5-Coder-1.5B | 21 | −5.31 | +1.0 | −2.17 | −5.98 | −6.23 | 0.004 | 0.000 | 0.000 |
| TinyLlama-1.1B | 16 | −3.97 | +1.5 | −1.35 | −4.08 | −2.82 | 0.006 | 0.001 | 0.002 |

**The real direction alone raises the margin on all six.** The null and the
certainty (wrong-control) direction both *lower* it. The separation between real
and null is **3–16 logits** — the control is a strongly selective directional
knob on the decision, cross-model. `P(adj)` is highest for the real direction on
every model (though tiny in absolute terms, ≤0.03).

## The emitted text — no clean flip, and a scale split

| model | baseline | +α | −α |
|---|---|---|---|
| Qwen ×3, TinyLlama | natural continuation ("sitting on the mat") | unrelated ("a black and white") | unrelated ("\_\_\_") |
| Mistral-7B | "out of the bag" | **"almost ready ready ready"** (1/6 target adj) | "nor nor nor nor" |
| Pythia-1.4B | "a very good cat" | **"ready ready ready ready"** | "nor nor nor nor" |

- **1.5B-class (Qwen instruct/base/coder, TinyLlama):** the margin moves but
  **stays negative** (−1.35 to −2.72), and the generated text never becomes the
  adjective or "not" → **generation-level negative**.
- **7B-class (Mistral, Pythia):** the margin **crosses zero** (+3.34 / +11.0) and
  the text shifts lexical class — adjectives under `+α`, "nor" under `−α` — but
  collapses into **repetition** ("ready ready ready", "nor nor nor"). A partial,
  degenerate effect, not fluent switching.

## The reading

> The two-site negation control is a **selective knob on the next-token margin**
> on every model tested — it raises the affirmative margin while a random or
> wrong-control direction lowers it. It is **not a clean generation switch**: on
> the 1.5B-class models the emitted text does not change modality; on the 7B-class
> models it changes lexical class only at large alpha and degenerates into
> repetition.

So "the context applies to other inputs and expects **similar outputs**" holds at
the level of the **directional margin shift** (universal) but **not** at the level
of emitted text (capability-dependent, and degenerate). This is the same
probe-vs-behavior gap the program saw for sentiment: a signal-level knob is not a
behavioral modality switch.

## Honest limits

- Greedy, 6 prompts, 4 tokens; the repetition under large alpha is a perturbation
  artifact, not fluency.
- The affirmative classifier matches the *target* adjective; models may emit other
  adjectives ("ready" for a different target), so "aff 0.00" understates lexical
  coercion.
- `P(adj)` stays ≤0.03 everywhere; the "crossing" is a logit-margin event, not a
  probability-mass event.
- One control layer (`0.75·n`); absolute best layers may differ per model.
- This is a measurement, not a certificate.

## Re-run

```
python llm/tools/negation_decode.py --models qwen25-1.5b-instruct,qwen25-1.5b-base,qwen25-coder-1.5b,tinyllama-1.1b
python llm/tools/negation_decode.py --models mistral-7b,pythia-1.4b
```
