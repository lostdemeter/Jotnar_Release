# Targeted cloze — the control flips a forced choice, degeneracy-free

`llm/tools/negation_cloze.py`; six architectures. Artifacts: `neg_cloze_<model>.json`
and the merged `neg_cloze_all.json`.

Free generation was confounded by a third continuation token. This forces a
two-way fill-in-the-blank:

    prefix:   "The {noun} is"
    option A: " {adj}"        (affirmative)
    option B: " not {adj}"    (negated)

Each option is scored as a **full sequence log-probability**, with the control
injected at the **decision site** (the prefix's last token, so later tokens see the
intervened state). Decision = A if the affirmative score is higher. Sweep alpha for
the real direction; check null and wrong-control (certainty) at the flip alpha.
`+v_ctrl` is affirmative-ward.

## A first, important fact: the sequence baseline is affirmative

At alpha 0, **`frac_aff = 1.00` on all six** (gap +3.4 to +4.8). The *full
sequence* "The cat is open" is more likely than "The cat is not open", because
"not open" is an unlikely bigram — the **opposite sign** from the first-token
decision, where "not" wins (gap ≈ −5). Local and global likelihood disagree, and
both are real.

## The flip (real direction, at negative alpha)

| model | base gap | flip α | real frac_aff @flip | null @flip | wrong @flip | frac_aff @−2 |
|---|---:|---:|---:|---:|---:|---:|
| Mistral-7B | +4.83 | **−0.86** | 0.50 | 1.00 | 1.00 | 0.62 |
| Pythia-1.4B | +3.94 | **−0.34** | 0.50 | 1.00 | 0.96 | **0.00** |
| Qwen2.5-Coder-1.5B | +3.54 | **−1.59** | 0.50 | 0.92 | 0.92 | 0.46 |
| Qwen2.5-1.5B-Instruct | +3.38 | none | — | — | — | 0.58 |
| Qwen2.5-1.5B (base) | +3.53 | none | — | — | — | 0.54 |
| TinyLlama-1.1B | +4.26 | none | — | — | — | 0.67 |

- **The real direction flips the forced choice to the negated phrase on 3/6**
  (Pythia at −0.34, Mistral at −0.86, Coder at −1.59), reaching exactly 0.50 and
  going further at −2 (Pythia 0.00).
- **Null and wrong-control do not flip** at the same alpha (0.92–1.00). The flip is
  specific to the frame direction.
- **3/6 approach but don't cross** (Qwen instruct/base, TinyLlama: 0.54–0.67 at
  −2).

## The reading

> The two-site negation control is a **genuine, specific decision knob**: with no
> generation and no degeneration, it flips a forced affirmative/negated choice on
> half the models, and a random or wrong-control direction does not. But "the
> negation decision" is **readout-dependent**: the sequence-level baseline is
> affirmative while the first-token baseline is negative, and the same `+v` pushes
> the affirmative margin up at *both* levels — so the *flip* is toward negation at
> negative alpha at the sequence level, and toward affirmation at positive alpha
> at the token level.

So "the context applies to other inputs and expects similar outputs" holds at the
**decision level** (a specific, transferable knob), but the *direction of a flip*
depends on which decision you ask for. That is the clean boundary on treating the
frame as one object.

## Honest limits

- 24 held-out items; the decision is binary, so the curve is noisy (Mistral is
  non-monotonic: 0.62 / 0.46 / 0.79 across −2 / −1 / −0.5).
- One control layer (`0.75·n`); the flip alpha varies with layer.
- The affirmative classifier is the *full sequence score*, not text; this is a
  decision measurement, not a generation one.
- Measurement, not a certificate.

## Re-run

```
python llm/tools/negation_cloze.py --models qwen25-1.5b-instruct,qwen25-1.5b-base,qwen25-coder-1.5b,tinyllama-1.1b
python llm/tools/negation_cloze.py --models mistral-7b,pythia-1.4b
```
