# Decoding-time composition — selection finds both where activation couldn't

`llm/tools/frame_decode_compose.py`; Mistral-7B-v0.2. Artifact:
`decode_mistral-7b-v02_formal_positive.json`.

Activation composition failed by **output-level competition** (one-sided). This acts at
decoding time instead, two ways:

- **bias** — per-step logit guidance: maintain the prefix's markers; when a marker is below
  target, bias single-token formal/casual and positive/negative words toward the goal. A
  feedback controller on the markers.
- **select** — best-of-N: sample N continuations, score each by the **weaker** of the two goal
  margins, keep the best.

Gate: on a neutral probe set, the guided output must move **both** markers toward their goals
vs the unguided baseline (margin > 0.5), non-degenerate. Goals: formal + positive.

## Results (neutral probes, Mistral)

| method | formality | sentiment | margin F | margin S | verdict |
|---|---:|---:|---:|---:|---|
| baseline | −1.56 | +0.38 | — | — | — |
| bias | −1.75 | +0.12 | −0.19 | −0.25 | **none** |
| select (best-of-24) | −0.75 | +1.00 | **+0.81** | **+0.62** | **composed** |

## The reading

- **A two-attribute output exists in the distribution.** Best-of-N finds a text that is both
  formal (margin +0.81) and positive (margin +0.62) relative to baseline, with no repetition.
  So the activation-composition failure was a **mechanism** limit, not a model-capability
  limit.
- **Crude per-step lexicon bias does not work.** Boosting marker words at each token pushed
  the text around but didn't compose (both margins negative); token-level signals are too
  local to coordinate two document-level attributes.
- **Selection is rejection sampling with a scorer**, not a change to the model. It costs N×
  compute and needs a marker scorer, but it reliably yields the joint attribute when one
  exists.

Selected probe text (baseline: *"Hey [Friend], Just wanted to touch base about the budget…"*):
> *"Hi [Name], I hope this message finds you well. I wanted…"*

## Implications

- For **single-attribute** control, activation steering is cheap and works (the surface).
- For **two-attribute** control, activation composition is one-sided; **decoding-time
  selection** works where it can't. The boundary is in the steering mechanism.
- The next refinement is **guided search**, not uniform best-of-N: a scorer-driven beam /
  rejection sampler that targets the joint margin directly — cheaper than N× and less crude
  than per-token bias.

## Honest limits

- Selection needs a scorer (our markers) and can exploit the lexicon; texts look coherent and
  non-degenerate but this is not a fluency certificate.
- One model, one pair (formal + positive); N=24.
- Best-of-N does not guarantee the attribute on the *specific* target prompt — it selects
  from that prompt's distribution.

## Re-run

```
python llm/tools/frame_decode_compose.py --model mistral-7b-v02 --goal1 formal --goal2 positive \
    --probes 4 --samples 8 --best-of 24
```
