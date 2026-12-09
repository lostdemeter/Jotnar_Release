# Composition gate — controls do NOT add at usable strength

`llm/tools/frame_compose_gate.py`; Qwen2.5-1.5B/7B, Mistral-7B-v0.2. Artifacts:
`compose_<model>.json`, `compose_all.json`.

For a pair (f,g), on each decision measure the shift from `d_f` alone (**solo**), `d_g`
alone (**cross** = leak), and `d_f + d_g` together (**comp**). Linear prediction
`comp ≈ solo + cross`; **interaction = comp / (solo + cross)** (1 = additive, <1 =
saturates); **leak = cross / solo** (coupling). Tested at α=0.5 (calibrated linear-ish)
and α=1.0.

## Strong-axis pairs (α = 0.5)

| pair | direction | interaction | leak |
|---|---|---:|---:|
| negation + sentiment | negation-side | 0.62–0.91 | — |
| negation + sentiment | sentiment-side | 0.64–1.15 | **0.43–0.82** |
| negation + tense | negation-side | 0.85–1.00 | 0.32–0.45 |
| certainty + tense | certainty-side | 0.61–0.93 | −0.05–0.10 |
| sentiment + formality | sentiment-side | 1.10–1.25 | −0.51–0.20 |

(`tense`, `formality` as *decisions* are weak → their interaction/leak are noise.)

## At α = 1.0 it gets worse

- **negation + sentiment** saturates hardest: Qwen-1.5B sentiment-side **interaction 0.20**,
  leak 0.74 — composing negation + sentiment at α=1 largely *cancels* the sentiment effect
  through saturation.
- `certainty+tense` stays ~0.9–1.0 (the most additive pair), leak small.

## The reading

> **Controls do not add at usable strength.** Even low-leak pairs are sub-additive
> (interaction 0.6–0.9) because summing two directions pushes past the linear regime and
> saturates. The **negation ↔ sentiment** pair is genuinely entangled: they leak into each
> other (0.4–0.8) and saturate hardest. So a control surface has **coupled, saturating
> knobs**: you must **re-gate every composition at its target α**, and never infer the
> composed effect from the individual effects.

This is the empirical form of the program's rule: *a composition of certified parts is not
certified.* The one relatively safe pair is `certainty+tense` (low leak, ~additive), at low α.

## Honest limits

- α=0.5/1.0; at α→0 it is additive by linearity (trivial test), so the finding is about
  *usable* strength.
- Weak-axis pairs (tense/formality as decisions) are noise — excluded from conclusions.
- One layer, logit-margin readout, acceptance-lane; "cancel" is saturation, not erasure.

## Re-run

```
python llm/tools/frame_compose_gate.py --models qwen25-1.5b-instruct,qwen25-7b-instruct,mistral-7b-v02
```
