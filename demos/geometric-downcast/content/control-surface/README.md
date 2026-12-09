# Control surface — populated (Qwen2.5-1.5B/7B, Mistral-7B-v0.2)

`llm/mcp/frame_core.surface()` / `run_surface.py` / MCP `frame_surface`; the atlas layer
(0.6n). Artifacts: `surface_<model>.json`, `SURFACE_<model>.md`.

A **control surface** per model: for each axis, its **effect on its own decision**
(authority, per-unit ×1e3) and its **leak** into other decisions (coupling, relative to
its own effect), its **alpha calibration** (linear ceiling, crossover, saturation), and
**pair composition verdicts** (additive / sub-additive / entangled at α=0.5). Certified
realizations (discovered politeness designs) are attached.

## Axes (authority | strongest coupling)

| axis | Qwen-1.5B | Qwen-7B | Mistral-7B |
|---|---|---|---|
| negation | 102.8 (→ sentiment 0.95) | 71.8 (→ sentiment 0.61) | 419 (→ sentiment 0.49) |
| certainty | 138.4 (→ sentiment 0.18) | 56.7 (→ sentiment 0.31) | 483 (→ negation 0.17) |
| tense | 99.2 (→ negation 0.22) | 5.3 (→ negation 6.47)* | 517 (→ negation 0.24) |
| number | 8.9 (weak) | 7.2 (weak) | 112.5 (weak) |
| sentiment | 102.1 (→ negation 0.46) | 65.9 (→ negation 0.54) | 521 (→ negation 0.74) |
| formality | 26.3 (→ sentiment 0.68) | 20.4 | 161.8 (→ tense 0.74) |
| politeness | modal 1.00 / please_listen 1.00 | same | same |

\* A **weak** axis has a small `effect_own`, so its `leak` ratio is noise-dominated — do
not trust it. Strong axes: negation, certainty, tense, sentiment. Weak: number,
formality, and tense on Qwen-7B.

## What the surface says

- **Four strong, usable knobs** — negation, certainty, tense (except Qwen-7B), sentiment
  — with large effects (50–520) on their own decisions and clear diagonal dominance.
- **One dominant coupling: negation ↔ sentiment** (0.46–0.95). These two share the
  positivity/affirmation axis and must not be dialed independently without re-gating.
- **Weak/noisy knobs**: number, formality — small effects, unreliable leak.
- **Politeness has certified realizations** (`modal`, `please_listen`) at 1.00 OOF on all
  three models — the realization is the knob, and it works even on Mistral.
- **Mistral's effects are ~4–5× larger** per unit — a different scale, same coupling
  *structure* (negation↔sentiment, formality↔tense).

## Calibration (α)

Per-axis dose-response is attached from `calibrate-alpha`: **linear-until α ≲ 0.5–1.0**,
**crossover α ≈ 1.0–1.5** for negation/certainty (the decision flips near saturation).
The surface's per-unit effects (measured at α=0.2) are valid linear gains.

## Composition verdicts (integrated, at α = 0.5)

| pair | Qwen-1.5B | Qwen-7B | Mistral-7B |
|---|---|---|---|
| negation + sentiment | sub-additive | entangled | entangled |
| negation + tense | entangled | sub-additive | entangled |
| certainty + tense | sub-additive | entangled | **additive** |
| sentiment + formality | mixed | entangled | **additive** |

- **No pair is additive on Qwen** — even low-leak pairs are sub-additive (interaction
  0.6–0.9) because summing two directions saturates.
- **negation + sentiment is the worst** on all three (sub-additive/entangled; leaks up to
  0.82), consistent with their shared positivity axis.
- **Mistral admits `certainty+tense` and `sentiment+formality` as additive** at α=0.5
  (interaction ≈1, low leak) — its strong formality makes that pair real.
- **Rule**: only the pairs marked *additive* may be composed by summation; everything else
  is **re-gated at its target α**. This is the empirical form of "a composition of
  certified parts is not certified."

## Generation steering (text) — measured, not just decision margins

From `steer-gate/` (`frame_steer_gate.py`): inject at 0.6n every decoding step, generate
from neutral prompts, score a marker; separation = marker(+v) − marker(−v); a candidate
must beat 2× the random null. **The estimator that wins is per model.**

| frame | Qwen-1.5B | Qwen-7B | Mistral-7B |
|---|---|---|---|
| sentiment | content-last **+1.23** (design +0.33) | content-last **+1.73** (design +1.00) | design **+0.77** (content-last +0.47) |
| formality | design **+2.80** (content-last +1.12) | design **+2.20** (content-last +1.35) | design **+1.50** (content-last +1.00) |

- **Estimate at the decoding site**: mean-pooled content is the weakest estimator
  everywhere (the old "content can't steer generation" negative was a pooling artifact).
- **Register/formality → design direction wins on all three** (cross-model).
- **Sentiment is model-dependent** (content on Qwen, design on Mistral) — a per-model index.
- α=0.5 gives fluent text; α≈1.0 buys little and degrades. See `steer-gate/README.md`.

## Honest limits

- Acceptance-lane; per-unit effects are linearized, one layer (0.6n), one decision per axis.
- Coupling is measured as `M[f][g]/M[f][f]`; for weak axes it is noise — flagged.
- Composition verdicts are at α=0.5 (and α=1.0 in `compose-gate/`); a pair's label can move
  with α, so re-gate at the α you intend to use.
- A "surface" is not a guarantee: composition of coupled knobs is re-gated, never
  inherited (6bf/6bj discipline).
- Generation-level steering is now **measured** (`steer-gate/`) for sentiment and
  formality: it closes the "decision margin ≠ text" gap for those frames (last-token /
  design direction, null-gated), but the winning estimator is per model. Other axes
  (negation, tense) are still decision-level only.

## Re-run

```
~/jotnar-venv/bin/python llm/mcp/run_surface.py --model qwen25-1.5b-instruct
~/jotnar-venv/bin/python llm/mcp/run_surface.py --model qwen25-7b-instruct
~/jotnar-venv/bin/python llm/mcp/run_surface.py --model mistral-7b-v02
```
