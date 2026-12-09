# Control surface — Qwen/Qwen2.5-1.5B-Instruct

layer 17; **acceptance-lane**, not exact. compose at α=0.5.

| axis | effect (own) | diag-dominant | top leak | linear-until α | crossover α |
|---|---:|---:|---|---:|---:|
| negation | +102.8 | yes | sentiment +0.95 | 1.0 | 0.95 |
| certainty | +138.4 | yes | sentiment +0.18 | 0.5 | 1.40 |
| tense | +99.2 | yes | negation +0.22 | 0.5 | 0.01 |
| number | +8.9 | yes | negation -2.47 | 4.0 | none |
| sentiment | +102.1 | yes | negation +0.46 | 0.5 | none |
| formality | +26.3 | yes | sentiment +0.68 | 0.5 | 0.08 |

## Composition verdicts (α = 0.5)

| pair | verdict | interaction (per side) | leak (per side) |
|---|---|---|---|
| negation+sentiment | sub-additive | 0.62 / 0.64 | +0.16 / +0.82 |
| negation+tense | entangled | 0.99 / 1.10 | +0.45 / +0.07 |
| certainty+tense | sub-additive | 0.61 / 1.02 | +0.10 / +0.04 |
| sentiment+formality | mixed | 1.10 / 0.95 | +0.20 / -0.03 |

## Generation steering (α = smallest calibrated)

| frame | verdict | preferred estimator | sep (best) | design | content-last | content-mean | null |
|---|---|---|---|---:|---:|---:|---:|---:|
| sentiment | both | content_last | +1.23 | +0.33 | +1.23 | +0.10 | +0.10 |
| formality | design_control | design | +2.80 | +2.80 | +1.12 | -0.50 | -0.68 |
| negation | none | content_last | +0.56 | +0.31 | +0.56 | -0.28 | +0.44 |
| certainty | content_control (weak) | design | -0.20 | -0.20 | +0.19 | +0.21 | +0.01 |

## Discovered best site (realization × layer)

| axis | realization | layer | sep | α |
|---|---|---:|---:|---:|
| formality | design_register | 17 | +2.62 | 0.5 |

## Controller runs (navigate)

| axis | goal | verdict | chosen (realization @ layer/pos/α) | goal_move | null_move |
|---|---|---|---|---:|---:|
| formality | casual | accepted | design_register @ L17/last/α0.5 | +1.33 | -0.33 |
| formality | casual + sentiment:negative w1.0 | one_sided | design_register @ L17/last/α0.5 | +1.67 | -0.67 |
| formality | formal | no_headroom | design_register @ L17/last/α0.5 | -0.33 | +0.33 |
| formality | formal | accepted | design_register @ L17/last/α0.5 | +3.00 | +0.67 |
| formality | formal + sentiment:positive w1.0 | refused | design_register @ L17/last/α0.5 | +2.67 | +2.00 |

## Discovered politeness realizations (OOF pass rate)

| design | pass |
|---|---:|
| modal | 1.0 |
| please_listen | 1.0 |

## Notes
- `effect` = per-unit (x1e3) effect of the axis direction on its own decision.
- `leak` = effect on another decision relative to its own; large = coupled.
- `linear-until`/`crossover`: α ceiling before saturation / where the decision flips.
- `composition`: additive only if interaction≈1 and leak small on every side;
  **re-gate every composition at its target α** — never sum individual effects.
- `generation`: separation = marker(+v) − marker(−v) on free generation; the
  preferred estimator is the strongest of design / content-last at the smallest α.
  `(weak)` = best separation < 0.5: passes the null but the effect is small — inspect samples.
- `discovery`: best gated (realization × layer) from a site sweep.
- `navigation`: recorded controller runs (goal, verdict, chosen move).
- Acceptance-lane.