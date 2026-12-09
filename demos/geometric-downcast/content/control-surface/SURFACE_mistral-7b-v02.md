# Control surface — mistralai/Mistral-7B-Instruct-v0.2

layer 19; **acceptance-lane**, not exact. compose at α=0.5.

| axis | effect (own) | diag-dominant | top leak | linear-until α | crossover α |
|---|---:|---:|---|---:|---:|
| negation | +419.0 | yes | sentiment +0.49 | 1.0 | 1.00 |
| certainty | +482.8 | yes | negation +0.17 | 1.0 | 1.26 |
| tense | +517.2 | yes | negation +0.24 | 0.5 | none |
| number | +112.5 | yes | negation -0.46 | 2.0 | none |
| sentiment | +520.9 | yes | negation +0.74 | 0.5 | none |
| formality | +161.8 | yes | tense +0.74 | 1.0 | none |

## Composition verdicts (α = 0.5)

| pair | verdict | interaction (per side) | leak (per side) |
|---|---|---|---|
| negation+sentiment | entangled | 0.91 / 0.78 | +0.59 / +0.44 |
| negation+tense | entangled | 1.00 / 0.81 | +0.37 / +0.13 |
| certainty+tense | additive | 0.88 / 0.99 | -0.05 / +0.16 |
| sentiment+formality | additive | 1.10 / 0.85 | -0.13 / +0.01 |

## Generation steering (α = smallest calibrated)

| frame | verdict | preferred estimator | sep (best) | design | content-last | content-mean | null |
|---|---|---|---|---:|---:|---:|---:|---:|
| sentiment | both | design | +0.77 | +0.77 | +0.47 | +0.23 | +0.00 |
| formality | both | design | +1.50 | +1.50 | +1.00 | +0.43 | +0.05 |

## Discovered best site (realization × layer)

| axis | realization | layer | sep | α |
|---|---|---:|---:|---:|
| formality | design_register | 16 | +1.22 | 0.5 |

## Controller runs (navigate)

| axis | goal | verdict | chosen (realization @ layer/pos/α) | goal_move | null_move |
|---|---|---|---|---:|---:|
| formality | casual | probe_only | design_register @ L16/last/α0.5 | +0.33 | +0.33 |
| formality | casual + sentiment:negative w1.0 | refused | design_register @ L16/last/α0.5 | +0.33 | -0.08 |
| formality | casual + sentiment:negative w1.0 msL22 | refused | design_register @ L16/last/α0.5 | +0.17 | +0.17 |
| formality | casual + sentiment:negative [select] | one_sided | design_register @ L19/last/α0.5 | +0.12 | +0.00 |
| formality | formal + sentiment:positive w3.0 | composed | design_register @ L16/last/α0.5 | +1.58 | +0.75 |
| formality | formal + sentiment:positive w1.0 msL22 | one_sided | design_register @ L16/last/α0.5 | +1.00 | +0.17 |
| formality | formal + sentiment:positive [select] | one_sided | design_register @ L19/last/α0.5 | +1.42 | +0.00 |
| formality | formal + sentiment:positive w1.0 | one_sided | design_register @ L16/last/α0.5 | +1.25 | +0.42 |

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