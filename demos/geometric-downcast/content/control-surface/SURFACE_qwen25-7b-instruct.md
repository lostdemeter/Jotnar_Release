# Control surface — Qwen/Qwen2.5-7B-Instruct

layer 17; **acceptance-lane**, not exact. compose at α=0.5.

| axis | effect (own) | diag-dominant | top leak | linear-until α | crossover α |
|---|---:|---:|---|---:|---:|
| negation | +71.8 | yes | sentiment +0.61 | 1.0 | 1.29 |
| certainty | +56.7 | yes | sentiment +0.31 | 2.0 | 1.45 |
| tense | +5.3 | yes | negation +6.47 | 2.0 | 0.46 |
| number | +7.2 | yes | negation -2.06 | 4.0 | none |
| sentiment | +65.9 | yes | negation +0.54 | 1.0 | none |
| formality | +20.4 | yes | negation -0.21 | 1.0 | 0.13 |

## Composition verdicts (α = 0.5)

| pair | verdict | interaction (per side) | leak (per side) |
|---|---|---|---|
| negation+sentiment | entangled | 0.91 / 1.15 | +0.17 / +0.43 |
| negation+tense | sub-additive | 0.85 / 1.28 | +0.32 / -0.01 |
| certainty+tense | entangled | 0.93 / 1.06 | +0.02 / +0.95 |
| sentiment+formality | entangled | 1.25 / 1.52 | -0.51 / -0.58 |

## Generation steering (α = smallest calibrated)

| frame | verdict | preferred estimator | sep (best) | design | content-last | content-mean | null |
|---|---|---|---|---:|---:|---:|---:|---:|
| sentiment | both | content_last | +1.73 | +1.00 | +1.73 | +0.40 | -0.13 |
| formality | both | design | +2.20 | +2.20 | +1.35 | +0.20 | -0.52 |

## Discovered best site (realization × layer)

| axis | realization | layer | sep | α |
|---|---|---:|---:|---:|
| formality | design_register | 14 | +2.22 | 0.5 |

## Controller runs (navigate)

| axis | goal | verdict | chosen (realization @ layer/pos/α) | goal_move | null_move |
|---|---|---|---|---:|---:|
| formality | casual | accepted | design_register @ L20/all/α0.5 | +1.00 | -0.00 |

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