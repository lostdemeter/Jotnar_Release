# Control surface — mistralai/Mistral-7B-Instruct-v0.2

layer 19; **acceptance-lane**, not exact.

| axis | effect (own) | diagonal-dominant | top leak (coupling) |
|---|---:|---:|---|
| negation | +419.0 | yes | sentiment +0.49 |
| certainty | +482.8 | yes | negation +0.17 |
| tense | +517.2 | yes | negation +0.24 |
| number | +112.5 | yes | negation -0.46 |
| sentiment | +520.9 | yes | negation +0.74 |
| formality | +161.8 | yes | tense +0.74 |

## Discovered politeness realizations (OOF pass rate)

| design | pass |
|---|---:|
| modal | 1.0 |
| please_listen | 1.0 |

## Notes
- `effect` = per-unit (x1e3) effect of the axis direction on its own decision.
- `leak` = effect on another decision relative to its own; large = coupled.
- Coupled axes must be re-gated when composed. Acceptance-lane.