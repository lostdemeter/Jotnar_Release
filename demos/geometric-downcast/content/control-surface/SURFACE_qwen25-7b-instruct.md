# Control surface — Qwen/Qwen2.5-7B-Instruct

layer 17; **acceptance-lane**, not exact.

| axis | effect (own) | diagonal-dominant | top leak (coupling) |
|---|---:|---:|---|
| negation | +71.8 | yes | sentiment +0.61 |
| certainty | +56.7 | yes | sentiment +0.31 |
| tense | +5.3 | yes | negation +6.47 |
| number | +7.2 | yes | negation -2.06 |
| sentiment | +65.9 | yes | negation +0.54 |
| formality | +20.4 | yes | negation -0.21 |

## Discovered politeness realizations (OOF pass rate)

| design | pass |
|---|---:|
| modal | 1.0 |
| please_listen | 1.0 |

## Notes
- `effect` = per-unit (x1e3) effect of the axis direction on its own decision.
- `leak` = effect on another decision relative to its own; large = coupled.
- Coupled axes must be re-gated when composed. Acceptance-lane.