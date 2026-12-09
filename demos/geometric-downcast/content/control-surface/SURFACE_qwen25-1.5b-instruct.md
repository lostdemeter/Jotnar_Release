# Control surface — Qwen/Qwen2.5-1.5B-Instruct

layer 17; **acceptance-lane**, not exact.

| axis | effect (own) | diagonal-dominant | top leak (coupling) |
|---|---:|---:|---|
| negation | +102.8 | yes | sentiment +0.95 |
| certainty | +138.4 | yes | sentiment +0.18 |
| tense | +99.2 | yes | negation +0.22 |
| number | +8.9 | yes | negation -2.47 |
| sentiment | +102.1 | yes | negation +0.46 |
| formality | +26.3 | yes | sentiment +0.68 |

## Discovered politeness realizations (OOF pass rate)

| design | pass |
|---|---:|
| modal | 1.0 |
| please_listen | 1.0 |

## Notes
- `effect` = per-unit (x1e3) effect of the axis direction on its own decision.
- `leak` = effect on another decision relative to its own; large = coupled.
- Coupled axes must be re-gated when composed. Acceptance-lane.