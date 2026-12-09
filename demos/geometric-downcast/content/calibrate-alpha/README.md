# Alpha calibration — the linear regime is narrow, the response saturates

`llm/tools/frame_calibrate_alpha.py`; Qwen2.5-1.5B/7B, Mistral-7B-v0.2. Artifacts:
`calib_<model>.json`, `calib_all.json`.

For each axis and model, sweep the injection strength α on the axis's own decision.
Report: **slope** (per-unit gain at small α), **linear_until** (largest α where gain ≥
0.8·slope), **crossover** (α where the absolute margin crosses 0 — the decision flips),
**sat_ratio** (shift(α=8)/(slope·8); <1 = saturated), finiteness.

## Dose-response (strong axes)

| axis | model | g₀ | slope | linear_until | crossover | sat |
|---|---|---:|---:|---:|---:|---:|
| negation | Qwen-1.5B | −4.71 | 5.47 | 1.0 | **0.95** | 0.27 |
| negation | Qwen-7B | −4.84 | 4.61 | 1.0 | **1.29** | 0.20 |
| negation | Mistral-7B | −3.41 | 3.65 | 1.0 | **1.00** | 0.23 |
| certainty | Qwen-1.5B | −3.25 | 6.38 | 0.5 | 1.40 | 0.14 |
| certainty | Mistral-7B | −3.31 | 3.75 | 1.0 | 1.26 | 0.22 |
| sentiment | Qwen-1.5B | +0.97 | 4.59 | 0.5 | none | 0.10 |
| tense | Qwen-7B | −0.15 | 0.38* | 2.0 | 0.46 | 0.49 |
| number | Qwen-1.5B | +1.66 | 0.77* | 4.0 | none | 0.69 |

\* weak axis (small slope).

## What it means for a control surface

- **The linear regime is α ≲ 0.5–1.0.** The surface's per-unit effects were measured at
  α=0.2 — inside the linear regime — so they are valid linear gains.
- **Strong saturation**: at α=8 the shift is only 6–27 % of the linear extrapolation.
  Big α does *not* keep scaling the effect.
- **Crossing a decision needs α ≈ 1.0–1.5** (negation/certainty), which is already in the
  saturated regime — the knob flips the decision near its maximum, not in the linear zone.
- **Composition must happen in the linear regime** (α ≲ 0.5) so effects add; beyond it each
  knob saturates independently and the composed effect is sub-additive.
- **Weak axes** (number, tense-7B) have small slopes and wider apparent linear ranges —
  their surface entries are noise-limited (already flagged).

## Honest limits

- One decision per axis, one layer (0.6n), logit-margin readout (not text).
- Crossover assumes the baseline margin and the direction are independent; near
  saturation the interpolation is coarse.
- Acceptance-lane.

## Re-run

```
python llm/tools/frame_calibrate_alpha.py --models qwen25-1.5b-instruct,qwen25-7b-instruct,mistral-7b-v02
```
