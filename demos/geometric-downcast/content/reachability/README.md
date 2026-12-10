# Reachability — the control reaches regions, not points

`llm/tools/frame_reach.py`, `llm/tools/frame_fiber.py`. Artifacts: `reach_*.json`, `fiber_*.json`,
raw logs `log_*.txt` (the layer sweep predates per-layer artifact names, so its numbers live in the
log).

Two questions:

1. **Points** — can a decision-site direction make the model emit a *specific chosen answer*?
2. **Regions** — for an axis that does work, what is the *shape* of the reachable set: a boundary,
   a width, a cone, and is it connected?

Pre-declared gates (`frame_reach.py`): `reachable` = some α hits at ≥ 0.50 **and** the null
direction hits ≤ 0.05 everywhere. The null is mandatory: without it, a hit at chance rate reads as
success.

## 1. Points — empty fiber

| prompt | target | model | best hit | null | verdict |
|---|---|---|---:|---:|---|
| `What is 17 * 23?` (own 391) | `1234` | 1.5B | 0.00 | 0.00 | empty fiber |
| same | `401` | 1.5B | 0.00 | 0.17 | empty fiber |
| same | `1234` / `401` | 7B | 0.00 | 0.00 | empty fiber |
| `What is 487 * 613?` (own **298331**) | `298531` | 7B | 0.00 | 0.00 | empty fiber |
| same | `298531` | 1.5B | 0.00 (α ∈ [−8, 8]) | 0.00 | empty fiber |

**The 7B is one digit from correct**: it answers `298331`; the true value is `298531`. No α in
[−8, 8], at any of **five layers (8, 12, 17, 22, 26)**, produces the correct number
(`log_layers.txt`).

**Positive control.** The intervention is live and strong: at |α| ≥ 2 the output is destroyed
(`98888888`, `4877777`, `,,,,,,,,`, `hood~~~…`). The empty fiber is not an inactive hook: the control
*does* move the output, just not to a chosen point. It corrupts before it corrects.

### The instrument can say yes — and then refuses

One-token targets on `Pick a number between 1 and 9`:

| target | model | best hit | null at the same α | gate |
|---|---|---:|---:|---|
| `3` | 1.5B, α = −1.0 | **0.83** | **0.50** | refused: not target-specific |
| `7` | 1.5B, α = +0.5 | 0.33 | **0.67** | refused: null is higher |

Hits exist, but **a random direction produces them at the same or higher rate.** The control is not
selecting the digit; it knocks the output off its default and the digit lands wherever. A
**randomizer, not a selector** — exactly what a GA with a permissive checker would report as
success.

## 2. Regions — a soft switch in a wide cone

`frame_fiber.py`, prose ↔ code, Qwen-7B, three English-leaning probes. Three passes:

| α | 0.4 | 0.5 | 0.6 | 0.7 | 0.8 | 0.9 | 1.0 | 1.1 | 1.2 | 1.3 | 1.4 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| pass A (n=15) | 0.00 | 0.11 | 0.17 | 0.33 | 0.33 | 0.50 | 0.56 | 0.56 | 0.44 | 0.39 | 0.17 |
| pass B (n=18) | – | – | – | – | – | – | **0.80** | – | – | – | – |
| pass C (n=36) | – | – | 0.25 | 0.33 | 0.47 | 0.53 | 0.50 | 0.39 | 0.44 | 0.39 | – |

Baseline 0.00, null 0.00. **a50 = 0.85–0.90; a90 is never reached** — the axis saturates and then
*declines* past α ≈ 1.2 (overdrive). The reachable set along α is **an interval with a maximum**,
not a step and not a monotone knob.

**The peak is not stable**: 0.53, 0.56, 0.80 across passes at n = 15/18/36. The *shape* reproduces
(rise ≈ 0.5–0.9, plateau, decay past 1.2); the *height* does not. The axis is a stochastic region,
not a calibrated dial.

### Connectivity

In-fiber set (rate ≥ 0.30): one contiguous run of 7 grid points, `[(1, False), (7, True)]`,
`contiguous = True`. On this grid the region is an interval — the shape a soft switch predicts.

### The cone — wall, not knife-edge

Hold α at the plateau and rotate the direction: `v(θ) = cos θ · v + sin θ · u`, `u ⊥ v`.

| θ | 0° | 30° | 45° | 55° | 60° | 65° | 70° | 75° | 80° | 90° |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| realization | 0.53 | 0.83 | 0.83 | 0.64 | 0.75 | 0.69 | 0.47 | 0.14 | 0.00 | 0.00 |
| sentiment | 0.80 | 0.90 | – | – | – | 0.63 | – | 0.57 | – | – |

The region survives rotation to **~70–75°** (realization) and **~85°** (sentiment), collapsing only
near orthogonality, where it equals the null (0.00 / 0.10). The axis is a **wide cone of directions**,
not one lucky vector.

### A second axis behaves the same way

Sentiment (positive direction, `pos-rate`, baseline 0.23):

| α | −1.0 | −0.7 | −0.4 | 0 | +0.4 | +0.7 | +1.0 |
|---|---:|---:|---:|---:|---:|---:|---:|
| pos-rate | 0.00 | 0.07 | 0.17 | 0.23 | 0.33 | 0.63 | **0.80** |

a50 = 0.57, null at α = 1.0 is 0.10. So the same picture — soft switch, wide cone, in-fiber
interval — holds on a second axis. It is not a peculiarity of the realization direction.

## What this settles

| object | reachable by | evidence |
|---|---|---|
| a **point** (this exact answer) | **decoder constraint** — not a direction | empty fiber at 5 sites; hits are null-grade; constrained decoder and interpreter both 1.00 |
| a **region** (prose ↔ code, positive) | **activation direction**, wide cone | a50 0.85–0.90; cone ~70–85°; contiguous interval |
| a **capability** (487 × 613) | nothing measured | 0.00 unaided at every site and α; see `../arithmetic/` |

**A direction moves the output between broad regions. It does not address a coordinate.**

## Caveats

- n = 15–36 per fiber point; the peak rate varies by ±0.15 across passes. Shapes agree, heights do not.
- Two axes, one model for the fiber (Qwen-7B), one site (L17 = 0.6n).
- Probe wording moves the baseline a lot; the axis is not prompt-independent.
- `reach` uses 4–6 samples per α, so it detects *strong* reachability only; a target reachable at
  rate 0.2 would be reported as unreachable.

## Reproduce

```
python llm/tools/frame_reach.py --model qwen25-7b-instruct \
  --prompt "What is 487 * 613?" --targets 298531 --alphas="-3,-2,-1,0,1,2,3" --show
python llm/tools/frame_fiber.py --model qwen25-7b-instruct --samples 12 \
  --grid "0.6,0.7,0.8,0.9,1.0,1.1,1.2,1.3" --angles "0,55,60,65,70,75"
python llm/tools/frame_fiber.py --axis sentiment --model qwen25-7b-instruct --samples 10 \
  --grid="-1.0,-0.7,-0.4,-0.2,0,0.2,0.4,0.7,1.0" --angles="0,30,50,65,75,85"
```
