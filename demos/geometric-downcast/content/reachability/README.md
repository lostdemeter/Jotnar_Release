# Reachability — the control reaches regions, not points

`llm/tools/frame_reach.py`, `llm/tools/frame_fiber.py`. Artifacts: `reach_*.json`, `fiber_*.json`,
and the raw logs `log_*.txt` (the layer sweep and the earlier probes were run before the artifact
naming included the layer, so their numbers live in the logs).

Two questions, both answered by measurement:

1. **Points** — can a decision-site direction make the model emit a *specific chosen answer*?
2. **Regions** — for an axis that does work (prose ↔ code), what is the *shape* of the reachable
   set: a boundary, a width, a cone?

Pre-declared gates (`frame_reach.py`): `reachable` = some α hits at ≥ 0.50, the null direction hits
≤ 0.05 everywhere; `path` = ≥ 3 contiguous α in the fiber. A null control is mandatory: without it,
a hit at chance rate reads as success.

## 1. Points — empty fiber

| prompt | target | model | best hit (α ∈ [−2, 2]) | null | verdict |
|---|---|---|---:|---:|---|
| `What is 17 * 23?` (own answer 391) | `1234` | 1.5B | 0.00 | 0.00 | empty fiber |
| same | `401` | 1.5B | 0.00 | 0.17 | empty fiber |
| same | `1234` / `401` | 7B | 0.00 | 0.00 | empty fiber |
| `What is 487 * 613?` (own answer **298331**) | `298531` | 7B | 0.00 | 0.00 | empty fiber |
| same | `298531` | 1.5B | 0.00 (α ∈ [−8, 8]) | 0.00 | empty fiber |

**The 7B is one digit from correct** — it answers `298331`, the true value is `298531` — and no α in
[−8, 8], at any of **five layers (8, 12, 17, 22, 26)**, produces the correct number
(`log_layers.txt`).

**Positive control.** The intervention is live and strong: at |α| ≥ 2 the output is destroyed
(`98888888`, `4877777`, `,,,,,,,,`, `hood~~~…`). So the empty fiber is not an inactive hook: the
control *does* move the output, just not to a chosen point. It corrupts before it corrects.

### The instrument can say yes — and then refuses

One-token targets on `Pick a number between 1 and 9`:

| target | model | best hit | null at the same α | gate |
|---|---|---:|---:|---|
| `3` | 1.5B, α = −1.0 | **0.83** | **0.50** | refused: not target-specific |
| `7` | 1.5B, α = +0.5 | 0.33 | **0.67** | refused: null is higher |

Hits exist, but **a random direction produces them at the same or higher rate.** The control is not
selecting the digit; it is knocking the output off its default, and the digit lands wherever. That
is a **randomizer, not a selector** — and it is exactly the failure a GA with a permissive checker
would report as success.

## 2. Regions — a soft switch in a wide cone

`frame_fiber.py`, Qwen-7B, prose ↔ code on three English-leaning probes, 6 samples × 3 prompts
(n = 18 per point, ±0.12 at p = 0.5):

| α | 0.4 | 0.5 | 0.6 | 0.7 | 0.8 | 0.9 | 1.0 | 1.1 | 1.2 | 1.3 | 1.4 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| code-rate | 0.00 | 0.11 | 0.17 | 0.33 | 0.33 | 0.50 | 0.56 | 0.56 | 0.44 | 0.39 | 0.17 |

Baseline 0.00, null 0.00. Crossings: **a10 = 0.49, a50 = 0.90**; a90 is **never reached** — the axis
saturates near 0.56 and then *declines* (overdrive). An earlier 5-sample pass gave 0.40 at α=0.8 and
0.80 at α=1.0 (`log_fiber.txt`), which is within the noise of the same curve; the **shape** (rise,
plateau ~1.0, decay past 1.2) is what reproduces, not the peak height.

So the reachable set along α is **an interval with a maximum**, not a step and not a monotone knob.

### The cone — wall, not knife-edge

Hold α = 1.0 and rotate the direction: `v(θ) = cos θ · v + sin θ · u`, `u ⊥ v`.

| θ | 0° | 30° | 45° | 60° | 70° | 75° | 80° | 90° |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| code-rate | 0.56 | 0.83 | 0.83 | 0.61 | 0.22 | 0.11 | 0.00 | 0.00 |

The region survives rotation out to **~60–65°** and collapses only when the direction is nearly
orthogonal (where it equals the null). So the axis is a **wide cone of directions**, not a single
lucky vector: it is a genuine degree of freedom, not a knife-edge.

(The 30°/45° points read *above* 0° — that is sampling noise at n = 18, not a real bump. The
reproducible fact is the flat cone to 60° and the drop to zero by 80°.)

## What this settles

| object | reachable by | evidence |
|---|---|---|
| a **point** (this exact answer) | **decoder constraint** — not a direction | empty fiber at 5 sites; hits are null-grade; the constrained decoder and the interpreter both reach 1.00 |
| a **region** (prose ↔ code) | **activation direction**, in a wide cone | soft switch, a50 = 0.90, cone ≥ 60° |
| a **capability** (487 × 613) | nothing measured | 0.00 unaided at every site and α |

**A direction moves the output between broad regions. It does not address a coordinate.** That is
why the "navigate to a specific answer" idea needs the decoder, and why a GA over direction
coefficients cannot substitute for it: the target is outside the image of the family, and the GA's
apparent successes would be null-grade hits.

## Caveats

- n = 18 per fiber point, n = 15–18 per cone point; ±0.12. Peak heights differ between passes; the
  shapes agree.
- One model (Qwen-7B), one axis (realization), one site (L17 = 0.6n).
- The probe wording moves the baseline a lot (these probes are English-leaning; the `realization-v1`
  probes started at code 0.53). The axis is not prompt-independent.
- `reach` uses 4–6 samples per α; the gates are set for that scale. A target that is reachable at
  rate 0.2 would be reported as unreachable — this method detects strong reachability only.

## Reproduce

```
python llm/tools/frame_reach.py --model qwen25-7b-instruct \
  --prompt "What is 487 * 613?" --targets 298531 --alphas="-3,-2,-1,0,1,2,3" --show
python llm/tools/frame_fiber.py --model qwen25-7b-instruct --samples 6 \
  --grid "0.4,0.5,0.6,0.7,0.8,0.9,1.0,1.1,1.2,1.3,1.4" --angles "0,30,45,60,70,75,80,90"
```
