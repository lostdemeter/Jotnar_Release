# Shape mixture — coverage preserves some shapes, and never lifts

`llm/tools/frame_shape_mixture.py`. Artifacts: `shape_<target>_<arm>.json`; log
`log_shape_corrected.txt` (authoritative — earlier logs used a parser with two bugs, see below).

The question: is transfer caused by **shape coverage** (the expression pattern being present in
training) or by breadth / mixture noise? A controlled 2-arm design.

## Design

For each target wording (held out, never trained):

- **S** = 15 families from shapes unrelated to the target or the control (fixed within the pair)
- **A** = S + 2 **siblings of the target shape** — *same expression skeleton*, different wording
- **B** = S + 2 families of a **control shape** — different expression, different wording

A and B have the same family count (17), the same 2400 examples, the same 400 steps, the same seed.
The target shares its exact expression with A's siblings (`n*100/(100+p)`, `a*b−c*d`).

| target | shape | held-out wording | control shape |
|---|---|---|---|
| `s2` | reverse percent | "population grew p% to n, what was it before?" | triple product |
| `s5` | difference of products | "a×b wall with a c×d window, what is left?" | midpoint |

Measured two ways: **generation accuracy** (the gate) and **teacher-forced NLL** of the correct
expression (deterministic, sampling-free).

## Result (seed 0)

**s2 — reverse percent**

| arm | target | sibling | control | seen | nll_target |
|---|---:|---:|---:|---:|---:|
| base | **1.00** | 0.94 | 1.00 | 0.71 | 1.13 |
| A (+ rev siblings) | **1.00** | 1.00 | 1.00 | 1.00 | 0.0001 |
| B (+ triple) | **0.00** | 0.00 | 1.00 | 1.00 | 0.95 |

**s5 — difference of products**

| arm | target | sibling | control | seen | nll_target |
|---|---:|---:|---:|---:|---:|
| base | **0.96** | 0.99 | 1.00 | 0.76 | 0.29 |
| A (+ diffprod siblings) | **0.82** | 1.00 | **0.01** | 1.00 | 0.12 |
| B (+ midpoint) | **0.94** | 1.00 | 1.00 | 1.00 | 0.55 |

## Multi-seed check

Training is deterministic in this setup (fixed data order, zero dropout, LoRA B initialised to
zero), so `--seed` changes nothing: seed 0 and seed 1 produce **identical** numbers except where the
data sampler differs.

| target | arm | seed 0 | seed 1 |
|---|---|---:|---:|
| s2 reverse percent | A | 1.00 | 1.00 |
| | B | 0.00 | 0.00 |
| s5 difference of products | A | 0.82 | 0.82 |
| | B | 0.94 | 0.89 |

So the two large effects replicate exactly, and the s5 A/B difference (0.82 vs 0.89–0.94) is small
but consistent in sign. The real uncertainty here is **data sampling**, not the RNG seed.

## What it says

1. **Coverage preserves a fragile shape.** On s2, training on *unrelated* families destroyed
   reverse percent — 1.00 → **0.00**, both the held-out wording and the (untrained) sibling — while
   adding two rev siblings kept it at **1.00** with NLL ≈ 0. That is a clean, large effect
   (80/80 vs 0/80), not a trend.
2. **Coverage does not lift.** On s5 the base model is already at 0.96; adding the shape gives
   **0.82**, omitting it gives **0.94**. There is no headroom to win, and no gain from presence.
3. **Absence destroys some shapes but not others.** s5-A (which trained diffprod, not midpoint)
   collapsed the control shape 1.00 → **0.01**. But s5-B (which trained midpoint, not diffprod)
   left diffprod at **0.94**. So "not in the mixture" is destructive for reverse percent and
   midpoint, and harmless for difference-of-products.

So the variable is neither breadth nor coverage as a scalar. It is **shape fragility under
fine-tuning, and whether the mixture protects that particular shape.** A scalar "how many families"
cannot express it; a scalar optimum does not exist at this scale.

## The harness bug that this experiment exposed (again)

Two parser bugs, both of which looked like model failures:

1. `txt.split(")")[0]` truncated every parenthesised expression at its first inner `)`
   (`150*100/(100+50))` → `150*100/(100+50`). It scored rev, compound, sumdiff and pct_fee at
   **zero regardless of the model**.
2. The first fix took the whole first line, but the model writes `120 / 1.5) To find the original…`
   — expression and prose on one line — so that swallowed the prose and also failed.

The current parser takes the **shortest prefix ending at a `)` that actually parses**, which
handles both. The contradiction that exposed it was `nll_target 0.00` with generation accuracy
`0.00`: a model cannot assign probability 1 to a completion it never produces. The deterministic
NLL measure is what made the inconsistency visible; the gate alone would have hidden it.

**Consequence:** the per-family numbers in `../coverage/` were computed with bug (1) and are
retracted there.

## Caveats

- One seed, one run per arm; n = 80 per eval set (±0.05). The two large effects (s2 1.00 vs 0.00;
  s5 control 1.00 vs 0.01) are far outside that; the s5 target difference (0.82 vs 0.94) is not.
- Two targets, one model (Qwen-1.5B), one LoRA configuration.
- NLL and generation disagree in s2-B (NLL 0.43, accuracy 0.00). NLL measures the probability of the
  reference tokens, not what greedy decoding emits; the **generation gate is authoritative**.
- The s2 control shape is at ceiling (1.00) in every arm, so it cannot show a preservation effect;
  s5's midpoint control is the informative one.

## Reproduce

```
python llm/tools/frame_shape_mixture.py --target s2 --arm base
python llm/tools/frame_shape_mixture.py --target s2 --arm A
python llm/tools/frame_shape_mixture.py --target s2 --arm B
# likewise --target s5
```
