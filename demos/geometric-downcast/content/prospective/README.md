# Prospective test — the coverage rule, predicted before it ran

`llm/tools/frame_prospective.py`, `frame_screen_shapes.py`. Artifacts: `prospective_*.json`;
logs `log_*.txt`.

The rule from `../shape-mixture/` and `../fragility/`: **a shape absent from the training mixture is
destroyed; two siblings of that shape preserve it.** This tests it on shapes that appear in no
previous experiment, with the prediction recorded in the source before any run.

Pre-registered thresholds (in `frame_prospective.py`, `PRED`):

    base target >= 0.80          (otherwise INCONCLUSIVE: no headroom)
    A target    >= 0.90 * base
    B target    <= 0.30 * base
    A - B       >= 0.50

Arms, identical in size (17 families), examples (2400), steps (400), seed: **S** = 15 families from
5 unrelated shapes; **A** = S + 2 target siblings; **B** = S + 2 midpoint families (control).

## Test 1 — `tip_split` (`n*(100+t)/100/k`): INCONCLUSIVE, by design

| arm | target | sibling | control | seen |
|---|---:|---:|---:|---:|
| base | **0.05** | 0.00 | 1.00 | 0.85 |
| A (+ tip siblings) | 0.96 | 1.00 | 0.00 | 1.00 |
| B (+ midpoint) | 0.00 | 0.00 | 1.00 | 1.00 |

Base is 0.05, below the pre-registered 0.80, so **the preservation test is inconclusive** — there
was nothing to preserve. Reporting it as a confirmation would be reading a result into a test that
could not fail.

**Unregistered observation from the same run:** coverage also *teaches*. Base could not do
`tip_split` (0.05); after two siblings, arm A reaches **0.96 on the held-out wording**, while the
control arm stays at 0.00. That is a strong effect but it is not what was pre-registered, so it is
labelled as an observation, not a confirmed prediction.

## Test 2 — `tri_area` (`a*b/2`): confirmed on the registered draw

Screened first (`frame_screen_shapes.py`) precisely because test 1 had no headroom. `tri_area` base
was 1.00, so the preservation question is well-posed.

| arm | target | sibling | control | seen |
|---|---:|---:|---:|---:|
| base | **1.00** | 1.00 | 1.00 | 0.85 |
| A (+ triangle siblings) | **1.00** | 1.00 | **0.01** | 0.97 |
| B (+ midpoint) | **0.20** | 0.00 | 1.00 | 1.00 |

| pre-registered condition | required | measured | |
|---|---:|---:|---|
| base ≥ 0.80 | 0.80 | 1.00 | pass |
| A ≥ 0.90·base | 0.90 | **1.00** | pass |
| B ≤ 0.30·base | 0.30 | **0.20** | pass |
| A − B ≥ 0.50 | 0.50 | **0.80** | pass |

**All four conditions held.** A shape the base model could do perfectly survived fine-tuning when
two siblings of it were in the mixture, and lost 80% of its accuracy when a control shape was there
instead. The control shape shows the mirror image: midpoint is destroyed in A (1.00 → 0.01) and
preserved in B (1.00).

## Sampler variance — the effect is draw-dependent

Training is deterministic given the data, so repeating a run at the same seed is redundant. The
real variance source is the **data draw**. Two more draws (`--train-seed 23`, `37`) on the same
design:

| draw | A target | B target | gap | A control | B control |
|---|---:|---:|---:|---:|---:|
| 11 (registered) | 1.00 | 0.20 | 0.80 | 0.01 | 1.00 |
| 23 | 1.00 | **1.00** | **0.00** | 0.00 | 1.00 |
| 37 | 1.00 | 0.29 | 0.71 | 0.01 | 1.00 |

| arm | mean | range |
|---|---:|---|
| A target | 1.000 | [1.00, 1.00] |
| B target | 0.496 | [0.20, 1.00] |
| gap | 0.504 | [0.00, 0.80] |

Sign consistency across draws: **False** (draw 23 shows no effect at all).

This qualifies the registered result. The **preservation/teaching** half is robust: A is 1.00 in
every draw, on the held-out wording. The **destruction** half is not: one draw in three kept the
shape at 1.00 without covering it. So the honest statement is:

> Coverage reliably preserves; absence sometimes destroys and sometimes does not.

The registered run remains a valid pre-registered pass — the prediction was committed before it —
but it is one sample from a noisy B arm. The battery's preservation of three simple shapes
(`../battery/`) is consistent with this: an unreliable destroyer need not destroy, and its control
shapes additionally shared operator skeletons with those targets.

## What this establishes

- The rule is **prospective**, not post-hoc, for the registered draw: written down, screened for
  headroom, then tested on a shape from outside every previous experiment; all four conditions
  held on that draw. The sampler section above is what stops that from being read as a stable
  effect size.
- The **preservation/teaching** half is stable: A = 1.00 on the held-out wording in all three
  draws; coverage can also teach a shape the base lacks (0.05 → 0.96, unregistered).
- The **destruction** half is a risk, not a law: B ranged 0.20–1.00 across draws, including one
  draw with no effect (gap 0.00).
- The control shape shows the mirror consistently: midpoint is 0.00–0.01 in A and 1.00 in B in
  every draw.

## Caveats

- One model (Qwen-1.5B); three data draws on the registered design; n = 80 per eval set (±0.05).
  The A effect is far outside that; the B effect is not stable across draws.
- The two targets behave differently at base (0.05 and 1.00); the *effect* is what was predicted,
  and it was measured only where headroom existed.
- Screening picked a shape with headroom, which is the correct population for a preservation test
  but does not say how common such shapes are.
- Pre-registration is in-source, not timestamped externally; the git history shows the prediction
  commit precedes the result commit.

## Reproduce

```
python llm/tools/frame_screen_shapes.py                    # pick a shape with base >= 0.80
python llm/tools/frame_prospective.py --shape tri_area --arm base
python llm/tools/frame_prospective.py --shape tri_area --arm A
python llm/tools/frame_prospective.py --shape tri_area --arm B
```
