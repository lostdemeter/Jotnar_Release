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

## Test 2 — `tri_area` (`a*b/2`): CONFIRMED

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

## What this establishes

- The rule is **prospective**, not post-hoc: written down, screened for headroom, then tested on a
  shape from outside every previous experiment, and it held on every condition.
- The effect is large where it is measurable: **1.00 vs 0.20** with a matched design.
- The same run shows coverage can also **teach** a shape the base lacks (0.05 → 0.96), which is a
  different claim and remains unregistered.
- The control arm reproduces the interference result independently: whatever is not covered is at
  risk, and the risk lands on the control shape as predicted.

## Caveats

- One model (Qwen-1.5B), one deterministic run per arm; n = 80 per eval set (±0.05). The effect is
  far outside that.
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
