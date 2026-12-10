# Coverage — corrected (v3): breadth helps a little, never recovers base, and shape dominates

`llm/tools/frame_coverage_train.py`, `frame_coverage_summary.py`.
Artifacts: `coverage_*_s<seed>.json` (v3), `coverage_base_*.json`; logs `log_coverage_v3.txt`.
Retracted earlier runs are in `retracted_buggy_parser/`.

> **History.** v1 (3 points) reported a monotone recovery; v2 (5 points) reported a non-monotone
> curve and per-family destruction. Both used a parser that truncated parenthesised expressions
> (`txt.split(")")[0]`), which scored 4 of the 6 held-out families at **zero regardless of the
> model**. Both sets of numbers are void. This file is the corrected run: fixed parser
> (`../shape-mixture/` explains the bug), 2 seeds, 3 breadths.

## Design

24 structurally distinct families, **6 held out**; 18 trainable. Breadth 8 / 12 / 18 families at
constant 2400 examples and 400 steps. Eval on held-out families (unseen shapes), seen families
(fresh numbers from training shapes), and the 20-item hard battery.

## Result (mean of 2 seeds)

| families | held-out | seen | battery | families retained |
|---|---:|---:|---:|---:|
| **base** | **0.85** | 0.78 | 0.55 | **6/6** |
| 8 | 0.28 [0.28, 0.28] | 1.00 | 0.45 | 2.0/6 |
| 12 | 0.46 [0.43, 0.49] | 1.00 | 0.68 | 3.5/6 |
| 18 | 0.47 [0.38, 0.55] | 1.00 | 0.62 | 3.5/6 |

- **Training memorises:** seen families go to **1.00** in every arm.
- **Held-out never recovers base** (0.85 → 0.28 / 0.46 / 0.47).
- 12 vs 18 is **inside the seed spread**: no resolvable peak. The 8 → 12 rise is real (the two
  seeds agree exactly at 8 and are close at 12).

## Per family — the aggregate is not the mechanism

| families | rev_pct | compound | sumdiff | area_rem | volume | pct_fee |
|---|---:|---:|---:|---:|---:|---:|
| base | 0.65 | **1.00** | **1.00** | 1.00 | 1.00 | 0.60 |
| 8 | 0.05 | **0.00** | 0.00 | 0.97 | 1.00 | **0.00** |
| 12 | 0.80 | **0.00** | 0.40 | 1.00 | 1.00 | **0.00** |
| 18 | 0.50 | **0.00** | 0.53 | 1.00 | 1.00 | **0.00** |

Four different behaviours, exactly as the controlled shape-mixture experiment predicts:

- **Destroyed by any training**: `compound` 1.00 → **0.00** and `pct_fee` 0.60 → **0.00**, in every
  arm at every breadth. Adding more families does not save them.
- **Recovers with breadth**: `sumdiff` 0.00 → 0.40 → 0.53 (base 1.00).
- **Unaffected**: `volume` 1.00 everywhere; `area_rem` 0.97–1.00.
- **Unstable**: `rev_pct` 0.05 / 0.80 / 0.50 against a base of 0.65.

## Answer

**No scalar coverage optimum is resolvable at this scale.** The aggregate rises from 8 to 12 and
then flattens within seed noise, never approaching the base model. The variation that matters is
**shape-specific**: two held-out shapes are destroyed by any training, one recovers with breadth,
two are untouched. A scalar "how many families" cannot express that, which is why the aggregate
moves so little.

The design consequence is the one the controlled experiment gave: **protect fragile shapes
explicitly**; breadth is a weak proxy for doing so.

## Caveats

- One model (Qwen-1.5B), 2 seeds, n = 120 held-out (20 per family) and 20 for the battery. The two
  seeds agree exactly at 8 families and differ at 18 (0.38 vs 0.55), so the 12→18 region is not
  resolved.
- Nested subsets (`TRAINABLE[:n]`): breadth and mixture remain confounded — which is exactly why the
  shape-mixture experiment exists.
- Seen = 1.00 means the training set is memorised; this is a fine-tuning artefact of the scale, not
  a claim about formalization in general.
- `retracted_buggy_parser/` is kept only so the error is auditable.

## Reproduce

```
python llm/tools/frame_coverage_train.py --eval-only
for s in 0 1; do for n in 8 12 18; do
  python llm/tools/frame_coverage_train.py --families $n --seed $s
done; done
python llm/tools/frame_coverage_summary.py --dir target/coverage
```
