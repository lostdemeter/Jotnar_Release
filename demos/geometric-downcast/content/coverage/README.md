# Coverage — breadth reverses the held-out-template collapse

`llm/tools/frame_coverage_train.py`. Artifacts: `coverage_<model>_f<N>.json`,
`coverage_base_<model>.json`; raw log `log_coverage.txt`.

The previous formalizer run trained 12 templates, held out 2, and took unseen-template accuracy from
**0.29 (base) to 0.00 (trained)**. Was that a property of fine-tuning, or of narrow coverage?

## Design

- **24 structurally distinct families** (different expression shapes, not restatements):
  rate, percent, percent-left, area, perimeter, unit rate, work, recipe, average, fraction,
  reading rate, consecutive, reverse percent, compound, sum/difference, change, unit total,
  packing, wage, area-removed, square perimeter, volume, speed (reverse), percent+fee.
- **6 held out and never trained**: reverse percent, compound rise/fall, sum/difference,
  area-removed, volume, percent+fee. Each has an expression shape that appears in **no** training
  family (one candidate was replaced because it shared `n·a/b` with a trained family).
- **Breadth varies**: 8 / 14 / 18 of the 18 trainable families.
- **Held constant**: 2400 training examples, 400 steps, rank 16, lr 2e-4. So breadth is the only
  variable — which means examples *per family* falls with breadth (300 → 171 → 133).

Evaluation on the same three sets every time: held-out families (120 items), seen families
(120 fresh numbers), and the 20-item hard battery.

## Result

| | base | 8 families | 14 families | 18 families |
|---|---:|---:|---:|---:|
| **held-out families** | **0.46** | **0.23** | **0.36** | **0.41** |
| seen families | 0.62 | 0.60 | **0.72** | **0.73** |
| hard battery (n=20) | 0.40 | 0.25 | 0.45 | 0.55 |
| final training loss | – | 0.000 | 0.000 | 0.003 |

**Held-out-family accuracy rises monotonically with breadth: 0.23 → 0.36 → 0.41.** At full breadth
it is within noise of the base model (49/120 vs 55/120; the gap is ~1 σ at n=120), while seen-family
accuracy improves (0.62 → 0.73) and the hard battery improves (8/20 → 11/20).

So the earlier 0.29 → 0.00 was a **narrow-coverage effect**, not a property of fine-tuning. With
breadth, the adapter stops overwriting the base model's formalization behaviour and starts adding to
it.

## Reading the shape

- At 8 families the model trains to loss 0 and **loses** transfer (0.46 → 0.23) and battery
  performance (0.40 → 0.25). That is the memorization regime, reproduced.
- At 18 families it trains to loss 0.003 — it no longer fits everything — and transfer is preserved
  while seen and battery accuracy rise. The model is being pushed to a *shared* mapping rather than
  a lookup.
- The fact that battery accuracy (unseen at training) goes **up** at 18 families is the useful part:
  broad formalization training can transfer to hand-written problems, not just to its own templates.

## Caveats

- One model (Qwen-1.5B), one seed, 400 steps, rank 16. The monotone direction is clear; individual
  numbers are not tight (n=120 and n=20).
- Breadth and depth are confounded by design: at constant compute, more families means fewer
  examples each. A follow-up should hold examples-per-family constant and raise compute, to separate
  "more shapes" from "less repetition".
- The base model already scores 0.46 on the held-out families, so the headroom is moderate; a harder
  held-out set would sharpen the comparison.
- Aggregate only: the per-family breakdown of which held-out shapes improved is the obvious next cut.

## Reproduce

```
python llm/tools/frame_coverage_train.py --eval-only
for n in 8 14 18; do python llm/tools/frame_coverage_train.py --families $n; done
```
