# Capacity — eight style bits with a larger corpus

`llm/tools/style_bits_sweep.py --n 8000 --min-leaf 2`, layer 14.

Hybrid tree (coarse PCA + declared style directions); sweep the number of style
bits m and measure held-out accuracy per frame.

| m | leaves | held-out style bits |
|---:|---:|---|
| 3 | 64 | sentiment 0.80, formality 0.80, politeness 1.00 |
| 6 | 512 | + certainty 1.00, tense 0.92, number 1.00 |
| 7 | 1024 | + intensity 0.67 |
| 8 | **2048** | + negation 1.00 |

All eight style bits at held-out **0.67–1.00**; the earlier bits stay stable as
more are added; reconstruction falls 0.442 → 0.367. The limit is **capacity and
the weakest frame (intensity)**, not a collapse.

With n=2500/min_leaf=4 the tree capped at 6 bits (512 leaves); growing the corpus
to 8000/min_leaf=2 reaches 8. The capacity curve scales with the corpus.

Caveat: 5 held-out pairs per frame (granularity 0.2); one model/layer.

Re-run:
```
python llm/tools/style_bits_sweep.py --layer 14 --coarse 3 --n 8000 --min-leaf 2 --out target/style-bits-capacity
```
