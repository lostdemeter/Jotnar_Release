# Unsupervised contrast — the style basis is not the within-topic residual

`llm/tools/unsup_contrast.py`, Qwen2.5-1.5B-Instruct layer 14.

No hand-written pairs. Cluster the corpus (k-means = topics), then compare:
- **between-cluster** covariance (topic / dominant variance);
- **within-cluster** covariance (the residual after removing the topic means);
- local within-cluster PCA directions.

If style is the residual after topic, the within-cluster subspace should capture
it and the between-cluster subspace should not.

## Result: within-topic does not recover the style basis

Capture (`‖P_K v‖/‖v‖`) / best |cos| in the top-8 subspace:

| frame | within-cluster | between-cluster | local within |
|---|---|---:|---:|
| sentiment | 0.29 / 0.23 | 0.15 / 0.10 | 0.21 |
| formality | 0.36 / 0.31 | 0.34 / 0.25 | 0.22 |
| politeness | 0.37 / 0.32 | 0.49 / 0.34 | 0.31 |
| certainty | 0.19 / 0.10 | 0.30 / 0.24 | 0.13 |
| tense | 0.45 / 0.33 | 0.50 / 0.33 | 0.24 |
| number | 0.22 / 0.14 | 0.19 / 0.10 | 0.19 |
| intensity | 0.37 / 0.20 | 0.40 / 0.34 | 0.24 |
| negation | 0.43 / 0.34 | 0.44 / 0.27 | 0.28 |

The within-cluster subspace is only marginally better for sentiment/formality and
worse for politeness/certainty/intensity; best |cos| ≤ 0.34. Removing the topic
means does **not** reveal the style axes: the style frames are a residual
**below** the within-topic variation (content/paraphrase still dominates).

## What this says

- **Unsupervised geometric contrast fails**: local chords, global chords, PCA,
  centroid scatter, and within-topic contrast all miss the style basis.
- **The contrast that works is semantic**: the positive/negative pair (cPCA)
  recovered politeness/negation at 0.83 capture. The geometry alone does not
  single out the axis; the semantic contrast does.

So the "implied frame structure" is implied by a **semantic contrast**, not by
the raw or within-topic geometry. The space supplies the geometry; the contrast
supplies the axis; and the contrast is not geometric-discoverable (by these
methods).

This is the discovery-side form of the program's core claim: **a frame is a
contrast**. The direction is not lying in the space waiting to be found — it is
defined by the contrast.

## Honest limits

- One model/layer; fiction corpus; k-means topics.
- Capture/best-cos are coarse; a frame can be real and still below the top-K.
- The negative is method-specific: a semantic/paraphrase miner might discover the
  contrasts, which would make the basis "implied" in a stronger sense.
- Measurement, not a certificate.

## Re-run

```
python llm/tools/unsup_contrast.py --layer 14 --n 2500 --clusters 16 --k 8 --out target/unsup-contrast
```
