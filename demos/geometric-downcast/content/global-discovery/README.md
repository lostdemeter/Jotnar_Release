# Global discovery — the basis is not in the variance; the contrast makes it real

`llm/tools/global_discovery.py`, Qwen2.5-1.5B-Instruct layer 14.

Local chord clustering was no better than random. This tests global methods.
`capture = ||P_K v||/||v||` (how much of a declared frame lies in the method's
top-K subspace); `best_cos = max |axis · frame|`.

## Variance / chord methods do not recover the frames

| frame | PCA capture / best cos | k-means scatter | global chord |
|---|---|---:|---:|
| sentiment | 0.23 / 0.14 | 0.11 / 0.08 | 0.10 |
| formality | 0.36 / 0.26 | 0.37 / 0.19 | 0.27 |
| politeness | 0.39 / 0.24 | 0.39 / 0.22 | 0.28 |
| certainty | 0.18 / 0.10 | 0.17 / 0.12 | 0.08 |
| tense | 0.49 / 0.28 | 0.43 / 0.24 | 0.25 |
| number | 0.19 / 0.12 | 0.16 / 0.09 | 0.11 |
| intensity | 0.38 / 0.33 | 0.28 / 0.20 | 0.18 |
| negation | 0.44 / 0.26 | 0.44 / 0.26 | 0.29 |

Global chord coherence **0.349** vs shuffled baseline **0.350** — identical. The
dominant global structure is **topic**, not style; the global chords are
isotropic.

## A contrastive method recovers some frames

Contrastive PCA (target = the frame pairs, background = the corpus):

| frame | capture | best cos |
|---|---:|---:|
| **politeness** | **0.83** | **0.52** |
| **negation** | **0.83** | **0.58** |
| formality | 0.48 | 0.31 |
| intensity | 0.44 | 0.29 |
| certainty | 0.40 | 0.25 |
| tense | 0.31 | 0.23 |
| number | 0.27 | 0.17 |
| sentiment | 0.24 | 0.18 |

So a **contrastive** definition recovers politeness/negation strongly, formality
moderately, but sentiment/certainty/number weakly.

## What this says: method or space?

- The **raw space** (variance, centroids, global chords) does **not** imply the
  style basis. The dominant structure is topic; the chords are isotropic.
- A **contrast** (the positive/negative pair) makes some frames real
  (politeness/negation), but not all.
- So the "implied frame structure" is implied by the **contrast**, not by the raw
  geometry: the frame is a contrast, and without the contrast the direction is
  not singled out by the space.

This is the discovery-side version of the program's core claim: **a frame is a
contrast**, not a direction you can read off the raw space.

## Honest limits

- One model/layer; PCA/centroid/global-chord/cPCA on a fiction corpus.
- cPCA uses the frame pairs as the target (not the labels), so it is
  contrastive-but-informed; it is not a fully unsupervised discovery.
- Capture/best-cos are coarse summaries; a frame can be real and still not be in
  the top-K variance.
- Measurement, not a certificate.

## Re-run

```
python llm/tools/global_discovery.py --layer 14 --n 2500 --k 8 --out target/global-discovery
```
