# Hybrid branching codebook — topic bits coarse, style bits fine

`llm/tools/hybrid_codebook.py`, Qwen2.5-1.5B-Instruct layer 14.

The two-scale codebook: a binary tree over 1,500 sentence representations where
- **depth < 3**: split along the top principal direction (**topic**);
- **depth ≥ 3**: split along a **declared style direction** (sentiment,
  formality, politeness, cycling), at the node median.

Style directions are estimated on a **train split** of the minimal pairs; the
labeled check is on the **held-out** split.

## The codec stays exact and stable

| metric | value |
|---|---|
| leaves (depth 6) | 64 |
| occupancy (min/median/max) | 23 / 23 / 24 |
| round trip (centroid re-encodes) | **64/64** |
| section invariance (centroid vs member) | 62/64 |
| reconstruction error (median) | 0.435 |
| bit flip at 5% noise | **0.029** |

## The fine bits are style

Held-out style-bit accuracy (5 held-out pairs per frame):

| frame | generic PCA tree (best bit) | **hybrid, held-out style bit** | in-sample |
|---|---:|---:|---:|
| sentiment | 0.575 | **0.80** | 0.95 |
| formality | 0.55 | **0.80** | 0.825 |
| politeness | 0.65 | **1.00** | 0.975 |

The generic tree's bits were near chance; declaring the fine rotations makes the
bits semantic, and they generalise to held-out pairs (5 pairs each; granularity
0.2).

## What this establishes

- **Two scales work**: the coarse PCA levels partition by topic and keep the
  codec stable; the fine declared rotations give style bits.
- **The rotation choice is the meaning**: the same tree with PCA splits produces
  topic bits (near-chance style separation); with declared style splits, the fine
  bits separate sentiment/formality/politeness at 0.80–1.00 held out.
- The horn-tree machine ("every horn is an output for a bit") is realizable with
  a **declared** branch rotation at each level.

## Honest limits

- 5 held-out pairs per frame (accuracy granularity 0.2); one model/layer.
- Style directions are estimated from the minimal pairs (the frames are strong);
  the held-out split reduces but does not remove the "declared" nature.
- The coarse "topic" bits are PCA by construction, not independently labeled.
- Measurement, not a certificate.

## Re-run

```
python llm/tools/hybrid_codebook.py --model Qwen/Qwen2.5-1.5B-Instruct --layer 14 --depth 6 --coarse 3 --out target/hybrid-codebook
```
