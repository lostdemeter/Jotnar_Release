# Semantic contrast mining — the description recovers the axis

`llm/tools/semantic_contrast.py`, Qwen2.5-1.5B-Instruct layer 14.

No hand-written pairs. For each frame, generate the two extremes from a
**description of the idea** and take the mean chord:

```
pos = rewrite(s, "clearly positive sentiment")
neg = rewrite(s, "clearly negative sentiment")
mined = mean(embed(pos) − embed(neg))
```

Compare the mined direction to the declared frame direction (from the hand-written
minimal pairs).

## Mined vs declared

| mined \ declared | sentiment | formality | politeness |
|---|---:|---:|---:|
| **sentiment** | **+0.62** | +0.09 | +0.10 |
| **formality** | +0.07 | **+0.58** | +0.08 |
| politeness | +0.25 | **+0.52** | +0.28 |

Sentiment and formality are **recovered from the description** at 0.62 / 0.58,
with good specificity (the off-diagonals are 0.07–0.10). Politeness is **not**
cleanly recovered: it aligns more with formality (0.52) than politeness (0.28).

## Mined vs mined

|  | sentiment | formality | politeness |
|---|---:|---:|---:|
| sentiment | 1.00 | +0.09 | +0.31 |
| formality | +0.09 | 1.00 | **+0.64** |
| politeness | +0.31 | +0.64 | 1.00 |

The model's "formal" and "polite" rewrites overlap (0.64), so mined politeness is
confounded with formality — consistent with the earlier finding that politeness is
the weakest, most entangled frame.

## What this says

- **The description defines the axis.** A natural-language contrast ("clearly
  positive / negative sentiment", "formal / casual register") recovers the
  sentiment and formality directions from the model's own rewrites — no
  hand-written pairs.
- **The geometry alone did not** (local/global/within-topic discovery all failed);
  the **semantic description** did. This is the "it's a way to describe an idea"
  point: the idea is described by a contrast, and the model supplies the geometry.
- **Politeness is confounded** with formality in the generation, so the
  description is not sufficient for that axis here.

So "declared vs implied" resolves: the axis is **implied by the description**, and
the model realizes it. The contrast is the information; the description is how the
contrast is specified.

## Honest limits

- One model/layer; 80 sentences; greedy rewrites (some include meta-commentary).
- Politeness is confounded; a better politeness instruction might separate it.
- Sentiment/formality 0.62/0.58 are moderate, not 1.0: the mined axis is the same
  idea, not the same vector.
- Measurement, not a certificate.

## Re-run

```
python llm/tools/semantic_contrast.py --layer 14 --n 80 --out target/semantic-contrast
```
