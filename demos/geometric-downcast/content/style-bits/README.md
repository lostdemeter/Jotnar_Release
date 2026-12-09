# How many style (navigational) bits? — six, then capacity

`llm/tools/style_bits_sweep.py`, Qwen2.5-1.5B-Instruct layer 14.

Hybrid tree: coarse PCA (topic) then a sequence of **declared frame directions**,
one per fine level. Sweep the number of style bits m and, for each m, measure the
**held-out** accuracy of each frame's bit at its level (style directions estimated
on a train split).

## The frame directions are nearly orthogonal

Pairwise cosines of the eight declared directions:

|  | sent | form | polit | cert | tense | num | inten | neg |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| sentiment | 1.00 | 0.11 | 0.08 | 0.03 | −0.02 | −0.03 | 0.01 | 0.09 |
| formality | 0.11 | 1.00 | **0.36** | −0.02 | −0.09 | 0.11 | 0.12 | −0.07 |
| politeness | 0.08 | 0.36 | 1.00 | −0.09 | −0.08 | −0.09 | 0.13 | −0.25 |
| certainty | 0.03 | −0.02 | −0.09 | 1.00 | 0.09 | 0.02 | 0.02 | 0.05 |
| tense | −0.02 | −0.09 | −0.08 | 0.09 | 1.00 | 0.10 | −0.13 | −0.00 |
| number | −0.03 | 0.11 | −0.09 | 0.02 | 0.10 | 1.00 | −0.06 | −0.10 |
| intensity | 0.01 | 0.12 | 0.13 | 0.02 | −0.13 | −0.06 | 1.00 | 0.09 |
| negation | 0.09 | −0.07 | −0.25 | 0.05 | −0.00 | −0.10 | 0.09 | 1.00 |

Max off-diagonal |cos| = 0.36 (formality–politeness); most are < 0.15. The frames
are a **near-orthogonal basis** — independent navigational directions.

## The codec holds six style bits

| m | leaves | reconstruction | noise flip | held-out style bits |
|---:|---:|---:|---:|---|
| 1 | 16 | 0.440 | 0.015 | sentiment 0.80 |
| 2 | 32 | 0.435 | 0.011 | + formality 0.80 |
| 3 | 64 | 0.429 | 0.009 | + politeness 1.00 |
| 4 | 128 | 0.420 | 0.013 | + certainty 1.00 |
| 5 | 256 | 0.405 | 0.011 | + tense 1.00 |
| 6 | **512** | **0.381** | 0.031 | + number 1.00 |
| 7–8 | 512 | 0.381 | 0.031 | intensity / negation: **no bit (capacity)** |

Six style bits at held-out **0.80–1.00**. Adding more levels is limited by the
corpus/tree capacity (512 leaves at n=2500, min_leaf=4), **not** by a loss of
generalization: the bits that exist stay stable as more are added.

## The reading, in your terms

The "information" is the **navigational directions of the implied frame
structure**:

- each bit is the **sign of the projection onto a declared frame direction**
  (a navigation choice);
- the frame directions are **near-orthogonal**, so they are independent
  navigational axes;
- the codec can carry as many bits as there are independent directions **up to
  capacity**; the semantic bits do not degrade — the tree just runs out of leaves.

The labels (sentiment, formality, …) are names; the **directions are the
information**. This is the codec form of the whole program: structure is generic,
content is the declared frame, and the frame is a set of near-orthogonal
navigation axes.

## Honest limits

- 5 held-out pairs per frame (accuracy granularity 0.2); one model/layer.
- The frames are hand-designed; the "implied structure" is the declared set.
- Capacity limit is a corpus/depth choice (n=2500, min_leaf=4); a larger corpus
  would allow more bits.
- Measurement, not a certificate.

## Re-run

```
python llm/tools/style_bits_sweep.py --model Qwen/Qwen2.5-1.5B-Instruct --layer 14 --coarse 3 --n 2500 --out target/style-bits
```
