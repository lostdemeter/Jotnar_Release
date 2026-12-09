# Unsupervised discovery + the Platonic intersection control

Two experiments, run after the frame work:

1. **Unsupervised discovery** on a natural corpus (Alice / Pride / Moby):
   what are the principal axes of sentence space, and do they match our frames?
2. **Platonic intersection control** at the word level: is the intersection
   concept "the same on two axes" (reachable by either axis order)?

Code: `llm/tools/unsup_frames.py`, `llm/tools/platonic_intersection.py`.

## 1. Unsupervised axes are discourse/topic, not style

3,000 cleaned sentences (Gutenberg headers/footers and chapter headings removed
— before cleaning, pc1 was pure boilerplate), Qwen2.5-1.5B-Instruct layer 14,
PCA of mean-pooled states.

| axis | var | pole reading (examples) | cos with frames |
|---|---:|---|---|
| pc1 | 0.123 | dialogue/imperative vs descriptive narrative | ≤0.06 |
| pc2 | 0.060 | nautical/whaling description vs dialogue | ≤0.12 |
| pc3 | 0.041 | questions/abstract vs named dialogue | ≤0.24 |
| pc4 | 0.037 | concessive/argumentative (`nevertheless`) vs songs/dialogue | politeness +0.32 |

The dominant axes are **narrative mode and topic**, not sentiment/formality/
politeness (|cos| ≤ 0.32). This is the unsupervised confirmation of the content
result: **content/discourse dominates; the hand-designed style frames are
low-variance residuals.**

**The crude intersection test is weak.** Sentences in the top decile of two axes
at once are few and mixed (Jaccard 0.02–0.10); the sentence-level "ideal at an
intersection" is not clean here. That is an honest negative for the crude
operationalization, not for the Platonic idea itself.

## 2. Word-level Platonic intersection: clean 4/4

The prior work found ideals at intersections of dimensions; this tests it
directly with 2×2 concept sets and embedding axes.

| 2×2 | first axis | second axis | **intersection (joint top-1)** | via female+second | via young+gender |
|---|---|---|---|---|:---:|
| man, woman, boy, girl | → woman | → boy | **girl** | girl | girl |
| king, queen, prince, princess | → queen | → prince | **princess** | princess | princess |
| man, woman, king, queen | → woman | → king | **queen** | queen | queen |
| dog, cat, puppy, kitten | → cat | → puppy | **kitten** | kitten | kitten |

In every case the intersection concept is the **top-1 retrieval of the two-axis
sum**, and it is reachable from **either** intermediate: woman + second axis →
girl, and boy + gender axis → girl. That is the operational meaning of "the idea
is the same on two axes": the intersection is a fixed point of both relations.

## What this says together

- **At the word level**, the Platonic intersection structure is real and clean:
  an ideal is the concept at the intersection of two axes, reached identically
  from either axis.
- **At the sentence level**, the space's dominant axes are discourse/topic, and
  the style frames are small residuals. The crude intersection test on sentence
  top-deciles is weak; the word-level test is the clean demonstration.

So the "content" of the space splits: word concepts have a clean compositional
intersection geometry; sentence representations are dominated by discourse/topic,
with style as a low-variance direction on top. The Platonic structure lives
cleanly at the concept level; at the sentence level it must be looked for inside
a topic, not pooled across one.

## Honest limits

- Word-level: four 2×2s, one model, single-token embeddings; the second axis is a
  chosen relation (age/species/royalty), not discovered.
- Sentence-level: 3,000 fictional sentences, one layer, PCA; "topic/discourse" is
  a reading of the poles, not a label.
- The crude intersection test uses top-decile sets; a geometric test (nearest
  corpus point to the two-axis ideal) is the better next step.
- Measurement, not a certificate.

## Re-run

```
python llm/tools/unsup_frames.py --n 3000 --layer 14 --out target/unsup
python llm/tools/platonic_intersection.py --out target/platonic
```
