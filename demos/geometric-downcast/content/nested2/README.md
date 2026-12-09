# Second nested level (intensity) + forward navigation

`llm/tools/nested_level2.py`, Qwen2.5-1.5B-Instruct layer 14.

## Level 2: intensity is a second shared ideal

Each topic has a 2×2 of polarity × intensity (mild/strong).

| metric | value |
|---|---:|
| mean cos(polarity_topic, global polarity) | 0.960 |
| **mean cos(intensity_topic, global intensity)** | **0.955** |
| cos(global polarity, global intensity) | **−0.039** |
| polarity residual vs intensity | 0.039 |
| **intensity transfer across topics** | **1.00** (min 1.00) |

Two results:

- **Intensity is also a shared ideal** (cos 0.955 across 24 topics, transfer 1.00),
  orthogonal to polarity. So there are at least two shared style axes.
- The polarity residual is **not** intensity (0.039). The unexplained part of the
  within-topic polarity direction is not the next ideal; polarity and intensity
  are separate orthogonal axes, not a recursive containment.

So the hierarchy is **two shared orthogonal axes** (polarity, intensity), each
with within-topic versions contained in the global one — not a deep tree.

## Forward navigation: composing three axes lands in the cell

Start from the global mean, add the topic axis, the polarity axis and the
intensity axis, and find the nearest of the 96 (topic × polarity × intensity)
cells:

| | best accuracy | random |
|---|---:|---:|
| topic + polarity + intensity | **1.00** (α=4, β=2, γ=2) | **0.031** |

At the best scales, every target cell is recovered; the random-axis control is
3%. Navigation by **composing shared axes is a real forward operation**, not just
a backward parallelogram. (The accuracy is scale-sensitive; several scale
combinations are poor. This is a threshold phenomenon, like steering.)

## Honest limits

- 24 template topics, 6 markers per cell, one model/layer.
- "Intensity" is defined by the marker sets; a different intensity taxonomy may
  shift the numbers.
- Forward navigation is nearest-cell in the same representation; it does not prove
  a decoded sentence is produced.
- Measurement, not a certificate.

## Re-run

```
python llm/tools/nested_level2.py --layer 14 --out target/nested2
```
