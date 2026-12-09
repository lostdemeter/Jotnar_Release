# Model branching codebook — the codec works, the bits are topic, not style

`llm/tools/model_branching_codebook.py`, Qwen2.5-1.5B-Instruct layer 14.

The horn-tree codec, built on the representation space by PCA splits: each node is
a branch rotation (the top principal direction) + a threshold; the bit is the
side; a leaf is a horn; the path is the bit string. Encoder = itinerary; decoder
= section (leaf centroid / a member).

Corpus: 1,500 cleaned natural sentences (Alice/Pride/Moby).

## The codec is exact and stable

| metric | value |
|---|---|
| depth / leaves | 6 / **64** |
| leaf occupancy (min/median/max) | 23 / 23 / 24 |
| round trip (centroid re-encodes to its leaf) | **64/64** |
| section invariance (centroid vs a random member) | **63/64** |
| reconstruction relative error (median) | 0.42 |
| bit flip under 5% noise | **0.04** |

So the branching machine is real: 64 horns, a consistent itinerary, a section
that re-encodes to the same leaf, and bits that are 96% stable under noise. The
fiber is wide (42% reconstruction error) — 64 leaves over 1,500 diverse
sentences.

## The bits are not the style bits

Encode the sentiment / formality / politeness minimal pairs through the tree:

| frame | pos/neg land in different leaves | best single-bit accuracy |
|---|---:|---:|
| sentiment | 0.40 | 0.575 |
| formality | 0.35 | 0.55 |
| politeness | 0.40 | 0.65 |

Near chance. The natural PCA splits encode the **dominant variance — topic and
discourse** — not the low-variance style frames. This is the content result in
codec form: **topic dominates; style is a residual the generic tree does not
branch on.**

## What this means

- "Every horn is an output for a bit" is **realizable exactly** on the
  representation: the codec round-trips and is noise-stable.
- But the bits a **generic** tree produces are **position/topic bits**, not
  semantic style bits.
- To get style bits, the **branch rotations must be declared** (frame-aligned),
  not chosen by PCA — the same "the section/rotation is a choice" lesson as the
  downcast and the reverse bridge.

## Honest limits

- One model/layer; PCA-split tree; 64 leaves; median split (balanced).
- The labeled frames are the minimal pairs; a different label set may differ.
- The reconstruction error is large by design (few leaves, diverse corpus).
- Measurement, not a certificate.

## Re-run

```
python llm/tools/model_branching_codebook.py --model Qwen/Qwen2.5-1.5B-Instruct --layer 14 --depth 6 --out target/branch-codebook
```
