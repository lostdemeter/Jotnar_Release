# Shape atlas — Qwen2-7B residual stream (exploratory)

Status: 2026-12-02. Lane: **exploratory acceptance** (fp16 GPU forward, not a
certificate). No contract change. The gated version is the next step.

This is the shape-first measurement: it asks what the yarn-ball types
(definite / degenerate / indefinite) actually look like per layer on real
hidden states, *before* any decision about a compact weight format.

## Method

- Corpus: 186 sequences, 2269 tokens — 96 windows from the repo docs/asm/rust,
  46 synthetic prompts, 22 aligned concept pairs (France/Japan, hot/cold, …).
- Capture: pre-norm output of all 28 decoder layers, fp16 on a 3090 Ti.
  `out.hidden_states` stops at layer 26; layer 27 pre-norm is captured with a
  pre-hook on the final norm.
- Per layer, with the position-0 attention sink removed:
  - **stream**: spectrum of the hidden states; the top common strand is
    quotiented out to expose the idea subspace;
  - **edit** `E = h_l − h_{l−1}`: spectrum of the layer update;
  - **section/gauge** `orth = ‖E − ⟨E,U⟩U‖ / ‖E‖`, `U = h/‖h‖`;
  - **concept discriminant** `D/(AC) = 1 − cos²` between the two sides of each
    concept pair, on edits and on sections.
- `PR` is the participation ratio `(Σλ)²/Σλ²`. `e90` is the number of
  eigenvalues needed for 90% of the energy. `h*`/`e*` are energy fractions of
  the top-k eigenvalues after quotienting the common strand.

## Profile (phase averages)

| phase | PR idea | PR edit | h100 | h500 | e100 | e500 | D edit | orth | top1 stream |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ball 0–25 | 115.6 | 222.9 | .567 | .883 | .467 | .827 | .476 | .975 | — |
| early 0–8 | 136.7 | 177.3 | .560 | .886 | .521 | .865 | .449 | .982 | .686 |
| mid 9–19 | 109.5 | 265.5 | .569 | .882 | .424 | .795 | .501 | .989 | .987 |
| late 20–25 | 95.2 | 213.1 | .574 | .880 | .466 | .831 | .469 | .938 | .914 |
| funnel 26 | 88.8 | 59.6 | .570 | .868 | .624 | .887 | .389 | .966 | .333 |
| funnel 27 | 27.6 | 14.3 | .794 | .943 | .924 | .987 | .194 | .976 | .234 |

Selected layers:

| l | PR idea | PR edit | rank90 idea | rank90 edit | D edit | D section | top1 stream |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 129 | 128 | 466 | 468 | .371 | .370 | .059 |
| 4 | 136 | 144 | 556 | 619 | .431 | .436 | .997 |
| 8 | 162 | 329 | 627 | 825 | .557 | .563 | .992 |
| 12 | 120 | 274 | 567 | 822 | .558 | .560 | .992 |
| 17 | 98 | 294 | 572 | 817 | .472 | .480 | .997 |
| 22 | 91 | 231 | 553 | 687 | .469 | .492 | .937 |
| 25 | 105 | 216 | 612 | 699 | .488 | .554 | .834 |
| 26 | 89 | 60 | 609 | 546 | .389 | .422 | .333 |
| 27 | 28 | 14 | 299 | 70 | .194 | .221 | .234 |

## Findings

1. **The stream is one common strand.** From layer 3 to 25 the top hidden
   direction carries ~99% of the raw energy (`top1 ≈ .99`). After quotienting
   it, the idea subspace has a soft rank of ~100 but a long tail: ~500–800
   directions for 90% energy. So the stream is a gauge object, but the idea
   above it is not rank-1.

2. **The edits are sections, not stream scaling.** `orth ≈ .98` at every layer.
   The informative part of a layer update is almost entirely orthogonal to the
   residual stream. This is the section law operating in the model: the
   along-stream component is a dose, the section carries the change.

3. **The ball is a genuine multi-strand tangle.** Mid-ball edit soft rank rises
   to ~300 (layer 17), and its 90% rank is ~800 of 3584. The concept
   discriminant stays ~.5 through the ball: the layer keeps the paired concepts
   independent (definite regime). It is *not* a degenerate gauge we can quotient
   away.

4. **The funnel is layers 26–27.** The edit soft rank collapses `223 → 60 → 14`
   and the concept discriminant `D` falls `~.48 → .39 → .19`. At layer 27 the
   paired prompts differ mostly by dose along a common direction, not by a new
   section — the degenerate / gauge case from `ROOT_AS_CANCELLATION.md`. The
   common strand also stops dominating (`top1 .98 → .33 → .23`), i.e. the ball
   unwinds.

5. **Compression is real but not free.** To keep 90% of the ball's idea/update
   energy you need ~500–800 directions (~5–7×), not ~30×. Rank 100 keeps only
   ~57% of the idea and ~47% of the edit. The funnel alone is cheap: layer 27
   keeps 92% of its edit in 100 directions and 99% in 500.

## What this means for a format change

- A compact format justified by "the yarn ball is degenerate, so quotient it"
  is **not supported**. The ball is definite and high-rank; truncating it would
  drop the cross-terms the `edit-ball-two-strand` certificate warns about.
- A format justified by a **declared energy bound on the section** is
  defensible: the rank-energy curve is the contract knob, and it can be set
  per layer (loose in the ball, tight in the funnel).
- The biggest single object is the common strand (~99% of the raw stream). If it
  can be represented as a scalar dose plus a section, the activation side shrinks
  a lot. That is a *representation* question, not a plane-width question, and it
  needs the gated classifier next.

## Caveats

- fp16 capture. Hidden states match the f32 reference to ~5e-4 through the ball
  (~4e-3 at layer 26); edits match to ~6% at layers 10/17 (a difference of large
  numbers). The hidden spectrum and the funnel collapse are robust; the edit
  tail / 90% rank is precision-sensitive and likely an overestimate.
- Corpus is small and technical/English-biased; rank estimates are upper bounds
  for this corpus, not the model.
- The common-strand quotient is one choice (top PC); a different frame/metric
  gives a different section (`metric-sweep`).
- The concept discriminant uses 22 pairs; it is a mean, not a distribution.

## Next step (gated)

1. Re-run the atlas on a float32 subset to pin the edit tail.
2. Reduce each layer to a declared `k`-dim frame, quantize, and run a `k`-dim
   `regime-classifier` listing; certify definite/degenerate/indefinite per layer.
3. Only then decide whether the rank-energy curve justifies a format-v2
   (section rank + declared bound) or whether only the funnel is worth
   compressing.

Artifacts: `/tmp/opencode/shape_atlas_fp16/{H.npy,X0.npy,meta.json,profile.json}`.
Scripts: `shape_corpus_capture.py`, `shape_atlas.py`, `shape_precision_check.py`.
