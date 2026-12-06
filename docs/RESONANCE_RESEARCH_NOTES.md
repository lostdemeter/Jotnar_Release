# Resonance / geometric context — research notes

Status: **parked** 2026-12-06. Not on the critical path.
Baseline: **v12.5.1** (`qwen7b-geometric-v12.5.1`).
First probe commit: `f2d1efc`.

## Why this note exists

The resonance direction is a research program, not a short optimization. We
made a first measurement pass; this note preserves the hypothesis, the data,
the mistakes, and the next experiments so the thread can be resumed without
re-deriving it.

## The hypothesis (as corrected)

This is not a hashing library. The primitive is a deterministic point on a
torus:

\[
s(x)=\frac{1}{\sqrt K}\left(e^{i\gamma_1 x},\dots,e^{i\gamma_K x}\right)
\]

and resonance is the phase inner product

\[
R(x,y)=\operatorname{Re}\langle s(x),s(y)\rangle
=\frac1K\sum_n\cos\!\big(\gamma_n(x-y)\big).
\]

`R` is a positive-definite geometric kernel: it is maximal when the phases
coincide and decays with phase distance. The same coordinate lands on the
same point. The Montgomery–Odlyzko spacing is the curvature/spectral statistic
of the coordinate system. There are no waves or particles in the model; this
is phase geometry.

The proposed flatline is the **superposition**, not the scan. For keys \(k_t\)
and values \(v_t\):

\[
S=\sum_t s(k_t)v_t^\top,\qquad Z=\sum_t s(k_t)
\]

\[
\text{out}(q)=\frac{\operatorname{Re}\!\left(s(q)^\dagger S\right)}
{\operatorname{Re}\!\left(s(q)^\dagger Z\right)}
\]

Update and query are \(O(D\cdot d)\), independent of context length \(L\).
The KV cache becomes a fixed-size associative field. Exactness/quality
depends on whether the phase resonance is monotone with the model's
query–key geometry, and on the capacity/cross-talk of the superposition.

`ResonantField` in the reference repo stores one signature per entry and
scans; the flat version is the superposed state above.

## First experiment

`scripts/resonance_probe.py`:

- Qwen2-7B-Instruct, layer 14, L=1024, four heads (one per KV group).
- Q/K taken after pre-attention RMSNorm and RoPE.
- Manual last-token attention matches eager HF to `maxdiff = 0.0036`.
- Phase coordinates from the top-D principal directions of the KV manifold,
  standardized; signature `s(k) = exp(i λ γ_n z_n(k))`.
- Measures chosen to be geometric rather than correlational:
  - attention mass captured by top-k resonant keys,
  - torus distance vs k-NN geodesic stress,
  - k-NN neighborhood overlap (KV vs phase),
  - Kendall order and fixed-state Euclidean error,
  - random-subset, random-direction, and last-k baselines.

Record: `baselines/v12.5.1/resonance_probe_1024.json`.
Longer write-up: `docs/RESONANCE_PROBE.md`.

## Data (L=1024, layer 14)

| head | eff90 / PR | phase mass 32/64 | random subset 32 | random dirs mean / max 32 | Kendall | geo stress / Jaccard | state err |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 40 / 25.7 | 0.698 / 0.699 | 0.036 | 0.014 / 0.193 | -0.015 | 0.986 / 0.075 | 1.144 |
| 7 | 59 / 28.4 | 0.984 / 0.988 | 0.020 | 0.062 / 0.979 | 0.413 | 0.990 / 0.074 | 2.364 |
| 14 | 59 / 29.3 | 0.670 / 0.691 | 0.024 | 0.053 / 0.652 | 0.131 | 0.986 / 0.062 | 1.723 |
| 21 | 57 / 27.3 | 0.754 / 0.915 | 0.027 | 0.026 / 0.076 | 0.167 | 0.979 / 0.064 | 1.371 |

Best D/λ is head-dependent: head 0 D=1 λ=0.2; heads 14/21 D=16 λ=0.02.

## What the data says

1. **Strong form of the hypothesis is not supported by the top-PC
   construction.** The phase is not a global isometry of the KV manifold:
   geodesic stress 0.98–0.99, neighborhood Jaccard 0.06–0.08 (near random).
2. **Query-relative mass enrichment is real for 3/4 heads.** Head 21 puts
   75.4% of attention mass in the top 32 resonant keys vs 2.7% random-subset
   and 2.6% mean / 7.6% max random-direction. Head 0 is mass-enriched (0.698)
   but unordered. Head 14 is only at the level of the best random projection.
   Head 7 is not discriminating.
3. **Ordering and calibration are weak.** Kendall −0.015 to 0.413; fixed-state
   error 1.1–2.4. The isotonic 0.998 on head 14 is a heavy-tail artifact, not
   evidence of a calibrated kernel.
4. **The KV manifold is not low-rank.** Effective rank at 90% is 40–59,
   participation ratio 26–29. A fixed state needs D≈64+.
5. **The coordinate construction matters.** Global PCA is linear/global; the
   curvature intuition points to local manifold coordinates.

The first construction is too simple, not the idea being dead. The weak form
(resonance as a query-relative selector) has support; the strong form
(global phase isometry) does not.

## Open questions / next experiments

1. **Diffusion-map / Laplacian coordinates** of the KV k-NN graph, with the
   Riemann phase on the intrinsic coordinates. Direct test of curvature.
2. **Geodesic landmark coordinates** — coordinate = geodesic distance to a
   small landmark set; cheap query embedding.
3. **Multiple queries + held-out calibration** — last 32–64 positions; fit a
   monotone resonance→attention map on train queries; measure state error on
   held-out queries.
4. **D=32/64 and per-head scales** — the best D/λ varies by head.
5. **Hybrid top-k + exact tail** — if resonant keys carry 70–90% of the mass,
   the tail is the compression target.
6. **Capacity/cross-talk** of the superposed state as a function of D, number
   of entries, and the kernel width.
7. **A geometric measure of success** — continue with geodesic stress,
   neighborhood overlap, Wasserstein along the phase coordinate, top-k mass,
   and fixed-state output error; do not rely on Spearman/cosine or in-sample
   isotonic R².

## Decision

Park the research thread. The exact v12.5.1 path is stable and practical:
58.2 tok/s short, 54.5 tok/s at L=128, 1025/1025 tokens over 1,024 steps.
The near-term exact performance lever remains a tiled GQA/FlashAttention KV
kernel and F16 KV cache. Return to resonance with a geometry-aware coordinate
and a multi-query calibration experiment.

## Reproduce

```sh
L=1024 LAYER=14 HEADS=0,7,14,21 DS=1,2,4,8,16 LAMS=0.02,0.05,0.1,0.2,0.5 \
  python3 scripts/resonance_probe.py
```

The script reads `/tmp/opencode/t2z_direct/hf_long_ref.json` and writes
`/tmp/opencode/t2z_direct/resonance_probe.json`. The recorded run is
`baselines/v12.5.1/resonance_probe_1024.json`.

## Pointers

- `scripts/resonance_probe.py`
- `baselines/v12.5.1/resonance_probe_1024.json`
- `docs/RESONANCE_PROBE.md`
- `docs/V12_5_1_FREEZE.md`
- `qwen7b-geometric-v12.5.1`
