# Resonance / geometry probe — first data

Status: 2026-12-06. Exploratory; not a claim of parity or a version freeze.

## Question

Is there a geometric coordinate built from the Riemann-zero phase such that
resonance is monotone with the model's KV/attention geometry — and can a
fixed-size superposed field replace the growing KV scan?

## Method

`scripts/resonance_probe.py` extracts exact Q/K/V and attention from Qwen2-7B
layer 14 at L=1024 (France-prompt continuation, four heads, one per KV group).

- Q/K are taken after the pre-attention RMSNorm and RoPE.
- The manual last-token attention matches the eager HF weights to
  `maxdiff = 0.0036`.
- Phase coordinates are the top-D principal directions of the KV manifold,
  standardized, with signature
  `s(k) = exp(i λ γ_n z_n(k))`.
- Resonance uses the complex kernel; the torus distance is the wrapped phase
  distance. No waves/particles are assumed; this is a phase geometry.

Measures are geometric rather than correlational:

- attention mass captured by the top-k resonant keys;
- torus distance vs k-NN geodesic stress on the KV manifold;
- k-NN neighborhood overlap (KV vs phase);
- Kendall order and isotonic monotone fit;
- fixed-state output error (Euclidean, not cosine);
- random-subset, random-direction, and last-k baselines.

## Data (L=1024, layer 14)

| head | eff90 / PR | best phase mass 32/64 | random subset 32 | random dirs mean / max 32 | last-32 | Kendall | geo stress / Jaccard | state err |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 40 / 25.7 | 0.698 / 0.699 | 0.036 | 0.014 / 0.193 | ~0 | -0.015 | 0.986 / 0.075 | 1.144 |
| 7 | 59 / 28.4 | 0.984 / 0.988 | 0.020 | 0.062 / 0.979 | ~0 | 0.413 | 0.990 / 0.074 | 2.364 |
| 14 | 59 / 29.3 | 0.670 / 0.691 | 0.024 | 0.053 / 0.652 | 0.086 | 0.131 | 0.986 / 0.062 | 1.723 |
| 21 | 57 / 27.3 | 0.754 / 0.915 | 0.027 | 0.026 / 0.076 | 0.059 | 0.167 | 0.979 / 0.064 | 1.371 |

The best D/λ differs by head (head 0: D=1, λ=0.2; heads 14/21: D=16, λ=0.02).

## Reading the data

1. **Query-relative mass enrichment is real for 3/4 heads.** Head 21 puts
   75.4% of its attention mass in the top 32 resonant keys, versus 2.7% for a
   random subset and 2.6% mean / 7.6% max for random directions. Head 14 is
   similar but only at the level of the best random projection. Head 0 is
   strong on mass but has no order.
2. **The global KV geometry is not preserved.** Geodesic stress is 0.98–0.99
   and neighborhood Jaccard is 0.06–0.08 (near random). The top-PC phase is
   not an isometry of the KV manifold.
3. **The ordering/calibration is weak.** Kendall is -0.015 to 0.413. The
   isotonic 0.998 on head 14 is a heavy-tail artifact: with many near-zero
   weights, a flexible monotone fit can score high while the order is weak.
4. **The raw fixed-state error is high** (1.1–2.4). The phase is a coarse
   selector, not yet a calibrated attention weight.
5. **The KV manifold is not low-rank.** Effective rank at 90% is 40–59 and
   the participation ratio is 26–29. A fixed state needs D≈64+, and a global
   linear projection may be too weak.

## Interpretation

The strong form of the hypothesis — the top-PC phase is a global geometric
coordinate whose resonance is monotone with the KV manifold — is not
supported by this construction. The weaker form — resonance can select a
query-relative subset enriched in high-attention keys — has support, but it is
head-dependent and not calibrated.

This does not refute the geometric idea; it says the **coordinate
construction** matters. The top principal directions are global and linear.
The user's curvature intuition points to local/manifold coordinates, not global
PCA.

## Next experiments

1. **Diffusion-map / Laplacian coordinates** of the KV k-NN graph, then the
   Riemann phase on those intrinsic coordinates. This directly tests the
   curvature/geometry hypothesis.
2. **Geodesic landmark coordinates** — coordinate = geodesic distance to a
   small set of landmarks; cheap query embedding and geometric by
   construction.
3. **Multiple queries and held-out calibration** — use the last 32–64 query
   positions; fit a monotone resonance→attention map on a train split and
   measure the fixed-state error on held-out queries.
4. **D=32/64 and per-head scales** — the best D/λ varies; a wider signature
   may stabilize it.
5. **Hybrid top-k + exact tail** — if resonant keys capture 70–90% of the
   mass, the remaining tail is the compression target.

The decisive question for the next round: which geometric coordinate should
the phase be attached to — global PCA, diffusion/Laplacian, geodesic
landmarks, or a local curvature/connection computed from the Q/K metric?

## Reproduce

```sh
L=1024 LAYER=14 HEADS=0,7,14,21 DS=1,2,4,8,16 LAMS=0.02,0.05,0.1,0.2,0.5 \
  python3 scripts/resonance_probe.py
```

The script reads `/tmp/opencode/t2z_direct/hf_long_ref.json` for the token
stream and writes `/tmp/opencode/t2z_direct/resonance_probe.json`. The recorded
run is `baselines/v12.5.1/resonance_probe_1024.json`.
