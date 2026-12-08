# Qwen2.5-1.5B — the global-invariant protocol on the real pair

Status: measurement (torch bf16, 144 prompts, all-token rows). Companion to
`GLOBAL_INVARIANT_BRIEF.md`. Reproduction of the brief's numbers, plus the
readout and a decision-frame control. Not a Jotnar certificate.

## Setup

`Qwen/Qwen2.5-1.5B` and `Qwen/Qwen2.5-1.5B-Instruct` (d=1536, 28 layers),
prompts from `llm/prompts/visits_128.json` (144 prompts; the filename is legacy).
Per layer `l`:
`D_l = OUT_l − RES_l`. Write frame `U_l(r)` = top-r eigenvectors of the write
covariance `S_l = E[D_lᵀ D_l]`; capture `= tr(Uᵀ S U)/tr(S)`.

## Depth sharing (fit 5 of L14–L19, test held-out)

| r | held-out capture | random |
|---:|---|---:|
| 64 | 0.14–0.25 (mean 0.205) | 0.042 |
| 128 | 0.20–0.29 (mean 0.254) | 0.083 |

Brief: 24–53 % (random 8 %). Reproduced at the low end — depth sharing is real
but weak.

## Checkpoint sharing (base → instruct)

| r | capture mean | L14–L19 mean | top-1 \|cos\| |
|---:|---:|---:|---:|
| 128 | 0.911 | 0.873 | 0.983 |

Brief: 88–94 %, top direction 0.993. Reproduced.

## Readout (project write, recompose OUT = RES + UUᵀD, next-token)

| frame | scope | r | top-1 | KL |
|---|---|---:|---:|---:|
| instruct | L14–L19 | 128 | **0.931** | 0.052 |
| base | L14–L19 | 128 | 0.882 | 0.106 |
| random | L14–L19 | 128 | 0.521 | 0.814 |
| full-rank | L14–L19 | 128 | 1.000 | 0.000 |
| instruct | all layers | 128 | 0.701 | 0.409 |

So at the claimed band the frame preserves top-1 at 93 % (random 52 %), and the
base frame transfers at 88 %; but projecting **every** layer drops to 0.70. The
frame is **layer-local**, not a global subspace.

## Weight-only frame (control)

The write `D = o_proj·a + down_proj·m` has image `col(o_proj) ∪ col(down_proj)`,
so a weight-only frame is the top-r eigenvectors of
`o_proj o_projᵀ + down_proj down_projᵀ` — no prompts, no sampling. On the same
L14–L19 readout it preserves top-1 at 0.75 (r=128; 0.688 at r=64), versus the
activation-SVD frame at 0.93 (0.882 at r=64); the random-frame control is
0.52–0.56 (0.521 on the main readout draw, 0.562 on a second draw; 0.542 at
r=64). The write subspace is input-dependent: the weights alone do not give it.

## Decision-frame control (does a readout-driven frame beat energy?)

Margin-gradient span (`∂(top1−top2)/∂OUT_l`), and sensitivity-per-write-energy
(generalized eigen `G v = λ S v`):

| r | energy | margin-gradient | sensitivity/energy | random |
|---:|---:|---:|---:|---:|
| 128 | **0.931** | 0.778 | 0.556 | 0.521 |

Neither beats the energy frame; the sensitivity frame is ≈ random. First-order
decision gradients preserve the margin only to first order; the projection
discards the write bulk and the nonlinear effect dominates.

## Whisper control (tiny.en)

On the Whisper residual the energy frame is *not* the decision: projecting the
write onto its top-r frame (even in-distribution) changes the encoder readout
`XA` by ~130 % (random ~140 %, full-rank ~1e-6). So "energy is the gauge"
holds for the Whisper residual but **not** for the Qwen write at L14–L19.

## What survives

- At the claimed band the energy write frame is real and decision-relevant
  (evidence against a pure distribution artifact / "no invariant").
- The residual failure is depth locality: held-out ~25 %, all-layer 0.70 →
  a layer-local section, not a global subspace.
- Caveats: 144 prompts, all-token rows, bf16, covariance frame; a
  measurement that reproduces the brief's magnitudes, not bit-identical.
