# 32-token drift — f32 gold vs the fp16 lanes

Status: 2026-12-03. The question: does the 10-bit (fp16) lane accumulate error
over a longer horizon, and is a high-precision correction needed?

## Setup

- Gold: HF **f32 full-sequence forward** (`use_cache=False`), CPU, 32 greedy
  steps, batch p1–p8. Runtime 153.1 s for the gold.
- Lanes: fp16 **cache** (`generate`) and fp16 **full-forward** (the fast lane's
  protocol), GPU.
- Whole harness: 173.2 s including the f32 load; peak VRAM 15.41 GB
  (`/tmp/opencode/jobs/drift/drift32.json`).

## Token match

| lane | match | first divergence |
|---|---|---|
| fp16 full-forward | **8/8** | none |
| fp16 cache | **3/8** | p1:13, p3:10, p5:2, p6:10, p7:17 |

## Teacher-forced logit drift

fp16 evaluated at the **f32 gold prefix** at every step:

- mean relative logit error 8.1e-4 at step 0, then 1.3–3.2e-3 through step 31;
- max 8.5e-3;
- **argmax 8/8 at every one of the 32 steps**;
- no growth with horizon. The error is stationary, not accumulating.

## Per-layer hidden-state drift (final gold prefix, max relative)

| layer | max rel |
|---:|---:|
| 0 (embedding) | 5.0e-8 |
| 1 | 3.5e-3 |
| 12 | 2.0e-3 |
| 24 | 2.7e-3 |
| 25 | 3.0e-3 |
| 26 | 3.5e-3 |
| 27 | 3.7e-3 |
| 28 | 4.75e-3 |

Bounded; the only visible growth is in the funnel (25–28), which is also where
the readout is most dose-sensitive.

## Reading

- The **fp16 full-forward does not accumulate a growing error** over 32 tokens.
  It matches the f32 gold 8/8, and its teacher-forced drift is flat.
- The **cache path is the weak one**. Its divergences are near-tie decisions,
  not horizon drift: the cache takes a different numerical path (incremental
  attention) and flips at near-ties. This is the same p5-style effect seen
  earlier.
- The exact T2 `m=30` lane is the **reference**, not a requirement for this
  horizon. The 15 GB fp16 full-forward is already reference-stable on the
  32-token set.

## The hybrid worth building

The data says the useful correction is **decision-level, not layer-level**:

- **cache-first + near-tie fallback**: run the fast cache path; when the top-2
  logit margin is below a pre-registered threshold, recompute that token with
  the full-forward (or with the exact T2 lane for an audit).
- Cost: only the near-tie tokens; the cache is ~1.5× faster than full-forward
  (2.26 vs 3.34 ms/token).
- Gate: token match vs the f32/exact reference over the horizon; the threshold
  is declared before the run, not fitted.

This targets the actual failure mode (near-tie decisions) instead of spending
30-bit precision on every layer.

## Next

1. Extend to 64/128 tokens and more prompts; find the horizon where the
   full-forward itself first flips.
2. A 32-token **exact T2 audit** on 1–2 prompts (the exact lane is slow) to
   confirm the exact lane's 32-token fidelity to f32; the f32 gold is the
   upstream reference, and the exact T2 matches it on 8.
3. Prototype the near-tie fallback and gate it on the same reference.

Artifacts: `drift_bench.py`, `/tmp/opencode/jobs/drift/drift32.json`.
