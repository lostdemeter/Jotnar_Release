# Decision-ordered SVD vs variance-ordered SVD — layer 12, r=1024

Status: 2026-12-03. Experiment run; manifest sealed. Verdict: **fail** (the
decision-ordered lane is not admitted; the ordered hypothesis is not supported
at this layer and rank).

The exact T2 contract and the u16 cache state were not touched. The reference
here is the unmodified fp16 HF model, which is the same reference the handoff
specifies.

## What ran

`bridge/qwen7b-l0-mlp/decision_ordered.py`, layer 12, rank 1024:

1. Calibration corpus reproduced from `big_corpus_capture.py` (same order and
   seed): 483 sequences, 7087 tokens, p1–p4 excluded. Captured matrix inputs
   `X` and output gradients `g_out = d(sum of exact argmax logits)/d(output)`
   for `q, o, gate, up, down`, in one forward/backward pass per sequence.
2. Full SVD of each actual fp16 model weight. Both selectors use the same
   `U,S,V`; only the ordering differs.
3. Scored terms two ways:
   - **abs (the handoff formula, primary):**
     `S_i * mean_n(|g_out·U_i| * |X·V_i|)`
   - **signed (secondary control, cancellation-aware):**
     `S_i * |mean_n((g_out·U_i)(X·V_i))|`
4. Kept top-1024, reconstructed `W_r`, installed all five layer-12 matrices,
   and gated on p1–p4: last-position logits vs exact fp16 plus 8-token greedy
   generation vs `/tmp/opencode/hf_greedy_{p}.json`.
5. Calibration sizes 2048 (uniform row subset, seed 20261203) and all 7087.

Reference sanity: the unmodified fp16 model matches HF f32 **4/4** prompts
token-for-token over 8 tokens.

## Selection data

`E` = Frobenius energy captured by the kept 1024 terms; `werr` = relative
weight reconstruction error. `promoted` = number of kept terms whose variance
rank is below r (i.e. terms the variance order discards).

| criterion | q E/werr | o | gate | up | down | promoted (q,o,g,u,d) |
|---|---|---|---|---|---|---|
| variance_r1024 | 0.812/0.433 | 0.800/0.447 | 0.527/0.688 | 0.483/0.719 | 0.502/0.705 | — |
| decision_abs_c7087_r1024 | 0.804/0.443 | 0.789/0.459 | 0.516/0.696 | 0.472/0.727 | 0.498/0.709 | 80,94,100,117,82 |
| decision_signed_c7087_r1024 | 0.600/0.633 | 0.544/0.675 | 0.376/0.790 | 0.343/0.810 | 0.353/0.804 | 423,473,571,597,589 |
| decision_abs_c2048_r1024 | 0.803/0.443 | 0.789/0.459 | 0.516/0.696 | 0.470/0.728 | 0.497/0.709 | 84,95,108,135,91 |
| decision_signed_c2048_r1024 | 0.601/0.632 | 0.554/0.668 | 0.377/0.789 | 0.347/0.808 | 0.358/0.802 | 412,470,559,580,566 |

The abs score reorders a minority of terms (8–13% promoted); the signed score
reorders aggressively (41–58% promoted) and overlaps the abs selection only
46–62%.

## Generation gate (8 tokens, greedy, vs HF f32)

Cell = logits relative error / first divergent token (or `pass`).

| criterion | p1 | p2 | p3 | p4 | prompts passed |
|---|---|---|---|---|---|
| variance_r1024 | 0.198/0 | 0.063/**pass** | 0.069/2 | 0.075/2 | **1/4** |
| decision_abs_c7087_r1024 | 0.227/0 | 0.075/1 | 0.072/0 | 0.086/2 | **0/4** |
| decision_signed_c7087_r1024 | 0.197/0 | 0.116/**pass** | 0.078/0 | 0.227/2 | **1/4** |
| decision_abs_c2048_r1024 | 0.243/0 | 0.067/1 | 0.070/0 | 0.100/2 | **0/4** |
| decision_signed_c2048_r1024 | 0.145/0 | 0.082/**pass** | 0.056/4 | 0.230/5 | **1/4** |

## Result

- The **specified abs decision score is worse than variance on the gate**:
  0/4 prompts pass, versus variance's 1/4 (p2). It also loses p2 at token 1 and
  p3 at token 0, where variance reaches tokens 2 and 2.
- The **signed control does not beat variance on admission**: it also passes
  only p2. It improves some prefixes (c2048: p3 diverges at token 4 vs 2; p4 at
  token 5 vs 2; p1 logits rel 0.145 vs 0.198) but degrades p4's logits badly
  (0.230 vs 0.075) and costs much more weight error (0.63–0.81 vs 0.43–0.72).
- Neither decision ordering preserves the tokens at a lower rank than variance.
  At this layer and rank, ordering by decision effect does not rescue the
  truncation.

## Correction to the prior variance baseline

The handoff's "variance SVD r=1024 fails all four" came from
`ordered_compare.py`, which used `torch.svd_lowrank(q=r+8, niter=4)`. The exact
full-SVD truncation used here has slightly lower weight error and **passes p2**:

| matrix | prior lowrank werr | exact werr |
|---|---|---|
| q | 0.4373 | 0.4330 |
| o | 0.4517 | 0.4470 |
| gate | 0.6960 | 0.6875 |
| up | 0.7285 | 0.7187 |
| down | 0.7146 | 0.7054 |

So the fair variance baseline at r=1024 is 1/4, not 0/4. The decision-ordered
lanes still do not exceed it.

## Verdict and limits

Sealed manifest: `state=done`, `verdict=fail` (decision lane does not pass the
held-out generation gate).

This is one layer, one rank. It does not by itself rule out an ordering benefit
at a rank where the variance baseline sits exactly on the admission boundary
(e.g. r=2048 for a single layer), but at the tested rank the specified score
does not help and the cancellation-aware control does not admit either. Per the
project rule, no energy rank and no ordered rank is promoted to a format
decision. The exact lane, or the conventional bf16 lane (~15 GB), remains the
stable answer; exact batching lowers time, not memory.

## Artifacts

- Script: `bridge/qwen7b-l0-mlp/decision_ordered.py`
- Sealed manifest: `/tmp/opencode/jobs/decision_ordered/manifest.json`
  (copy: `bridge/qwen7b-l0-mlp/decision_ordered_manifest.json`)
- Selection indices: `/tmp/opencode/jobs/decision_ordered/selections.npz`
- Run log: `/tmp/opencode/jobs/decision_ordered/run.log`
- Primary abs-only run preserved: `/tmp/opencode/jobs/decision_ordered/abs_only/`
- Prior lowrank comparison: `/tmp/opencode/ordered_l12_r1024.json`
- HF reference: `/tmp/opencode/hf_greedy_{p1,p2,p3,p4}.json`
