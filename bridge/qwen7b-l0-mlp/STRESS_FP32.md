# Stress test — held-out prompts, batch/order invariance, 256 tokens

Status: 2026-12-03. Stress test of the **fp16 body + fp32 final logits** lane
against the f32 full-forward gold. This asks whether the 8-prompt / 128-token
result was luck, and whether the p7 sub-ulp tie was a one-off.

Short answer: **no and no.** On 12 held-out prompts the lane is 12/12 at
128 tokens; on 4 of them it is 4/4 at 256 tokens; it matches at b=1, at the
full batch, and with the batch order reversed. Three held-out tokens had a
f32 margin **below one fp16 ulp** and all three were resolved correctly.

## Setup

- Gold: HF **f32 full-forward** (CPU), greedy, the same reference protocol as
  the drift work.
- Lane: **fp16 body + fp32 `lm_head` final projection** (GPU). No fallback, no
  exact-T2 call.
- Prompts are **held out** from p1–p8 and have heterogeneous lengths. They are
  left-padded with `attention_mask` and explicit `position_ids`, so padding does
  not leak into the decision.
- Lanes per set: full batch, **b=1** (one prompt at a time), and full batch with
  the **prompt order reversed**.
- Teacher-forced margins are evaluated at the f32 gold prefix at every step —
  the sound view of the certificate.

## Results

### 12 held-out prompts × 128 tokens

| lane | match | peak |
|---|---|---:|
| full batch (b=12) | **12/12** | 17.87 GB |
| b=1, per prompt | **12/12** | — |
| batch order reversed | **12/12** | — |
| teacher-forced, 1536 decisions | **0 wrong, 0 wrong-certified** | — |

Lane times: 24–27 s for 128 steps at b=12 (~190–211 ms/step), 44 s for the
12 b=1 runs, 23 s reversed. A rerun produced **byte-identical tokens** for
b=12, reversed, and teacher-forced.

Margin census (teacher-forced, 1536 decisions):

| eps | uncertified | wrong among uncertified |
|---:|---:|---:|
| 0.005 | 0 | 0 |
| 0.01 | 0 | 0 |
| 0.02 | 5 | 0 |
| 0.05 | 14 | 0 |
| 0.1 | 31 | 0 |

### 4 held-out prompts × 256 tokens

Prompts h01 (Washington), h05 (Python lists), h10 (plurals), h12 (pride of
lions — the hard near-tie).

| lane | match | peak |
|---|---|---:|
| full batch (b=4) | **4/4** | 17.72 GB |
| b=1, per prompt | **4/4** | — |
| batch order reversed | **4/4** | — |
| teacher-forced, 1024 decisions | **0 wrong, 0 wrong-certified** | — |

Census: 0.005 → 0/0, 0.01 → 0/0, 0.02 → 3/0, 0.05 → 7/0, 0.1 → 21/0.

## The sub-ulp ties were real and were resolved

A token whose f32 top-2 margin is below one fp16 ulp near logit 20
(`0.015625`) collapses in the fp16 head. The held-out set produced four such
tokens naturally:

| token | f32 gold margin | fp32-head margin | batch | correct |
|---|---:|---:|---:|---|
| h12:20 | 0.005074 | 0.011116 | 12 | yes |
| h07:49 | 0.010153 | 0.017262 | 12 | yes |
| h01:78 | 0.013317 | 0.015638 | 12 | yes |
| h12:20 | 0.005070 | 0.018927 | 4 | yes |
| h01:78 | 0.013319 | 0.012035 | 4 | yes |

- h12:20 is **harder than p7:32** (`0.0051` vs `0.0098`) and the fp32 head
  still picks the gold token.
- The fp32-head margin itself moves with batch composition (`0.0111` at b=12
  vs `0.0189` at b=4), which confirms the **body** is batch-dependent. The
  **ordering** survives both, which is what the decision needs.
- Sub-ulp ties occurred at ~0.2% of tokens (3/1536 at 128 tokens, 2/1024 at
  256 tokens). They are rare but not one-off.

## What this supports

- **Held-out generalization:** the earlier 8/8 was not overfit to p1–p8.
- **Batch/order invariance:** the same tokens at b=1, full batch, and reversed
  order. The old p7 failure was an fp16 **head-output** quantization artifact,
  not an inherent batch effect; keeping the logits in fp32 removes it.
- **No fallback:** 12/12 and 4/4 without an exact-T2 call.
- **Longer horizon:** 256 tokens, still 0 wrong and 0 wrong-certified.

## What it does not prove

- Finite prompt set (12 held-out + 4 long), one model, greedy decoding, batch
  sizes up to 12, horizon up to 256.
- The f32 full-forward is the upstream reference here. The exact T2 lane is the
  guaranteed reference but was not run at 256 tokens (it is ~10 s/token).
- The fp16 **body** can still, in principle, flip a decision below its own
  error (~2e-3) that the fp32 head cannot recover. None occurred in this set.
  The margin guard remains the monitor; exact T2 remains the fallback of record
  if a flagged token must be resolved.
- Full-forward cost grows with the horizon (~190–211 ms/step at b=12×128,
  ~121 ms/step at b=4×256). The KV-cache path is faster but diverges by
  protocol — the f32 cache also flips p5 — so it needs its own reference.

## Artifacts

- `stress_fp32_head.py` — gold + three lane views + teacher-forced census.
- `/tmp/opencode/jobs/stress/stress_fp32_head_n128.json`, `..._run2.json`
- `/tmp/opencode/jobs/stress/stress_fp32_head_n256.json`
- `/tmp/opencode/jobs/stress/gold_n128.json`, `gold_n256.json`
- `/tmp/opencode/stress128.log`, `/tmp/opencode/stress256.log`
