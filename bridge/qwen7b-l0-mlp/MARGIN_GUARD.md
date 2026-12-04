# Margin guard and the no-fallback fp32 head

Status: 2026-12-03. Two questions:

1. Can a per-token **top-2 margin guard** certify the fp16 lane without a
   fallback?
2. If not, what is the cheapest change that makes the fast lane nail every
   token on the 128-token gate?

Short answer: the guard is a sound **detector**, but not a fixer — once a
flagged token is emitted, the rest of the trajectory is confidently off-gold.
The fix is one line of precision: **keep the final logits in fp32**. With an
fp16 body + fp32 head, the 8-prompt, 128-token gate is **128/128 correct** with
no fallback.

## 1. The guard, run honestly

`margin_guard.py` defines a token as certified when the fast lane's top-2 logit
margin is `>= eps`, with `eps = 0.05` declared before the run. It never changes
the token. 8 prompts × 128 tokens = 1024 decisions.

| view | certified | uncertified | wrong | **wrong & certified** |
|---|---:|---:|---:|---:|
| teacher-forced at the f32 gold prefix | 1004 | 20 | 3 | **0** |
| free-running on the fast lane's own prefix | 1006 | 18 | 96 | **94** |

- **Teacher-forced is the sound view.** The 3 wrong tokens are p7 at steps
  32/51/94; every one is uncertified. **No certified token is wrong.**
- **Free-running exposes the limit.** p7:32 is flagged (margin `0.0`, uncertified)
  but emitted anyway. After that the lane is on its own prefix, and 94 of the
  next tokens are *confidently* wrong (margins 0.2–2.2). A local margin cannot
  detect a global trajectory divergence.
- Every flagged token in the teacher view was a **real near-tie**: p7:32/51/94
  all had fp16 margin exactly `0.0`.

So the guard alone does **not** nail it every time. It tells you which token to
distrust; without a correction, distrusting it is not enough.

### The cause: an fp16 sub-ulp tie, not drift

At p7:32 the f32 gold margin is `0.0098` logits, which is **smaller than one
fp16 ulp** near logit 20 (`0.015625`). The fast lane rounds the two candidates
to the same fp16 value:

| run | top-1 | top-2 | margin | argmax |
|---|---|---|---:|---|
| fp16, batch **1 or 2** | 7407 ` located` (20.359375) | 279 ` the` (20.343750) | 0.015625 | ` located` |
| fp16, batch **8** | 7407 ` located` (20.343750) | 279 ` the` (20.343750) | **0.0** | **279 ` the`** |
| fp32 head, batch 8 | 7407 ` located` (20.346014) | 279 ` the` (20.338133) | 0.007881 | ` located` |

The fp16 lane is therefore **not batch-invariant** at sub-ulp ties: the same
weights and the same 37-token prefix choose differently at b=1 and b=8. That is
not accumulated drift; it is the logits being re-quantized to fp16 with less
resolution than the decision requires.

## 2. The no-fallback fix: fp32 final logits

`fp32_head_lane.py` keeps the fp16 body and the 15 GB checkpoint, and computes
only the final projection in fp32 (`h.float() @ lm_head.float().T`), so the
decision is not rounded back to fp16.

| metric | result |
|---|---|
| token match, p1–p8, 128 tokens | **8/8, 128/128 tokens, 0 wrong** |
| determinism | rerun produced byte-identical tokens |
| smallest top-2 margin | `0.002935` (p7:94); all decisions resolved |
| wrong tokens at eps 0.005–0.1 | **0 at every threshold** |
| peak VRAM | **18.64 GB** (fp16 body ~15.3 + fp32 head 2.18 + activations) |
| step time, b=8, 128-token horizon | 132.2–132.6 ms/step (full-forward) |

The p7:32 margin moves from `0.0` (fp16) to `0.007881` (fp32 head), preserving
the f32 gold ordering and 81% of the f32 margin (`0.0098`).

Guard statistics with the fp32 head (same 1024 decisions):

| eps | uncertified | wrong among uncertified |
|---:|---:|---:|
| 0.005 | 1 (0.1%) | 0 |
| 0.01 | 6 (0.6%) | 0 |
| 0.02 | 8 (0.8%) | 0 |
| 0.05 | 16 (1.6%) | 0 |

## 3. What this does and does not prove

- **Does:** on this 8-prompt × 128-token set, an fp16 body with an fp32 head
  matches the f32 full-forward gold token-for-token, with no fallback and no
  exact-T2 call. The prior p7 failure was logit re-quantization, and removing
  it removes the failure.
- **Does not:** prove the fp16 body itself is universally faithful. A body-level
  rounding could still flip a decision whose margin is below the fp16 body's
  own error (~2e-3). The 128-token set did not produce one; a larger set might.
- **Cost:** the tested lane is full-forward, so its per-step cost grows with the
  horizon (132 ms/step at 128 tokens). The KV-cache path is ~7× cheaper per
  token but diverges by protocol (the f32 cache also flips p5), so it needs its
  own reference. The fp32 head does not fix cache-vs-full-forward differences.
- The exact T2 lane remains the reference and the only fallback that resolves a
  flagged token by construction.

## 4. Recommendation

- **Default lane:** fp16 body + **fp32 final logits**, full-forward protocol.
  It is the cheap, no-fallback lever and passes the 128-token gate.
- **Guard:** keep `margin_guard.py` as a monitor/certificate, not as a fixer.
  Report `wrong & certified` only in the **teacher-forced** view; the
  free-running view will always look sound locally after a divergence.
- **Fallback (optional, exact T2):** only when a flagged token must be resolved
  and the fp32 head is not enough. p7:32 is already resolved by the fp32 head,
  so the demonstration no longer needs the exact call.
- **Next gate:** the fp32-head lane has since been stress-tested on 12 held-out
  prompts × 128 tokens and 4 prompts × 256 tokens, at b=1 / full batch /
  reversed order, with 0 wrong and 0 wrong-certified. See `STRESS_FP32.md`.
  Remaining: measure the cache path with an fp32 head to see whether its
  protocol flips are margin-detectable.

## Artifacts

- `margin_guard.py` — top-2 margin detector (teacher-forced + free-running).
- `fp32_head_lane.py` — fp16 body + fp32 head, free-running, gated on the f32 gold.
- `/tmp/opencode/jobs/guard/guard128.json`
- `/tmp/opencode/jobs/guard/fp32_head128.json`, `fp32_head128_run2.json`
- `/tmp/opencode/jobs/drift/drift128.json` (f32 gold)
- `/tmp/opencode/jobs/audit/p7_prefix37.json` (exact T2 at p7:32)
