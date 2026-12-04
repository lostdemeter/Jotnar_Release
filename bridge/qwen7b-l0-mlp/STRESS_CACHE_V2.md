# Stress campaign — frozen cache lane v2

Status: 2026-12-03. Stress test of `qwen7b-cache-resid-v1` (commit `094baf6`):
manual KV cache, fp16 matmuls, fp32 residual/norm, fp32 head, fp16 KV, greedy,
no fallback. Gold is the f32 full-forward (CPU).

## Summary

| suite | result |
|---|---|
| p1–p8 × 128, b=8 | **8/8**, deterministic |
| 12 held-out × 128, batch / b=1 / reversed | **12/12 in all three** |
| 12 held-out, batch sweep b=1…12 | **12/12 every b** |
| 12 held-out, 3 permutations | **12/12 every permutation** |
| 16 held-out × 128, batch / b=1 / reversed | **16/16 in all three** |
| 16 held-out, batch sweep b=1…16 | **16/16 every b** |
| 16 held-out, 3 permutations | **16/16 every permutation** |
| 4 held-out × 256, batch / b=1 / reversed | **4/4 in all three** |
| 2 held-out × 512, batch / b=1 / reversed | **2/2 in all three** |
| teacher-forced, all suites | **0 wrong** |
| census at `eps=0.005` | 0–1 uncertified, **0 wrong** |
| peak VRAM | 17.5–18.1 GB |

The only uncertified token at `eps=0.005` is in the 512-token suite, and it is
correct. No fallback was used anywhere.

## Held-out stress

Prompts h01–h16 are disjoint from p1–p8 and cover facts, code, math, and lists.
The f32 gold was regenerated for the 16-prompt set (1860 s on CPU).

| set | batch | b=1 | reversed | teacher wrong | census 0.005 |
|---|---:|---:|---:|---:|---:|
| 12 × 128 | 12/12 | 12/12 | 12/12 | 0 | 0 / 0 |
| 16 × 128 | 16/16 | 16/16 | 16/16 | 0 | 0 / 0 |
| 4 × 256 | 4/4 | 4/4 | 4/4 | 0 | 0 / 0 |
| 2 × 512 | 2/2 | 2/2 | 2/2 | 0 | 1 / 0 |

## Batch/order invariance

The original p6:122 failure was batch-dependent, so this was swept explicitly.

| set | b=1 | b=2 | b=3 | b=4 | b=6 | b=8 | b=12 | b=16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 12 × 128 | 12/12 | 12/12 | 12/12 | 12/12 | 12/12 | 12/12 | 12/12 | — |
| 16 × 128 | 16/16 | 16/16 | 16/16 | 16/16 | 16/16 | 16/16 | 16/16 | 16/16 |
| 4 × 256 | 4/4 | 4/4 | 4/4 | 4/4 | — | — | — | — |
| 2 × 512 | 2/2 | 2/2 | — | — | — | — | — | — |

Three random prompt permutations pass at every set. The fp32 residual removed
the batch sensitivity that the fp16 residual had.

## The 512-token finding

At 512 tokens the **v1 full-forward lane fails at b=1**: h12 diverges at step
**443**. The same prompt passes at b=2 and reversed, and the b=2 teacher-forced
check is clean — so this is a long-horizon batch-invariance crack in the fp16
residual full-forward path.

The **v2 cache lane passes h12 at b=1, b=2, reversed, and all permutations**.
The fp32 residual is more robust at the long horizon than the fp16-residual
full-forward lane, even though v1 is the "slower, recompute" lane.

## Speed (b=8 unless noted, 128 tokens, includes prefill)

| lane / batch | tok/s |
|---|---:|
| frozen v1 full-forward | 67 |
| frozen v2 cache, b=8 | 362 |
| frozen v2 cache, b=12 (12 prompts) | 494 |
| frozen v2 cache, b=16 (16 prompts) | **620** |

Peak VRAM stays 17.5–18.1 GB, so b=16 fits. The earlier HF-native reference was
~442 tok/s on a different benchmark; the b=16 number is not a like-for-like
comparison, but it shows the lane scales with batch and is no longer the
bottleneck.

## Caveats

- Widest set is 16 held-out prompts; longest horizon is 512 tokens on only two
  prompts. This is a strong sample, not an exhaustive proof.
- Greedy, one model, batch ≤ 16.
- Gold is f32 full-forward, not exact T2, at these horizons.
- A larger set or a longer horizon could still find another batch-dependent
  near-tie. The v1 512 b=1 failure is evidence that the horizon matters.
- The guard is not used for correctness; the `eps=0.005` census is a monitor.

## Artifacts

- `stress_cache_batch.py` — batch/permutation sweep.
- `stress_cache_precision.py` — held-out / b=1 / reversed / teacher.
- `/tmp/opencode/jobs/stress/stress_cache_*_n*.json`
- `/tmp/opencode/jobs/stress/gold_n128_h16.json`,
  `gold_n512_h05h12.json`
- `/tmp/opencode/stress128_h16.log`, `/tmp/opencode/stress512.log`

## Next

1. A 32-prompt held-out set at 128 (breadth).
2. A 1024-token run on 2 prompts (horizon; ~3.5 h of CPU gold).
3. Wire v2 into the two-lane endpoint and re-measure end-to-end.
