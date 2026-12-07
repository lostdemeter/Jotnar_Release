# Freeze addendum — `qwen7b-cache-resid-v1.1`

Status: 2026-12-04. The lane is **unchanged** from `qwen7b-cache-resid-v1`
(commit `094baf6`): manual KV cache, fp16 matmuls, fp32 residual/norm, fp32
head, fp16 KV, greedy, no fallback.

This tag adds the completed stress campaign and the sample-output runner. It
does not change the numeric lane.

## Stress evidence added

| suite | result |
|---|---|
| p1–p8 × 128 | **8/8**, byte-identical reruns |
| 12 held-out × 128, batch / b=1 / reversed | **12/12 × 3** |
| 12 held-out, b=1…12 + 3 permutations | **12/12 every config** |
| 16 held-out × 128, batch / b=1 / reversed | **16/16 × 3** |
| 16 held-out, b=1…16 + 3 permutations | **16/16 every config** |
| 4 held-out × 256, batch / b=1 / reversed | **4/4 × 3** |
| 2 held-out × 512, batch / b=1 / reversed | **2/2 × 3** |
| teacher-forced, all suites | **0 wrong** |
| census at eps=0.005 | 0–1 uncertified, **0 wrong** |

At 512 tokens the v1 full-forward lane fails h12 at b=1 (step 443); the v2
cache lane passes at b=1, b=2, reversed, and all permutations.

## Speed (128 tokens, includes prefill)

| lane | tok/s |
|---|---:|
| v1 full-forward | 67 |
| v2 cache, b=8 | 362 |
| v2 cache, b=12 | 494 |
| v2 cache, b=16 | 620 |

## Sample output

`sample_text.py` prints the v2 text next to the f32 gold. On p1, p7, h05, h12
the output is token-for-token identical. p7 shows the old near-tie resolved:
“Nairobi is **located** in the central part…”.

## Tags

| tag | commit | meaning |
|---|---|---|
| `qwen7b-fp32-head-v1` | `d51918f` | full-forward fp32-head lane |
| `qwen7b-cache-resid-v1` | `094baf6` | cache + fp32 residual lane |
| **`qwen7b-cache-resid-v1.1`** | this commit | v2 plus stress + sample evidence |

## Not frozen

The prompt loop (`prompt_loop.py`) is a consumer of the lane, not part of it.
The exact T2 bridge remains the guaranteed reference.
