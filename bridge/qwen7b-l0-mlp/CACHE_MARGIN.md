# Cache path — flips are margin-detectable

Status: 2026-12-03. Question: when the KV-cache lane diverges from the f32
full-forward gold, is the flip a **near-tie** that a top-2 margin guard would
flag, or a confident wrong token the guard cannot see?

Answer: **all cache flips are near-ties.** With the fp32 head, the only cache
flip in 1024 decisions has margin `0.0021`; with the fp16 head all cache flips
have margin `0.0`. At `eps=0.005`, every flip is flagged and
`wrong-certified = 0`. The cache-guard hybrid then reaches **8/8 at 277 tok/s**
with 2 fallbacks in 1024 tokens.

## Setup

- Manual incremental **KV cache**, fp16 body, two heads side by side:
  **fp32 final logits** (the frozen lane's head) and **fp16 final logits**.
- Teacher-forced cache: the cache is built from the **f32 gold prefix**, so the
  next-token decision is isolated from earlier divergence.
- Full-forward teacher margins at the same prefixes for comparison.
- Gold: HF f32 full-forward, p1–p8, 128 tokens.

## Free-running cache

| lane | match | first divergence |
|---|---|---:|
| cache + fp32 head | **7/8** | p6:122 |
| cache + fp16 head | 6/8 | p6:98, p7:32 |

The manual cache is much better than the earlier **HF `generate`** cache
(0/8 at 128). That path is not the lane tested here; see the f32 probe below.

## Teacher-forced cache (the sound view)

| lane | wrong | margins of the wrong tokens |
|---|---:|---|
| cache + fp32 head | **1** | p6:122 = **0.002100** |
| cache + fp16 head | 4 | p7:32, p7:94, p6:98, p6:122 = **0.0** |
| full + fp32 head | **0** | — |
| full + fp16 head | 3 | p7:32, p7:51, p7:94 = **0.0** |

The cache + fp32 flip is exactly p6:122: cache margin `0.0021`, full-forward
margin `0.0057`, full-forward picks the gold token ` delicious`. Its margin is
**below `eps=0.005`**, so the guard flags it.

Margin census (teacher-forced, 1024 decisions):

| eps | cache+fp32 uncertified / wrong | cache+fp16 uncertified / wrong |
|---:|---:|---:|
| 0.005 | 2 / **1** | 5 / **4** |
| 0.01 | 5 / **1** | 5 / **4** |
| 0.02 | 7 / **1** | 7 / **4** |
| 0.05 | 17 / **1** | 19 / **4** |
| 0.1 | 35 / **1** | 33 / **4** |

At every threshold, **no wrong token is certified** in either lane. The
`uncertified / wrong` pair means all wrong tokens are inside the uncertified
set; the extra uncertified tokens are correct near-ties (false positives).

## The flip is fp16 precision, not the cache protocol

`cache_f32_probe.py` runs the same prefixes through an **f32 CPU cache** and an
**f32 CPU full-forward**:

| token | f32 full margin | f32 cache margin | agree |
|---|---:|---:|---|
| p5:2 | 0.112556 | 0.112557 | **yes** |
| p6:122 | 0.007593 | 0.007587 | **yes** |
| p6:98 | 0.009466 | 0.009457 | **yes** |
| p7:32 | 0.009832 | 0.009859 | **yes** |

- The f32 cache matches full-forward to ~`1e-5`. **The cache protocol is
  faithful.**
- Therefore the fp16 cache flips are **precision**, not a cache-vs-full-forward
  algorithm difference.
- This also corrects the earlier note that "the f32 cache flips p5." The f32
  cache does **not** flip p5:2 here. That earlier flip came from the HF
  `generate` path, not from the cache math.

## The hybrid: cache-first + guard + full-forward fallback

`cache_guard_lane.py` runs the cache with the fp32 head; when the cache margin
is below `eps`, it recomputes that step with the frozen full-forward lane and
feeds the chosen token back into the cache.

| eps | match | fallbacks | tok/s (b=8) |
|---:|---|---:|---:|
| **0.005** | **8/8** | **2** (p7:51 false positive, p6:122 real) | **277** |
| 0.01 | 8/8 | 5 | 288 |
| 0.05 | 8/8 | 17 | 229 |

- `eps=0.005` fixes the one real cache flip and pays for one false positive.
- Reruns are byte-identical; `eps=0.005` is 3.7 s for 1024 tokens.
- The fallback is the **frozen full-forward lane**, so the corrected token has
  the frozen lane's fidelity.

## Speed context (b=8, 128-token horizon)

| lane | ms/token | tok/s | note |
|---|---:|---:|---|
| full-forward, fp32 head | ~16.6 | ~60–66 | frozen lane |
| **cache + fp32 head + guard eps=0.005** | **~3.6** | **~277** | 2 fallbacks / 1024 |
| cache + fp32 head, no guard | 3.5 | 284 | 7/8 |
| cache + fp16 head, no guard | 2.9 | 341 | 6/8 |
| HF native cache (earlier benchmark) | 2.26 | 442 | 64 tokens |

- The guard costs almost nothing at `eps=0.005`: 277 vs 284 tok/s.
- The hybrid is **~4.5× faster** than the frozen full-forward lane and about
  **63% of the earlier HF-native cache** throughput at this horizon.
- The fp16-head cache is faster (341 tok/s) but has 4 flips instead of 1; the
  guard catches them, but the fp32 head is the safer fast path.

## What this means

- The cache path is usable **with a guard**, not by itself. The flips are rare
  (1–4 per 1024) and always sub-`0.0021`.
- `eps=0.005` is the demo threshold: it catches every cache flip and flags only
  ~0.2% of tokens. The full-forward fallback then restores 8/8.
- The cache protocol itself is sound; the residual error is the fp16
  body/KV precision. Eliminating the fallback entirely would require a
  higher-precision body or KV cache, not a different cache algorithm.

## Caveats

- 8 prompts, 128 tokens, one model. This is a demonstration, not a frozen
  lane.
- The manual cache is **not** HF `generate`. The HF `generate` path had early
  flips (p5:2) that the manual cache and the f32 cache do not reproduce; do not
  use `generate` as the cache lane without its own audit.
- The fallback recomputes the whole batch at a flagged step. At 0.2% of steps
  this is cheap; at higher `eps` it grows.
- Exact T2 remains the guaranteed reference. The frozen lane is
  `qwen7b-fp32-head-v1`; this cache hybrid is a candidate on top of it.

## Artifacts

- `cache_margin_test.py`, `cache_f32_probe.py`, `cache_guard_lane.py`.
- `/tmp/opencode/jobs/cache/cache_margin128.json`
- `/tmp/opencode/jobs/cache/f32_probe.json`
- `/tmp/opencode/jobs/cache/cache_guard128.json`,
  `cache_guard128_eps005_run1.json`, `..._run2.json`
- `/tmp/opencode/cache128.log`
