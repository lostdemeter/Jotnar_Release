# Batched exact generation — attention per sequence + MLP batched

Status: 2026-12-03. W1 item 2 is implemented and gated. **4/4 prompts, 8/8
tokens each, exact text.** The MLP (87.4% of layer weights) is loaded/unpacked
once for a batch of four; attention (12.6%) runs per sequence.

## Why this split

The packed cache is exact but single-token decode is ~3.6 s/layer. The MLP is
203.69M of the 233.05M layer params. Splitting lets the dominant weight load be
amortized over the batch without needing a 3-D batched attention kernel.

## One-layer equivalence (first gate)

T=5 decode inputs, four copies of the same row:

| run | time |
|---|---:|
| full layer (`kv_dec5`) | 3.76 s |
| attention-only | 0.54 s |
| batched MLP, B=4 | 1.69 s |
| split (4× attention + 1 MLP) | 3.85 s |

Every OUT row and every KV output matched the full layer at `max_abs = 0.0`
(`SPLIT_EXACT True`). So the split is bit-identical, not an approximation.

## Full four-prompt gate

`python3 bridge/qwen7b-l0-mlp/kv_generate_batch.py --n 8 --prompts p1,p2,p3,p4`

| prompt | 8 tokens | match |
|---|---|---|
| p1 | `12095,13,1084,374,279,1429,94451,3283` | ✓ |
| p2 | `32671,563,624,52854,16032,198,28867,13334` | ✓ |
| p3 | `21718,13,1084,374,1083,279,7772,3283` | ✓ |
| p4 | `9255,13,576,14002,315,4937,374,6301` | ✓ |

Sealed: `/tmp/opencode/jobs/batch_attn_mlp/manifest.json`
`state=done, verdict=pass, elapsed_s=1495.8`.

## Throughput

| | total | per token |
|---|---:|---:|
| prefill 4 prompts | 439.0 s | — |
| 7 decode steps | 1056.9 s | 37.7 s (decode only, 28 seq-tokens) |
| **whole batch** | **1495.8 s** | **46.7 s** (32 tokens) |
| single-sequence packed (p1–p4) | ~3520 s | ~110 s |

That is **~2.35× end-to-end** and **~3× on decode-only** at B=4, with the same
exact tokens. The advantage grows with batch size because the MLP load is fixed.

Decode step time grows with the KV length:

```
T=5  127.6 s   T=8  134.2 s   T=11 210.1 s
T=6  134.4 s   T=9  151.8 s
T=7  131.8 s   T=10 167.0 s
```

The MLP batch is fixed; the growth is attention `Q·K`/`P·V` over the growing
cache. That is the next target.

## Artifacts

- `bridge/qwen7b-l0-mlp/make_split_lists.py` — generates the listings
- `demos/qwen2-7b/attn-layer-t{5..11}.asm` — attention-only, T=5..11
- `demos/qwen2-7b/mlp-batch-b4.asm` — batched MLP, B=4
- `bridge/qwen7b-l0-mlp/split_layer_test.py` — one-layer exactness gate
- `bridge/qwen7b-l0-mlp/kv_generate_batch.py` — full batch driver

## Batched head

`head-batch-b4.asm`: one `[4,H] × [H,V]` head load per step instead of four.
Full gate 4/4. Decode dropped from 1056.9 s to **965.8 s**.

## Batched attention (`BATCH_MATMUL`)

`attn-bmm-t{T}-b4.asm`: one batched attention for the whole batch. The PV
product is computed as `V[B,DH,T] × Pᵀ[B,T,1] → [B,DH,1]`, so no 3-D transpose
is needed. BQ/BK/BV come from a small exact `[B,d]` bias cache built from the
first row of the tiled layer cache.

- One-layer equivalence: batched RES/N2/KV equal four per-sequence runs at
  **`max_abs = 0.0`**; the batched attention + MLP OUT equals the full layer at
  `max_abs = 0.0`.
- Kernel time: **0.27 s** vs **2.32 s** for four per-sequence attention runs
  (~8.6×).
- Full gate: **4/4 pass**.
- Decode: **879.1 s** vs 889.8 s for four parallel per-sequence attention
  binaries, vs 965.8 s sequential head-batched.

## The new bottleneck (one-step trace)

```
step 108.1 s = attention 6.7 s + MLP ~98 s + head 3.8 s
per-layer MLP: L00 1.57 s (warm), L01–L27 3.3–4.1 s
```

Attention is no longer the bottleneck. The 35.6 GB MLP weight set (87.4% of the
layer weights) is not staying resident in page cache; the later layers re-read
it from disk. That is the ~1.9 s/layer gap between the warm L00 and the rest.

## RAM-resident MLP (`--ram-mlp`)

The 28 layers' packed MLP planes (35.6 GB) are loaded into process memory and
one layer (1.27 GB) at a time is streamed into a single
`/dev/shm/qwen_mlp/current` directory for the existing MLP binary.

- Full gate: **4/4 pass**.
- Decode: **879.1 s → 544.4 s**; per token **31.4 s → 19.4 s** (excluding the
  one-time load).
- With the load (113.6 s): **658.0 s for 32 tokens ≈ 20.6 s/token**.
- Per-layer MLP: **3.5 s → 1.9 s**.
- Memory: ~37 GB Python + ~2 GB MLP child + 1.27 GB tmpfs; fits 61 GB.
- Cost: the 35.6 GB resident set evicts the attention/head page cache, so
  attention goes 0.24 → 0.55 s and the head 3.8 → ~4 s (occasionally ~10 s).
  The net is still a 1.6× decode win.

The first attempt OOM-killed Python: it created a new tmpfs directory per
layer, so `/dev/shm` accumulated 20 GB on top of 37 GB anon. One overwritten
`current` directory fixes it.

## Attention/head tmpfs (`--tmpfs-attn`)

Preloading the attention weights (5.2 GB) and the head (3.4 GB) into `/dev/shm`
recovers the eviction penalty. Full gate **4/4 pass**.

| | RAM-MLP only | + tmpfs attention/head |
|---|---:|---:|
| attention / layer | 0.55 s | **0.21–0.27 s** |
| head / step | 3.8–10 s | **3.9 s** |
| decode | 544.4 s | **482.6 s** |
| per token | 19.4 s | **17.2 s** |

One-time load: 17.6 s (tmpfs) + 70.0 s (MLP RAM). Including both, **570.2 s
for 32 tokens ≈ 17.8 s/token**. Memory: ~35.6 GB MLP anon + ~9.7 GB tmpfs +
~2 GB MLP child; fits 61 GB.

## B=8

Eight slots, p1–p4 duplicated (only four HF references exist). Full gate
**8/8 slots match**. Step ~77 s; seven steps **539.7 s for 56 decode tokens =
9.64 s/token**; with the 86.8 s load, **626.5 s for 64 tokens ≈ 9.79 s/token**.
That is **1.8× better per token than B=4** (17.2 s). Per-layer: MLP ~2.4 s,
attention ~0.29 s, head ~4.6 s.

The duplicate-slot gate proved the mechanics; it is not a diversity gate.

## B=8 unique prompts (full-forward reference)

p5–p8 (Norway, Peru, Kenya, Egypt) are new 5-token prompts with HF f32
references. Full gate **8/8 unique prompts pass**.

The reference protocol matters:
- p5's third token is a near-tie. HF f32 **full forward** (`use_cache=False`)
  puts `" of"` (315) at 15.0567 and `" that"` (429) at 14.9442; the exact lane
  chooses `" of"`.
- HF `generate` (KV-cache path) chooses `" that"`, so the cached reference
  differs on p5 only. p1–p4 and p6–p8 agree under both paths.
- The exact lane is faithful to the **full-sequence forward**, not to the
  cached `generate` path. Use the full-forward reference (or report both) for
  the stability gate.

## Split prefill

`prefill-attn-t5.asm` (attention only; outputs RES/N2/K/V) plus `mlp-batch-b40`
(40 rows = 8 prompts × 5 tokens). One-layer equivalence: full 4.50 s vs
attention 0.58 s + MLP 1.64 s; OUT and all K/V `max_abs = 0.0`.

Eight-prompt prefill: **262.8 s** (vs ~1.2 ks per-prompt); with the first-token
heads, 309.1 s. Full B=8 unique gate: **8/8 pass** under the full-forward
reference.

| | |
|---|---:|
| prefill + heads | 309.1 s |
| tmpfs + MLP load | 3.3 + 77.5 s |
| decode (56 tokens) | 537.3 s = **9.59 s/token** |
| total (64 tokens) | **927.1 s ≈ 14.5 s/token** |

The prefill is no longer the largest cost; the decode/residency is.

## Persistent service

`qwen_service.py` loads the MLP/attention/head weights once (74 s MLP RAM +
25 s tmpfs), prints `READY`, then serves JSON-line jobs. Each job calls
`run_batch`; per-prompt prefill states are cached in
`/tmp/opencode/batch_prefill`, so repeated prompts skip the ~263 s prefill.
Progress goes to stderr; stdout carries only `READY`/JSON/`STOP`.

Test: two jobs, p1–p8, n=2:

| job | elapsed | verdict |
|---|---:|---|
| j1 | 77.8 s | pass |
| j2 | 76.6 s | pass |

Startup 98 s once, no reload between jobs. For an n=8 job with cached prompts:
~537 s decode; a new prompt set adds ~263 s prefill. This is the worker the W2
queue/supervisor will drive.

## Next

1. **W2 runtime** (dependency-sealed queue, watchdog, service endpoint).
2. Longer horizons; the per-token cost is now dominated by the decode.

Gate for every item: every sequence matches the HF f32 full-forward reference.
