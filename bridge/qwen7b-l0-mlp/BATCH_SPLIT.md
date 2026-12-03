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

## Next

1. **Keep the MLP weights resident.** A persistent MLP service (or a pinned
   page cache) removes the ~1.9 s/layer I/O and should take a step from ~108 s
   toward ~60 s.
2. **B=8.** The same 35.6 GB is read per step; eight tokens instead of four
   halves the per-token I/O. Needs four more HF references.
3. **Batch the prefill** (439–556 s here).
4. **W2 runtime**: dependency-sealed job queue, watchdog, and the 7B service.

Gate for every item: every sequence still matches HF token-for-token.
