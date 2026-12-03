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

## Next

1. **Batch the head.** 545M params loaded per sequence per step; `[4,H]×[H,V]`
   is two more lines in a batched head listing.
2. **Batch attention** with `BATCH_MATMUL` (implemented in the emitter; the MCP
   `explain` registry is stale). This removes the 4× attention weight load and
   the T-growth penalty.
3. **B=8** with eight HF references; expected per-token cost to fall further.
4. **Batch the prefill** (439 s here) or persist the weight cache across steps.

Gate for every item: every sequence still matches HF token-for-token.
