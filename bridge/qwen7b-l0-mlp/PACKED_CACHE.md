# Packed exact cache — result and next step

Status: 2026-12-03. W1 item 1 (lossless packed cache) implemented and gated on
the pre-norm chain and p1. Result: **exact, 42 GB (from 53 GB), but slower on
single-token decode.** The packed cache is a memory win, not a latency win; the
latency lever is batching.

## What changed

- `src/codegen/mod.rs::input_load` now detects, per plane:
  - `s`/`z`: a raw `cnt`-byte file or a packed `ceil(cnt/8)`-byte file; packed
    expands through a byte→8-value lookup table + `memcpy`.
  - `e`: u16 or legacy int32, disambiguated by the `m` plane size (always
    int32), so a shared tiled cache can serve a smaller consumer shape.
  - A larger (tiled) file is read as its first `cnt` elements, preserving the
    old shared-cache behavior for decode's `[1,d]` biases.
- `bridge/qwen7b-l0-mlp/pack_cache_sz.py` bit-packs `s`/`z` in place
  (lossless; `s` = sign bit, `z` = zero bit), with round-trip verification and
  `pack`/`unpack`/`verify` modes.
- `bridge/qwen7b-l0-mlp/run_layer_once.py` is a one-layer regression harness.
- `kv_generate_n.py` gained `--trace` for per-layer timing.

The argv layout, the listing, the T2 contract, and the output planes are
unchanged. The cache key (sha256 of the listing + m_bits) is unchanged because
only the on-disk `s`/`z` encoding changed.

## Cache size

| form | bytes/param | cache |
|---|---:|---:|
| T2 int32 (reference) | 10 | ~61 GB |
| T2 u16 (previous) | 8 | 53 GB |
| T2 u16 + packed s/z | 6.25 | **42 GB** |

42 GB is below the ~49 GB page-cache ceiling, so the weight cache can stay
resident across tokens.

## Exactness gates

| gate | result |
|---|---|
| 28-layer chain, p1 | `final_sha=e8fd42b6a45a`, `pre_norm_rel=1.762e-03` (unchanged) |
| layer-0 raw vs packed | same `sha256=891012317599f17df6f1a67696a1c754c94dd49b7ad0e3cb799c8dd1788a9831` |
| p1, 8 greedy tokens | **8/8 match HF**, ` Paris. It is the most populous city` |
| p2, 8 greedy tokens | **8/8 match HF**, ` ________.\nTokyo\nOsaka` |
| p3, 8 greedy tokens | **8/8 match HF**, ` Rome. It is also the largest city` |
| p4, 8 greedy tokens | **8/8 match HF**, ` cold. The opposite of fast is slow` |
| old binary on packed cache | rc=2 (rejects it, as expected) |

**The packed cache is exact on the full four-prompt stability set (4/4).**

The layer-0 check also showed the new loader is *more* robust than the old one:
it reads an int32 `X.e` correctly, where the old binary assumed u16.

## Speed (p1, 8 tokens)

| | prefill 5 | decode / token | 8-token total |
|---|---:|---:|---:|
| int32 (handoff) | ~70–77 s | ~62 s | ~504–524 s |
| u16 (handoff) | — | 64–94 s | — |
| **packed (measured)** | **84–150 s** | **70–168 s** (median ~117 s) | **630–1067 s** |

Per-prompt totals: p1 ~937 s, p2 ~1067 s, p3 ~886 s, p4 ~630 s. p4 is the best
case and nearly reaches the int32 range; p2 is the worst. The spread is
consistent with fixed per-layer load/unpack plus machine noise, not with
weight I/O (the cache is 42 GB and resident).

Per-layer decode trace: ~3.5–4.0 s/layer; prefill is ~2.1 s/layer for 5 tokens.
The packed cache loses on single-token latency because the per-layer cost is
dominated by the fixed load/unpack/widen and the small-S MATMUL overhead, not
by the 42 GB I/O. Fitting the page cache did not repay the bit-unpack and
u16→int32 widening.

## Consequence

- **Do not claim the packed cache as a speed win.** It is a lossless memory
  reduction (53 → 42 GB) that keeps the exact chain hash and the p1 gate.
- The fast single-token lane remains the int32 cache (~62 s/token) or the
  fp16/bf16 GPU lane for interactive work.
- The packed cache is the right substrate for **batching**, where the per-layer
  load/unpack is paid once for N sequences. The prefill trace (~0.42 s/token/
  layer at S=5 vs ~3.6 s at S=1) shows the lever is real.

## Next: batched decode (W1 item 2) — implemented

**Done:** `BATCH_SPLIT.md`. Attention per sequence + MLP batched at B=4 is
bit-exact on one layer and passes the full 4/4 prompt gate. Whole-batch time
1495.8 s vs ~3520 s for four single-sequence runs (~2.35× end-to-end, ~3× on
decode only). The remaining levers are batched attention, a batched head, and
B=8.

The original design notes follow.

Two viable layouts:

1. **Full batched decode with `BATCH_MATMUL`.** The nonfpu emitter implements
   it (`nf_t2_matmul2`, `src/codegen/nonfpu.rs:1352`); the MCP `explain` result
   saying "no pattern" is stale. Batch-major KV `[B*DH, T]`, `RESHAPE3` to
   `[B,DH,T]`, `TRANSPOSE`+`RESHAPE2` for the new KV column, tiled biases
   `[B,H]`. This batches attention (12.6% of weights) and MLP (87.4%) together.
2. **Attention/MLP split.** Run attention per sequence (small weights) and the
   MLP batched across N (`[B,H] × [H,INTER]`). This amortizes the 87.4% of the
   weights with only 2-D matmuls, and is the lower-risk first step.

Target: with B=8, approach the prefill per-token cost (~0.4 s/token/layer)
instead of the decode cost (~3.6 s), i.e. a multi-fold throughput gain while
each sequence still passes the 8/8 HF gate.

**Gate for batch:** every sequence in the batch must match HF token-for-token;
then measure tokens/s and peak RSS.

## Reproduce

```
# pack (idempotent; verifies round-trip)
python3 bridge/qwen7b-l0-mlp/pack_cache_sz.py --root /tmp/opencode/qwen_cache --mode pack
python3 bridge/qwen7b-l0-mlp/pack_cache_sz.py --root /tmp/opencode/qwen_cache --mode verify

# one-layer regression
python3 bridge/qwen7b-l0-mlp/run_layer_once.py \
  --exe /tmp/opencode/build_qwen_l0/qwen_l0_t2 \
  --cache /tmp/opencode/qwen_cache/layer0 \
  --planes /tmp/opencode/layer0_test_planes

# chain + p1 gate
python3 bridge/qwen7b-l0-mlp/chain_job.py
python3 bridge/qwen7b-l0-mlp/kv_generate_n.py --prompt p1 --n 8 \
  --hf /tmp/opencode/hf_greedy_p1.json --out /tmp/opencode/kv_horizon_p1_packed.json
```
