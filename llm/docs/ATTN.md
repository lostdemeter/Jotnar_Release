# Decode attention: the loads were the cost

Status: 2026-12-06, after HIP v2.4. Companion to `GEMV.md`.

`GEMV.md` concluded that the long-context decode was latency-bound and that
f16 KV was only a memory win. This note pins down what the latency actually
was, and the fix.

## Diagnostic

A temporary no-load build (keep the same compute, feed it constants instead of
the K/V cache) at L=2000:

| decode L=2000 | ms |
|---|---:|
| normal loads | 49.4 |
| no K/V loads | 34.2 |

So ~15 ms of the ~24.5 ms attention was the **K/V load path**, not the
softmax chain. The old loop loaded one 2-byte `__half` per thread per token
(64-byte warp transactions, eight serial scalar loads per thread per tile).

## Fix

In `d_gqa_attn_t` (HIP):

1. **16-byte loads.** A 128-half K/V row is loaded by 16 threads with `uint4`
   (eight `__half` each); 128 threads handle K and 128 handle V, so a full
   eight-token tile is one vector load per thread. Fully coalesced.
2. **Block softmax.** The eight QK dots are independent; compute them first,
   take one max, one `exp2` rescale, and one `l`/`ov` update per tile instead
   of per token. The chain length drops 8×.
3. **`exp2f(x * log2e)`** instead of `expf(x)` for the softmax exponentials
   (maps to the GPU's base-2 exponential; ~0.4 ms at L=2000).

The scalar path is kept for the final partial tile (`< 8` tokens).

## Result

| frame | v2.4 | **v2.5 candidate** | CUDA v3.2 |
|---|---:|---:|---:|
| decode L=0 | 24.8 ms | 24.9 ms | 18.2 ms |
| decode L=512 | 32.0 ms | **28.0 ms** | — |
| decode L=1024 | 39.1 ms | **31.1 ms** | — |
| decode L=2000 | 52.7 ms | **37.0 ms** | 47.8 ms |

At L=2000 the attention drops from ~27.8 ms to ~12.1 ms (2.3×). The remaining
~9 ms is the compute chain (warp-shuffle dot + one max/update per eight
tokens), not loads.

Correctness: H1 prefill 12095 → decode 13; 2-task subset 2/2 (calc 20.8 s,
recall 18.4 s; v2.4 was 23.1/20.4). The H1 single step only exercises the
partial-tile path (5 tokens); the subset exercises full tiles.

## Agreement

The block softmax and `exp2f` change f32 rounding relative to v2.4's serial
`expf` online softmax. The weighted token set is identical, but this is a new
agreement class; it is not bit-identical to v2.4. Task outcomes validate it.

## Next

- The ~9 ms compute chain at L=2000: a cross-warp dot or a wider vector dot
  would be the next step if more is needed.
- The decode base is now the larger share: ~24.9 ms at L=0, ~570 GB/s GEMV.

## v2.5.1: the bit-identical variant

The 16-byte load is value-preserving; the block softmax and `exp2f` were the
only source of the new rounding class. v2.5.1 keeps the eight-token `uint4`
load but restores the serial per-token update with `expf`:

```c
for j < nt:
  s = dot(q, k_j); mn = max(m, s);
  alpha = expf(m - mn); e = expf(s - mn);
  l = l*alpha + e;
  ov = ov*alpha + e*v_j;
  m = mn;
```

That is the v2.4 arithmetic in the same token order; the tile only changes
where K/V are staged. So the attention output is **bit-identical to v2.4**.

- L=2000: 52.7 ms (v2.4) → **38.2 ms** (v2.5.1) vs 37.0 ms (v2.5 block).
  The serial update costs ~1.2 ms at L=2000 and removes the new class.
- Verified: rebuilt the v2.4 decoder from the tag and ran a 40-token prompt
  with 24 greedy tokens on both; the token IDs are identical
  (`v2.5.1/identity.txt`).
- Suite: 16/16, 507.4 s / 21.88 tok/s, 1.053× from CUDA v3.2.
