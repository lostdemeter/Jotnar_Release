# v12 functional decode — full-forward S=5..12

Status: 2026-12-06. Host measurement; this is a functional decode gate, not the
KV-cache runtime.

## Why full forward first

The KV-cache runtime needs multi-stream state: each layer must keep K/V in GPU
memory and receive one new token frame. The current serve protocol is
single-input/single-output, so the first decode gate uses the existing
full-forward graph at S=5..12: one forward per generated token, causal mask,
last-row argmax. This proves the token path before adding cache state.

## Graphs

For each `S in 5..=12`:

- seven 4-layer Jotnar chunks (`forward-sS-chunk0..6.asm`),
- one head graph (`head-sS.asm`),
- built with `--opt=3` (CSE, transpose, RoPE, `QWEN_ATTN`).

The weights are the same F16/F32 files for every S. Only the activation/bias
shapes, mask, and position ids change. The `BQ/BK/BV` cache rows are
row-broadcast to S rows; `MASK` is the causal 0/-60 mask; `POS` is 0..S-1.

## Method

Prompt p1: `The capital of France is`
ids `785 6722 315 9625 374`.

`X5` is the same prompt hidden state used by the exact chain. For each S:

1. `X = [X5; embedding[generated...]]`.
2. Run the seven chunk serve processes + head.
3. Take the last logit row and argmax.
4. Append the token and repeat at S+1.

Reference tokens: `12095 13 1084 374 279 1429 94451 3283`.

## Result

Tokens match exactly:

```text
S=5  -> 12095
S=6  -> 13
S=7  -> 1084
S=8  -> 374
S=9  -> 279
S=10 -> 1429
S=11 -> 94451
S=12 -> 3283
```

Reference: `12095 13 1084 374 279 1429 94451 3283`. **8/8 match.**

Wall time per S:

| S | token | wall |
|---:|---:|---:|
| 5 | 12095 | 5.455 s |
| 6 | 13 | 2.448 s |
| 7 | 1084 | 2.407 s |
| 8 | 374 | 2.353 s |
| 9 | 279 | 2.318 s |
| 10 | 1429 | 2.299 s |
| 11 | 94451 | 2.294 s |
| 12 | 3283 | 2.360 s |

Total 21.93 s, 0.365 tok/s. **This is not a runtime measurement.** Each S
starts eight serve processes and loads the 14 GB weight set; the actual
forward is tens of milliseconds. The full-forward graph also recomputes the
prefix, so the cost grows with S.

## Next

The decode runtime needs KV cache:

- prefill must expose per-layer rotated K and V caches,
- each decode layer must accept `X`, `POS`, and the layer's K/V cache,
- the serve protocol needs multiple input/output streams or persistent cache
  state,
- the host must advance caches per step.

That removes both the 14 GB reload per token and the O(S²) prefix recompute.
