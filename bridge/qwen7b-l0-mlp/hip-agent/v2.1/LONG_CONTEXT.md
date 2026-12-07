# v2.1 addendum — the decode is long-context, not host-bound

The `decode 27.8 ms` in `FREEZE.md` is measured at positions 0..99. The agent
suite runs at prompt/context lengths of roughly 500–2000, where the same
`_step` is much slower:

| position | `_step` |
|---|---:|
| 0 | 28.4 ms |
| 781 | 55.0 ms |
| 2000 | 96.3 ms |

The suite's ~63 ms/token matches pos ~800. The per-token tokenizer decode is
0.004 ms, so the host/tokenizer is not the cost: it is the O(L) attention in
the decode (`k_qwen_attn_kv` / the layer kernel's `d_attn_kv`).

The current decode attention uses one warp per query head (28 blocks), two
passes (scores then V), and the 7 query heads of each KV head each read the
same K/V slice (7× duplication). A GQA-shared, one-pass online-softmax decode
(4 blocks, one per KV head, 7 warps each, K/V row loaded once per step) is the
next lever: it removes the 7× reads and the second pass.
