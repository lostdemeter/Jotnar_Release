# v12 compiler passes — first optimizer slice

Status: 2026-12-05. Host compiler work; this is not a Jotnar certificate.

## Implemented

`src/opt.rs` is a conservative text-to-text optimizer. It assembles the listing,
runs passes on the bound graph, and serializes a reduced listing that every
backend can consume.

Passes:

- **DCE** — removes pure instructions whose outputs are unused.
- **CSE** — merges identical pure, single-output instructions and rewrites
  later uses.
- **Double-transpose elimination** — `TRANSPOSE(TRANSPOSE(X))` becomes `X` when
  the intermediate is single-use and not an output.
- **`MATMUL` + 1-D bias fusion** — `ADD(MATMUL(A,W), B)` becomes
  `MATMUL_BIAS(A,W,B)` when `B` is a declared 1-D input.

The optimizer does not reassociate floats. It preserves instruction order and
arithmetic for every rewrite.

Synthetic `__exprN` temporaries created by nested expressions are renamed to
ordinary `_opt_tmpN` streams when the reduced listing is serialized.

## CLI

```text
--opt 0|1|2|3
--opt=2
-O0|-O1|-O2|-O3
--opt-report
--no-opt
```

- `--opt=0` is the reference graph.
- `--opt=1` runs DCE, double-transpose elimination, CSE, and DCE.
- `--opt=2` adds `MATMUL_BIAS` fusion and a final CSE/DCE cleanup.
- `--opt=3` is reserved for composite-op recognition and scheduling.

## Results

Micro test:

```text
IN A AS F:[2,3]
IN W AS F:[3,4]
IN B AS F:[4]
M = MATMUL(A, W)
O = ADD(M, B)
D = MUL(A, A)
```

`--opt=2` reports:

```text
opt=2 instructions 3 -> 1 (dce 1, cse 0, transpose 0, matmul_bias 1)
```

Real F16 Qwen2 layer 0 (`demos/qwen2-7b/layer0-f16.asm`):

```text
opt=2 instructions 323 -> 227 (dce 0, cse 96, transpose 0, matmul_bias 0)
```

Resident serve comparison, same F16 inputs:

| build | ms/frame | vs unoptimized |
|---|---:|---:|
| unoptimized | 1.6021 | 1.000× |
| optimized | **1.3645** | **1.174×** |

Output comparison:

| comparison | max abs |
|---|---:|
| optimized vs unoptimized | **0.0** |
| optimized vs exact T2 layer | **2.709e-3** |

The CSE reduction is bit-identical because it merges identical operations with
identical operand order.

Full model (seven 4-layer chunks + head):

| build | instruction count | ms/frame | token-rows/s | top-1 |
|---|---:|---:|---:|---:|
| unoptimized | 9,046 (1292/chunk) | 46.22 | 108.18 | 12095 |
| `--opt=2` | **6,358 (908/chunk)** | **41.59** | **120.22** | **12095** |

The optimized full model is **1.111×** faster. The top-5 logits are identical
to the unoptimized run, not merely the same token.

## Boundaries

- No float reassociation or algebraic reassociation is attempted yet.
- The passes are straight-line only; state/repeat graphs are skipped.
- `MATMUL_BIAS` fusion currently requires a declared 1-D bias input.
- Composite recognition (`SELF_ATTN`, `SWIGLU_MLP`) and scheduling are the next
  slice.
- The full-model emitter OOM and whole-model partitioning are still compiler
  work, separate from these local passes.
