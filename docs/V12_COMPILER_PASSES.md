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
- **Transpose-into-matmul** — `MATMUL(A, TRANSPOSE(B))` becomes
  `MATMUL_T(A,B)` when the transpose is single-use and not an output.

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
opt=2 instructions 323 -> 223
      (dce 0, cse 72, transpose 0, transpose_matmul 28, matmul_bias 0)
```

Resident serve comparison, same F16 inputs:

| build | ms/frame | vs unoptimized |
|---|---:|---:|
| unoptimized | 1.5824 | 1.000× |
| optimized | **1.3175** | **1.201×** |

Output comparison:

| comparison | max abs |
|---|---:|
| optimized vs unoptimized | **0.0** |
| optimized vs exact T2 layer | **2.709e-3** |

The CSE and transpose-into-matmul rewrites are bit-identical on this graph.

Full model (seven 4-layer chunks + head):

| build | instruction count | ms/frame | token-rows/s | top-1 |
|---|---:|---:|---:|---:|
| unoptimized | 9,046 (1292/chunk) | 46.22 | 108.18 | 12095 |
| `--opt=2`, CSE only | 6,358 (908/chunk) | 41.59 | 120.22 | 12095 |
| `--opt=2`, CSE + transpose fusion | **6,246 (892/chunk)** | **39.96** | **125.11** | **12095** |

The full model is **1.157×** faster than the unoptimized build. The top-5
logits are identical to the unoptimized run.

## Optimization plan

The per-op profile on the F16 layer is the current evidence:

| op | share of profiled time |
|---|---:|
| `MATMUL_F16` (7 projections/MLP) | ~67% |
| `SLICE` | ~7% |
| `MATMUL` (attention) | ~7% |
| `ROTARY` | ~6% |
| `CONCAT` | ~3% |
| `ADD` / `TRANSPOSE` / `SOFTMAX` | ~2–3% each |
| `RMSNORM` / `SILU` / `MUL` | ~1–2% total |

Profile mode adds per-op synchronization, so the absolute shares are inflated;
the ordering is the useful evidence.

### Ordered optimization stages

1. **GEMM scheduling and small-M.** The projections are the dominant cost.
   Compare `cublasGemmEx`, `cublasLt` heuristics, and a small-M tensor-core
   kernel at the exact Qwen2 shapes. Then fuse QKV and gate/up where the
   packed-weight form is available. This is the largest expected win.
2. **Head/layout fusion.** The transpose-into-matmul rewrite is done. Next:
   fuse per-head `SLICE` + `ROTARY` + `TRANSPOSE` + attention + `CONCAT` into
   a head-aware attention unit. Targets the ~20% non-GEMM share.
3. **Epilogue fusion.** Fuse row-broadcast bias and residual adds into the
   projection/MLP epilogues once the GEMM schedule is settled.
4. **Precision/accumulation.** Test F16 accumulate or a narrower tensor-core
   mode against the current F16-weight/F32-accumulate lane; gate on tokens.
5. **Whole-model scheduling.** Fewer, larger chunks or a compact-IR emitter
   so the 28-layer graph does not OOM; measure pipe and startup cost.
6. **T2 block alignment / seam.** Port the Whisper `MATMULB`/`MATMULAA`
   experiment only after the F16 lane is measured; the Whisper evidence says
   the seam, not the dot, is the tax.

### Non-clobber rule

Each stage has its own flag and its own same-session A/B against the previous
stage. `--opt=0` remains the reference. A later stage is measured both alone
and on top of the earlier stages; no optimization is merged on the strength of
a different stage's timing.

## Boundaries

- No float reassociation or algebraic reassociation is attempted yet.
- The passes are straight-line only; state/repeat graphs are skipped.
- `MATMUL_BIAS` fusion currently requires a declared 1-D bias input.
- Composite recognition (`SELF_ATTN`, `SWIGLU_MLP`) and scheduling are the next
  slice.
- The full-model emitter OOM and whole-model partitioning are still compiler
  work, separate from these local passes.
