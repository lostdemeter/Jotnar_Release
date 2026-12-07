# P1 small-M GEMM harness — Qwen2 shapes

Status: 2026-12-05. Host measurement; no Jotnar artifact.

## Question

The F16 layer profile put `MATMUL_F16` at ~67% of profiled time. Is that a
kernel-selection problem that `cublasLt`, F16 accumulate, or a custom kernel
can fix?

## Method

`/tmp/opencode/t2z_direct/p1_gemm_bench.cu` allocates the exact Qwen2-7B
small-M shapes, fills half operands, and times 20 iterations with CUDA events
after warmup. Three runs; the table uses the minimum.

Lanes:

- `gemmex_f32`: current path, half A/B, F32 accumulate, F32 output.
- `gemmex_f16`: half A/B, F16 accumulate, F16 output.
- `lt_f32`: `cublasLtMatmul` heuristic, half A/B, F32 output.
- `lt_f16`: `cublasLtMatmul` heuristic, F16 compute/output.
- Torch: `torch.mm` on half tensors, same shapes, min of 3×20.

Caveats: no bias/epilogue, random data, GPU clocks are load-sensitive, and
`m=5` is a deliberately awkward shape.

## Results (ms, min of three runs)

| shape | m,k,n | gemmex_f32 | gemmex_f16 | lt_f32 | lt_f16 | torch_f16 |
|---|---|---:|---:|---:|---:|---:|
| Q | 5,3584,3584 | 0.0342 | 0.0334 | 0.0341 | 0.0333 | 0.0353 |
| K/V | 5,3584,512 | 0.0084 | 0.0084 | 0.0084 | 0.0084 | 0.0089 |
| O | 5,3584,3584 | 0.0342 | 0.0334 | 0.0341 | 0.0335 | 0.0352 |
| gate | 5,3584,18944 | 0.1510 | 0.1552 | 0.1503 | 0.1720 | 0.1489 |
| up | 5,3584,18944 | 0.1509 | 0.1552 | 0.1506 | 0.1553 | 0.1491 |
| down | 5,18944,3584 | 0.1518 | 0.1484 | 0.1516 | 0.1486 | 0.1526 |
| head | 5,3584,152064 | 1.3768 | 1.3548 | 1.3774 | 1.3907 | 1.3658 |

## Conclusion

The Qwen2 GEMMs are at **PyTorch fp16 parity** already. `cublasLt` and F16
accumulate do not produce a consistent win; the earlier gate/up 15% was
measurement noise (the same shape swapped between 0.15 and 0.20 ms).

Per-layer GEMM sum:

```text
Q + 2×K/V + O + gate + up + down
= 0.0342 + 0.0168 + 0.0342 + 0.1503 + 0.1506 + 0.1516
= 0.5377 ms
```

The optimized F16 layer is **1.3175 ms**, so the non-GEMM seam is:

```text
1.3175 - 0.5377 = 0.7798 ms/layer
```

PyTorch layer 0 is **0.8119 ms**, with the same GEMM sum, so its non-GEMM seam
is ~0.274 ms. The gap is **~0.506 ms/layer**, or ~14.2 ms across 28 layers.

## Revised priority

P1 (GEMM scheduling) is **closed**: there is no useful kernel-selection win at
these shapes. The next optimization is the non-GEMM seam:

1. **Fused attention / head layout**: 56 tiny F32 attention matmuls, 28 slices,
   56 RoPEs, 27 concats, 28 softmaxes. This is the largest remaining share.
2. **Epilogue fusion**: bias/residual once attention is settled.
3. **Precision/accumulation**: only if attention fusion exposes a GEMM-bound
   remainder.
4. **Whole-model scheduling** and **T2 block alignment/seam** after that.
