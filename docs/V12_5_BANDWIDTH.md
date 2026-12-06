# v12.5 — bandwidth track

Status: 2026-12-06. Experimental improvement over v12.4.0.

Parent: `qwen7b-geometric-v12.4.0`. This is the first pass on the 90%
peak-bandwidth target.

## Target arithmetic

Per-token weight traffic is 7,071,135,232 params × 2 B = **14.142 GB**. The
RTX 3090 Ti peak is **1008 GB/s**.

| lane | traffic | 90% target | 100% limit |
|---|---:|---:|---:|
| F16 | 14.142 GB | **15.59 ms / 64.2 tok/s** | 14.03 ms / 71.3 tok/s |
| T2 container | 9.393 GB | 10.35 ms / 96.6 tok/s | 9.32 ms / 107.3 tok/s |

## Result

Same prompt, 128 decode steps, 129/129 match maintained.

| build | short ms/token | short tok/s | L=128 ms/token | L=128 tok/s |
|---|---:|---:|---:|---:|
| v12.4.0 | 18.725 | 53.4 | 19.965 | 50.1 |
| v12.5 merged + GEMV + graph | **17.190** | **58.2** | **18.355** | **54.5** |

The **weight path** is now at the target:

```text
QKV merged GEMV   0.0404 ms
O GEMV            0.0325
gate-up GEMV      0.2923
down GEMV         0.1496
per layer         0.5148 × 28 = 14.414
head GEMV         1.1504
total             15.565 ms  →  908 GB/s = 90.1% of peak
```

The full frame is still 17.190 ms (822 GB/s, 81.6%) because of the non-GEMM
work: ~1.63 ms of RMSNorm, residual/bias adds, RoPE, SwiGLU, KV appends,
attention, and argmax. At L=128 another ~1.17 ms is the growing KV attention.

## What changed

### Merged projections

- `WQKV = [WQ | WK | WV]` [3584, 4608], one GEMV instead of three; the K/V
  small-GEMM path was only ~47% of peak.
- `WGU = [WUP | WGATE]` [3584, 37888], one GEMV + one `SWIGLU` instead of two
  GEMVs + `SILU` + `MUL`.
- `BQKV = [BQ | BK | BV]`, one bias add.
- Q/K/V are sliced from the merged output; K and V feeds the attention and
  append paths unchanged.

### m=1 GEMV

`k_gemv_h` in `src/codegen/cuda.rs`:

- one thread owns two output columns (`__half2` weights),
- the F32 activation is converted to half once in shared memory,
- split-K with a deterministic `k_gemv_reduce` (split 16 for n < 16K, 2 for
  n < 64K, 1 for the head).

Measured against cuBLAS on the exact merged shapes:

| shape | cuBLAS | GEMV | GEMV GB/s |
|---|---:|---:|---:|
| QKV 3584×4608 | 0.0403 | 0.0404 | 817 |
| O 3584×3584 | 0.0352 | 0.0325 | 791 |
| GU 3584×37888 | 0.3239 | 0.2923 | 929 |
| down 18944×3584 | 0.1628 | 0.1496 | 908 |
| head 3584×152064 | 1.1809 | 1.1504 | 947 |

The GEMV path is gated by `CONFIG gemv 1`; the cuBLAS path remains the
default for other graphs.

### CUDA graph frame

`CONFIG graph 1` captures the whole serve frame after the first launch and
replays it with one `cudaGraphLaunch`. This removed ~0.6 ms of per-kernel
launch overhead. Graph builds are compiled with `--default-stream per-thread`
and capture `cudaStreamPerThread`; the legacy default stream cannot be
captured. `graph` and `profile`/`warm_frame` are mutually exclusive.

### Conversion removal

With the GEMV enabled, `MATMUL_F16` reads the F32 activation directly and
converts in shared memory. The 113 `k_f32_to_half` kernels from v12.4 are
gone entirely.

## Longevity (1,024 steps)

Two independent 1,024-step runs on the same prompt, TMAX=1029:

| run | tokens | match | total | mean | host RSS start/end | GPU MiB start/end |
|---|---:|---:|---:|---:|---|---|
| 1 | 1025 | **1025/1025** | 41.248 s | 39.96 ms | 14,251,448 / 14,251,448 KB | 14,090 / 14,090 |
| 2 | 1025 | **1025/1025** | 41.238 s | 40.00 ms | 14,251,548 / 14,251,548 KB | 14,090 / 14,090 |

Both runs produce identical tokens. Host RSS and device memory are flat.
GPU clocks stay at 1950–2010 MHz SM / 10251 MHz memory; temperature moves
51–57 °C. No crashes or CUDA errors.

Per-step time grows smoothly with context because the KV attention is O(L):

| context | mean ms/token |
|---|---:|
| 133–260 | 21.2 |
| 261–388 | 23.5 |
| 389–516 | 26.3 |
| 517–644 | 28.8 |
| 645–772 | 31.4 |
| 773–900 | 34.0 |
| 901–1024 | 36.5 |

The first step carries the one-time ~12.7 s weight load; excluding it, the
mean is the context-dependent 21–37 ms. This is the known long-context
attention cost, not a leak or thermal drift. Record:
`baselines/v12.5/longevity_1024.json`.

## Remaining gap

The 90% whole-frame target (15.59 ms) would require the non-GEMM work to be
~0; that is not realistic with ~500 small kernels. The practical next targets:

1. **Fuse the non-GEMM chain** — RMSNorm into the GEMV A-load; residual add
   into RMSNorm; bias into GEMV; Q/K RoPE in one kernel; K/V append in one
   kernel. Expected ~16.0–16.5 ms (86–88%).
2. **Fused layer / megakernel** — remove the remaining per-kernel latency and
   overlap the small ops with the weight stream; the path to ~15.6 ms.
3. **GQA-shared attention** — one block per KV group (7 query heads share a
   KV row) to cut the L=128 attention cost.
4. **T2 exact lane** — the only route past the F16 ~71 tok/s hard limit.

## Reproduce

Merged weights and IO are external (8 GB in `/tmp/opencode/t2z_direct`).

```sh
KV_TMAX=12 python3 scripts/gen_merged_weights.py
KV_TMAX=12 python3 scripts/gen_decode_merged.py
./target/debug/jotnar build demos/qwen2-7b/decode-model-head-merged-f16.asm \
  --payload /tmp/opencode/t2z_direct/decode_merged/shapes.json \
  --outputs TOK --target cuda --shape-only --opt=2 \
  --workdir runs/decode-merged --name model
KV_TMAX=12 KV_GEN=7 python3 scripts/run_kv_merged.py
```

For the 128-step check use `KV_TMAX=133 KV_GEN=128` and regenerate/build the
TMAX=133 graph.

## Boundaries

- F16 weights with F32 accumulation; greedy token agreement, not bit-exact
  logits.
- One prompt and 128 decode steps; runtime parity evidence, not task quality.
- The merged weight files, T2Z1 container, prefill caches, and embedding table
  are external to the repository.
- The committed listing is the default TMAX=12 graph; the TMAX=133 variant is
  generated on demand.
