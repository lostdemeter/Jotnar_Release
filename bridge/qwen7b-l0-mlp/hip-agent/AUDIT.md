# HIP/ROCm audit — emission, complexity, seams, hardware

Status: 2026-12-06. Audit requested before considering a megakernel.

## 1. Benchmark and Big-O

### Frame times (resident service, warm)

| frame | CUDA v3 (3090 Ti) | HIP v1.1 (7900 XTX) | ratio |
|---|---:|---:|---:|
| decode, m=1 | 18.41 ms | 46.43 ms | 2.52× |
| prefill S=1024 | 1583 ms | 1795 ms | 1.13× |
| prefill S=2048 | 6074 ms | 6818 ms | 1.12× |

### Work per decode token

The non-embedding weights are **7.07 G parameters** (14.14 GB in f16).
Each token is a matrix-vector pass over those weights:

- FLOPs: **14.14 GFLOP/token**
- bytes: **14.14 GB/token**
- CUDA 18.41 ms → **768 GB/s**, 0.77 TFLOP/s
- HIP 46.43 ms → **305 GB/s**, 0.30 TFLOP/s

Prefill S=2048 GEMMs: **29.0 TFLOP** (plus O(S²) attention). Both targets have
the same complexity; only the constant changes.

### Op graph (identical on both targets)

Decode: 113 `MATMUL_F16`, 112 `GEMV reduce`, 56 `KV_APPEND`, 57 `RMSNORM`,
56 `ROPE`, 84 `SLICE`, 84 `ADD`, 28 `SWIGLU`, 28 `QWEN_ATTN_KV`, 1 `ARGMAX`.
Prefill: 85 `MATMUL_F16` (+28 `ADD_BIAS`), 56 `KV_STORE`, 57 `RMSNORM`,
56 `ROPE`, 84 `SLICE`, 56 `ADD`, 28 `SWIGLU`, 28 `QWEN_ATTN`, 1 `ARGMAX`.

Asymptotics: decode **O(P + L·d)** per token (weights dominate); prefill
**O(S·P + S²·d)**. Both targets are the same.

## 2. Jotnar assembly and emission

The artifacts are compiled from the Jotnar listings with
`jotnar build --target cuda|hip`; no hand-coded model.

| listing | sha256 | CUDA vs HIP |
|---|---|---|
| decode | `ef671787…c6f127d` | **byte-identical** |
| prefill S=2048 | `09ce51b2…34c012c` | **byte-identical** |

Generated source size and launch count:

| artifact | CUDA | HIP |
|---|---:|---:|
| decode source | 327,307 B | 318,723 B |
| decode launches | 619 `<<<` | 563 `hipLaunchKernelGGL` + 56 `<<<` = **619** |
| prefill source | 353,951 B | 333,428 B |
| prefill launches | 508 `<<<` | 339 `hipLaunchKernelGGL` + 169 `<<<` = **508** |

Per-kernel counts match exactly (113 `k_gemv_h`, 112 `k_gemv_reduce`,
84 `k_slice1`, 84 `k_add`, 57 `k_rmsnorm`, 56 `k_rope`, 56 `k_kv_append`,
28 `k_swiglu`, 28 `k_qwen_attn_kv`, 1 `k_argmax`).

## 3. Compiler complexity

- One listing, one op set, two backends. The HIP emitter is a target lowering,
  not a second model.
- Shape inference, liveness/arena planning, buffer allocation, and the graph
  order are shared (`plan_cuda_arena` is called directly by the HIP emitter).
- The HIP `pattern` dispatch mirrors the CUDA opcode set; the fused kernel
  names and launch geometry are the same family.
- The only added HIP complexity is the host seam (below), which CUDA also has.

**Conclusion:** the complexity reduction of the Jotnar compiler is preserved on
HIP. The emission is equivalent.

## 4. Seams

| seam | CUDA | HIP | equivalent |
|---|---|---|---|
| serve | `serve_argc = 2 + inputs`, frames in `serve_inputs` order, one sync/frame, outputs in `serve_outputs` order | same | yes |
| IPC | `ipc_share` list; export `{name} {bytes} {handle}`; import parses `sizeof(handle)`; shared inputs skipped with `argi++` | same, `hipIpcMemHandle_t` | yes (handle format is backend-local, both ends HIP) |
| arena | `plan_cuda_arena` liveness slots, one pool | same planner, `g_hip_arena` | yes |
| half inputs | per-stream `half_inputs`, raw f16 file load | same | yes |
| graph | capture on per-thread stream, instantiate, launch | `hipGraph`, same guards (`gemv`, `nosync`) | yes |
| gemv | split-K `k_gemv_h` + reduce | same kernel, same split heuristic | yes |

The only cosmetic difference: HIP lowers `KV_APPEND` with `<<<>>>` and the rest
with `hipLaunchKernelGGL(..., 0, ...)`; with `-fgpu-default-stream=per-thread`
both are on the per-thread stream, and the graph captures both (token-correct).

**Conclusion:** the seams are used correctly.

## 5. Hardware comparison

Standalone kernel bandwidth (same source shape, 20 reps):

| workload | CUDA 3090 Ti | HIP 7900 XTX | ratio |
|---|---:|---:|---:|
| raw 14 GB read | 956.5 GB/s | 919.1 GB/s | 0.96 |
| GEMV n=37888 (271 MB) | 864.8 GB/s | 728.9 GB/s | 0.84 |
| GEMV n=152064 (1.09 GB) | 950.2 GB/s | 889.4 GB/s | 0.94 |
| GEMV n=3584 (25.7 MB) | 336.0 GB/s | 168.2 GB/s | **0.50** |

During a decode: mclk **1249 MHz (level 3)**, sclk ~3.0 GHz, **308 W**, perf
level auto. The card is not downclocked.

### Interpretation

- Raw bandwidth and the large GEMVs are close (0.84-0.96×).
- The **small matrices** are 2× slower on HIP; they are launch/tail-limited on
  both, and gfx1100 handles the short kernel less well.
- The CUDA decode (18.4 ms) is **faster than the sum of its standalone kernel
  bandwidths** would suggest; the HIP decode (46 ms) matches the sequential
  sum. The difference is the **drain between dependent kernels**: 140 serial
  GEMVs per token, each followed by a dependency, with no overlap.
- This is a GPU/kernel-scheduling effect, not an emission, compiler, or seam
  defect.

## 6. Conclusion

1. Jotnar assembly and emission: **verified equivalent** (byte-identical
   listings, identical launch counts and kernels).
2. Compiler complexity: **preserved**.
3. Seams: **correct**.
4. Big-O: **identical**; the constant factor is the difference.
5. Hardware: full clocks; large-shape bandwidth is close; the decode gap is the
   small-shape kernel efficiency plus the serial dependent-kernel drain on
   gfx1100.

The only remaining lever for the decode gap is to **fuse the dependency chain**
into a cooperative per-layer megakernel (grid-wide syncs), so the GPU does not
drain between the five GEMVs and the elementwise ops. That is a real kernel
project with a new monolithic op, not a tuning change.

Otherwise, **hip-agent-v1.1** remains the delivered result: 16/16 functional
parity, 1355.1 s, 8.23 tok/s, 1.79× from CUDA.
