# v12 Option 1 — Jotnar-emitted F32 layer 0

Status: 2026-12-05. First Option 1 unit; not yet the steady-state runtime.

## Rule

The layer is authored as a Jotnar listing:

`demos/qwen2-7b/layer0-f32.asm`

The CUDA is a direct emission of that graph. No hand-written model kernel is in
the source path. Host code only decodes T2 storage to F32, loads files, and
measures.

## Capability work

The CUDA emitter already contained kernels for the Qwen2 layer ops, but the
capability table only witnessed F32 `MATMUL`. Added CUDA F32 emission witnesses
for:

`ADD`, `SUB`, `MUL`, `SOFTMAX`, `RMSNORM`, `ROTARY`, `SILU`, `SLICE`,
`TRANSPOSE`, `CONCAT`.

`jotnar_verify` on the full layer with `target: cuda` now returns:

```text
ok=True resolved=309 total=338 errors=0
```

## Emission and run

```sh
jotnar build demos/qwen2-7b/layer0-f32.asm \
  --payload layer0_f32_shapes.json --outputs OUT \
  --target cuda --shape-only \
  --workdir runs/v12-option1-layer0 --name layer0_f32
```

The build took **4.44 s** and produced a 1.9 MB CUDA binary. The source has
seven cuBLAS GEMMs and the emitted norm/RoPE/softmax/SiLU/slice/transpose/concat
kernels.

Inputs were the F32 decode of the T2 layer-0 cache (T2 storage → F32 boundary)
and the same `X.npy` used by the exact chain. The reference was the exact T2
layer output from `build_kv_prefill`.

| metric | value |
|---|---|
| max abs error | **8.93e-4** |
| mean abs error | **2.79e-5** |
| correlation | **0.999999994** |
| wall, cold files | 0.74 s |

The 0.74 s includes reading/copying ~890 MB of weights from host to device.
That is the cold path.

### Resident serve path

`CONFIG serve_input X` / `CONFIG serve_output OUT` keeps the weights resident.
The emitted binary loads all layer weights once, then loops on stdin/stdout
frames.

| metric | value |
|---|---|
| frame (5 token rows) | **3.5709 ms** |
| per token-row | **0.7142 ms** |
| frames/s | 280.0 |
| token-rows/s | 1400.2 |
| output match vs cold run | **0.0 max abs** |

PyTorch layer 0 on the same shape and GPU:

| lane | 5 rows | per token-row |
|---|---:|---:|
| HF fp16 | **0.8119 ms** | 0.1624 ms |
| HF fp32 | **1.5180 ms** | 0.3036 ms |
| Jotnar Option 1 F32 | **3.5709 ms** | 0.7142 ms |

Jotnar Option 1 F32 is **4.40×** the HF fp16 layer and **2.35×** the HF fp32
layer. This is one layer with the current unfused emission, not the full model.

### F16-resident weights

Added a real mixed lane opcode, `MATMUL_F16`:

- weights are stored as `__half` on device (`CONFIG half_inputs ...`),
- the matmul is `cublasGemmEx` with F16 inputs and **F32 accumulate**,
- norms, residual adds, RoPE, softmax, and the output stay F32.

The layer listing is `demos/qwen2-7b/layer0-f16.asm`. With `CONFIG nosync 1`,
the graph removes per-op frame syncs and keeps one at the output.

| lane | 5 rows | per token-row | vs HF fp16 | vs HF fp32 |
|---|---:|---:|---:|---:|
| Jotnar F32 | 3.5709 ms | 0.7142 ms | 4.40× | 2.35× |
| Jotnar F16 weights, synced | 2.9462 ms | 0.5892 ms | 3.63× | 1.94× |
| **Jotnar F16 weights, nosync** | **1.6098 ms** | **0.3220 ms** | **1.98×** | **1.06×** |
| HF fp16 | 0.8119 ms | 0.1624 ms | 1.00× | — |
| HF fp32 | 1.5180 ms | 0.3036 ms | — | 1.00× |

Correctness of the F16/nosync lane against the exact T2 layer:

| metric | value |
|---|---|
| max abs | **2.71e-3** |
| mean abs | **5.31e-5** |
| corr | **0.999999981** |
| vs F32 Jotnar layer, max abs | 1.82e-3 |

The one-layer F16 lane is now **1.06× HF fp32** and **1.98× HF fp16**.

## What this proves

- The full Qwen2 decoder layer is expressible as a Jotnar F32 graph.
- The CUDA emitter lowers the graph directly, including the non-MATMUL ops.
- The emitted layer agrees with the exact T2 layer within T2 quantization.
- T2 storage → F32 compute is a viable Option 1 path.
- The F16-resident weight lane is **1.98×** HF fp16 and **1.06×** HF fp32 on
  one layer, with `MATMUL_F16` as a Jotnar opcode and F32 accumulate.
- `nosync` is a real Jotnar graph-level performance control, not a host hack.

## What is still missing

- **Fusion.** The graph launches 28 separate head paths and 27 `CONCAT`s.
  Fused attention and fewer frame boundaries are the next structural win.
- **A full 28-layer + head chain.** The 1.61 ms is layer 0 only.
- **T2-on-GPU decode.** The current boundary decodes T2 to F16/F32 on the host.
  A device-side T2→F16/F32 decode would cut the weight bandwidth further
  (the container is ~10.6 bits/param vs 16 bits for F16).
- **Exact T2 GPU lane.** Option 2 remains separate.

A TF32 override on the F32 binary measured 3.49 ms/frame (2% faster) with
max abs 1.85e-3 versus the exact path, so tensor-core math alone was not the
bottleneck; weight bandwidth and per-op syncs were.

## Not proven

- A full 28-layer + head chain in Option 1.
- F16 compute and fusion, which are required to close the remaining gap.
- Steady-state 28-layer throughput; the 3.57 ms is one layer only.
- A Jotnar certificate for the full large-layer payload. The current
  `jotnar_certify` payload path is JSON-sized; large-artifact certification
  needs the binary `certify_artifact` path.
- Device-execution witnesses. The added CUDA cells witness **emission**, not
  device execution; the layer run is a separate host measurement.
