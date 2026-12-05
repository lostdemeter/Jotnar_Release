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

The 0.74 s includes reading/copying ~890 MB of weights from host to device. It
is not the steady-state number and must not be compared to the 7 ms HF
per-token latency yet.

## What this proves

- The full Qwen2 decoder layer is expressible as a Jotnar F32 graph.
- The CUDA emitter lowers the graph directly, including the non-MATMUL ops.
- The emitted layer agrees with the exact T2 layer within T2 quantization.
- T2 storage → F32 compute is a viable Option 1 path.

## Not proven

- Steady-state performance. The emitted binary reloads weights per call; a
  serve/resident mode is required.
- A full 28-layer + head chain in Option 1.
- A Jotnar certificate for the full large-layer payload. The current
  `jotnar_certify` payload path is JSON-sized; large-artifact certification
  needs the binary `certify_artifact` path.
- Device-execution witnesses. The added CUDA cells witness **emission**, not
  device execution; the layer run is a separate host measurement.
