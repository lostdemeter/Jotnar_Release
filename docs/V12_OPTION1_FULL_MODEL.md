# v12 Option 1 — full Qwen2-7B F16 graph

Status: 2026-12-05. First full-model prefill result.

## Rule

The model is a Jotnar graph. The CUDA artifacts are direct emissions. Host code
only loads weights, pipes frames, and measures.

The canonical full graph is `demos/qwen2-7b/model-f16.asm`:

```text
9,046 instructions, 341 inputs, 0 errors
```

It verifies structurally, but the current Rust emitter exhausts memory at the
28-layer size (the process reached ~49 GB RSS and was OOM-killed). The build
path is therefore seven 4-layer Jotnar graphs plus the head graph:

```text
demos/qwen2-7b/model-f16-chunk0.asm ... chunk6.asm   4 layers each
demos/qwen2-7b/head-f16.asm                           RMSNORM + MATMUL_F16
```

Each chunk verifies at `target: cuda` with zero errors. All 9,046 instructions
are still present across the emissions; only the compiler boundary is split.

## Lane

- T2 storage is decoded on the host to F16 weights / F32 biases and norms.
- `MATMUL_F16` keeps weights as `__half` on device and uses
  `cublasGemmEx` with F16 inputs and **F32 accumulate**.
- RMSNorm, residual adds, RoPE, softmax, and logits remain F32.
- `CONFIG nosync 1` removes per-op frame syncs.
- Each chunk and the head run in resident serve mode; weights load once.

## Result

P1 prompt, 5 token rows, full 28 layers + head:

| metric | value |
|---|---|
| startup, all resident | 7.18 s |
| frame (5 token rows) | **46.22 ms** |
| per token-row | **9.24 ms** |
| frames/s | 21.64 |
| token-rows/s | **108.18** |
| top-1 | **12095** |
| expected top-1 | **12095** |
| top-5 | `12095, 32671, 264, 2130, 3881` |

The exact T2 chain's step-0 top-3 was `12095, 32671, 264`, and the F16 model
reproduces it.

Reference: HF fp16 full-model prefill for a 5-token prompt is ~**21.6 ms**
(p2–p4). The Jotnar full-model prefill is **~2.14×** that. This is full-forward
prefill, not KV-cache decode.

## Artifacts

| item | path |
|---|---|
| full graph | `demos/qwen2-7b/model-f16.asm` |
| chunk graphs | `demos/qwen2-7b/model-f16-chunk0..6.asm` |
| head graph | `demos/qwen2-7b/head-f16.asm` |
| emitted binaries | `runs/v12-option1-chunks/` |
| F16/F32 weights | `/tmp/opencode/t2z_direct/model_f16_io` (14 GB, test cache) |
| pipeline harness | `scripts/run_qwen7b_f16_pipeline.py` (host orchestration only) |

## Next

1. **KV-cache decode chunks.** The current result is prefill/full-forward; the
   decode graph needs cache inputs and appended K/V.
2. **Bigger chunks or an emitter memory fix.** Four layers per graph is a
   compiler boundary, not a model boundary.
3. **Fusion.** The layer still launches 28 separate head paths and 27 concats.
4. **Rust host orchestration** for deployment; the Python pipeline is test
   harness only.
5. **Option 2 exact T2 GPU kernels.**
