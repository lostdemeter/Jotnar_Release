# v2.0 post-freeze closure — QWEN_LAYER interpreter + witness

Status: 2026-12-06. Closes the one open item in `FREEZE.md`.

## What was added

- `op_qwen_layer` in `src/ops/linalg.rs`: reference arithmetic for one
  Qwen2-7B decoder layer on F64 arrays (RMSNorm, QKV, RoPE, KV append,
  attention, WO, residual, RMSNorm, WGU, SwiGLU, WDOWN, residual).
- Registry: `QWEN_LAYER` now carries `Some(op_qwen_layer)`.
- Capability: `e_qwen_layer_hip_f32` emits the HIP source and requires
  `"float"`, `"k_qwen_layer"`, `"hipLaunchCooperativeKernel"`.

## Verification

- `cargo test --lib`: **108 passed**, including
  `every_witness_runs_on_its_cell` and `slice_has_no_unwitnessed_cells`.
- Remote H1 re-check with the fused small decode: prefill **12095**,
  decode **13**.
- The emitter and the measured v2.0 artifacts are unchanged; the interpreter
  and witness do not affect emission or the suite result.

## Still documented as a boundary

- The KV append is an in-place side effect on the shared KC/VC. The
  interpreter updates local copies for the frame it computes; multi-frame
  persistence is the service's shared buffers, as with the emitted
  `KV_APPEND`.
- Qwen2-7B shapes are compile-time in the layer kernel.

Commit: `4e34893`.
