# Changelog

## 3.0.0 — 2026-12-07

### LLM lane (Jotnar-native)

- Qwen2-7B-Instruct as a Jotnar graph: `MATMUL_F16`, `QWEN_ATTN` (flash
  prefill), `QWEN_ATTN_KV` (GQA decode), `KV_STORE/KV_APPEND`, `ADD_BIAS`,
  `QWEN_LAYER` (cooperative fused decode), `RMSNORM`, `ROPE`, `SLICE`,
  `GATHER`, `SWIGLU`, `ARGMAX`.
- CUDA and HIP backends. HIP v2.6 on the RX 7900 XTX: 16/16, 430.4 s,
  25.91 tok/s. CUDA v3.2 on the RTX 3090 Ti: 16/16, 481.7 s, 23.15 tok/s.
- f16-output GEMM, f16 KV, per-shape GEMV, tiled/vectorized attention, and a
  resident service + agent harness.
- `llm/tools/convert_model.py`: sharded safetensors or GGUF to the runtime
  stream layout, including the interleaved-RoPE Q/K transform, the attention
  scale, and merged WQKV/WGU/BQKV.
- `llm/tools/setup_model.py`: detect/download, convert, build, and run.
- `llm/voice/voice_repl.py`: push-to-talk voice REPL. `arecord` (PipeWire
  default source) -> faster-whisper -> the resident Jotnar Qwen2-7B chat
  (EOS stop) -> a spoken-style sanitizer -> Piper -> `paplay` to the USB
  sink. The USB PTT gates the mic in hardware; the loop ends on the release
  silence.
- Model data is kept outside the repository (`~/.cache/jotnar/llm`).

### Validation

- Fresh work dir: 28 layers converted, three CUDA artifacts built, full v9
  suite 16/16 in 441.5 s / 25.11 tok/s (CUDA RTX 3090 Ti), 0.917x the frozen
  CUDA v3.2 wall.
- Clean download (fresh HOME/HF_HOME): 15 GB snapshot -> convert -> build ->
  calc_explain PASS.
- Fresh HIP `--no-per-layer` work dir (RX 7900 XTX): 16/16 in 430.5 s /
  25.76 tok/s, 0.975x the release CUDA wall.

### Core

- Merged onto the current release (CONCAT axis 0, fixed-point scale tags,
  the new payload representation).
- 122 library tests pass.

### Lanes

- The v11 llama.cpp Rust agent remains at `crates/jotnar-agent-rs`.
