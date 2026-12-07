# Dependency and language audit

> **Superseded 2026-12-04** by `DEPENDENCY_AUDIT_V11.md`, which covers the
> frozen Rust core (`qwen7b-agent-v11.1`), llama.cpp, the offline bundles,
> and the remaining Python sidecar. This document is kept for the v10 history.

Status: 2026-12-04. Covers the `jotnar-agent` v10.1 package, the frozen
`qwen7b-agent-v9` bridge, and the Jotnar Rust workspace. Numbers are from the
two hosts used in this work: Balrog (CUDA) and mintsession2 (ROCm).

## Executive summary

- The agent's own Python code is small: **3,301 lines / 596 KB**.
- The weight is the **LLM runtime**: `torch` + NVIDIA libraries ≈ **4.2 GB**
  (CUDA venv 6.0 GB total), or the ROCm `torch` wheel ≈ **17 GB** (ROCm venv
  18 GB total). `transformers` adds 116 MB.
- Audio adds ~**160 MB** (`onnxruntime`, `piper-tts`, `ctranslate2`, `av`,
  `faster-whisper`); plotting ~**34 MB** (`matplotlib`).
- Direct Python dependencies are ~10; the 78 CUDA / 62 ROCm installed packages
  are mostly transitive (`nvidia-*`, `triton`, HF helpers).
- The Rust workspace is already large: **220 files / 131 k lines**, 6 workspace
  crates, 74 unique crates. It covers listings, certificates/training, a task
  circuit, a GPU runner, a node, and an MCP server — but **not 7B LLM
  inference**.
- "No Python" is achievable for the agent. "No native dependencies" is not:
  GPU drivers/runtimes, llama.cpp/CUDA/HIP kernels, ONNX/CTranslate2/whisper
  native libraries, PipeWire/PulseAudio, and `bwrap` remain.

## 1. Languages

| language | files | lines | role |
|---|---:|---:|---|
| Rust | 220 | 131,819 | Jotnar interpreter/codegen/training, lab, task circuit, node, GPU runner, MCP |
| Python | 186 | 39,412 | agent package, v9 bridge, probes/benchmarks |
| C | 51 | 42,564 | mostly certificate artifacts (`certificates/yarn-ball/*.c`) and one codegen template; not a linked agent runtime |
| Jotnar `.asm` | 172 | 21,961 | listing data, not a host language |
| Shell | 27 | 2,741 | installers, deploy, bench drivers |

The C files are not imported by the agent. The language dependency for the
agent is Python + shell + native GPU/audio runtimes.

## 2. Python runtime

### Direct dependencies (agent package)

| package | version | used for | footprint |
|---|---|---|---|
| `torch` | 2.15.0+cu132 / 2.5.1+rocm6.2 | model inference | 1.2 GB + 3.0 GB `nvidia-*` / 17 GB ROCm |
| `transformers` | 5.18.0 | Qwen2 model/tokenizer | 116 MB |
| `accelerate` | 1.10.1 | `device_map` | small |
| `numpy` | 1.26.4 | arrays | ~20 MB |
| `safetensors` | 0.8.0 | weights | small |
| `huggingface_hub` | 2.6.0 | download/cache | small |
| `tokenizers` | 0.23.3 | transitive tokenizer | small |
| `Pillow` | 13.0.0 | image tool | small |
| `matplotlib` | 3.11.2 | plot tool | 34 MB |
| `piper-tts` | 1.9.0 | TTS | 49 MB + `onnxruntime` 78 MB |
| `faster-whisper` | 1.2.1 | STT | 1.5 MB + `ctranslate2` 2.8 MB + `av` 27 MB |
| `triton` | 3.9.0 | torch CUDA kernels | part of the torch stack |
| `mcp` | optional | MCP server | not installed in the agent venv |

`pyproject.toml` declares torch, transformers, accelerate, numpy, safetensors,
Pillow, matplotlib, huggingface_hub; extras are `tts`, `stt`, `mcp`.

### Installed footprint

| environment | packages | size | notes |
|---|---:|---:|---|
| v10 CUDA venv | 78 | **6.0 GB** | torch 1.2 GB + nvidia 3.0 GB |
| v10 ROCm venv | 62 | **18 GB** | torch 17 GB (HIP libraries) |
| system dev env | 152 | — | includes research/benchmark extras; not the agent budget |

### What is not the agent's budget

The 152-package system environment includes research scripts, image/diffusion
tooling, and probes. The packaged agent only needs the v10 venv set. The v9
bridge adds `sample_text`/`precision_probe` but no new third-party packages.

## 3. Rust workspace

| crate | role | direct deps |
|---|---|---|
| `jotnar` | interpreter, codegen (C/CUDA/HIP/Vulkan), training, CLI | ndarray, serde, serde_json, thiserror, regex, libm, sha2, image, phi-core |
| `phi-core` | φ-lattice core | ndarray, thiserror, libm, serde_json |
| `jotnar-lab` | certificates/gates | serde, serde_json, sha2 |
| `jotnar-agent` | listing-level autonomous circuit, task encoder, small Qwen-style backbone, driver, archive | jotnar, jotnar-lab, ndarray, serde |
| `jotnar-node` | node/discovery | libc, mdns-sd, serde |
| `jotnar-gpu-runner` | GPU runner | memmap2, mdns-sd, tempfile |
| `jotnar-mcp` | MCP server | fs2, ndarray, sha2 |

- **74 unique crates** across the workspace; 47 for the root `jotnar` binary;
  9 direct root dependencies.
- **What exists already:** listings/interpreter, certificates, training lane,
  HIP/CUDA/Vulkan codegen, a task circuit (`jotnar-agent`), a GPU runner, a
  node, an MCP server, and the `image` crate.
- **What is missing for this agent:** a 7B LLM inference engine, tokenizer/chat
  template, KV cache/sampling, TTS/STT, plotting, and the tool/REPL surface.
- The `jotnar-agent` crate is **not** a chat LLM. Its `QwenWeights` is a small
  Qwen-shaped block over task tokens; it does not load Qwen2-7B safetensors.

## 4. Native and system dependencies

| dependency | why | removable? |
|---|---|---|
| NVIDIA driver 595.99 / CUDA 13.2 user-space | GPU inference | no (hardware) |
| ROCm 7.2.4 / gfx1100, `/dev/kfd`, `/dev/dri` | AMD inference | no (hardware) |
| Triton + GCC + Python headers | torch CUDA kernel compilation | goes away with torch |
| PipeWire/PulseAudio (`pactl`, `paplay`, `pacat`, `aplay`) | audio output | replaceable with `cpal`, or keep |
| `ffmpeg` | optional audio decode/stream | optional |
| Piper (C++/ONNX), CTranslate2 (C++), PyAV/FFmpeg libs | TTS/STT | native alternatives remain |
| `bubblewrap` | sandbox | replaceable with namespaces, or keep |
| `ssh`, `rsync`, `curl`/`wget`, `sudo`/`apt`, `rsync` | install/deploy | install-time only |
| `nvidia-smi`, `rocminfo`, `lspci` | backend detection | fallback detection, or keep |

## 5. Assets

| asset | size |
|---|---:|
| Qwen2-7B-Instruct | 15.24 GB |
| HF cache (Balrog) / (mintsession2) | 34 GB / 15 GB |
| faster-whisper small (blobs) | ~600 MB |
| Piper `en_US-lessac-medium` voice | 61 MB |
| v10 CUDA venv / ROCm venv | 6.0 GB / 18 GB |
| `agent/` source / `bridge/` source | 596 KB / 2.5 MB |

## 6. Capability → dependency map

| capability | current | Rust-only direction |
|---|---|---|
| LLM inference | torch + transformers + accelerate | llama.cpp-rs (GGUF), candle, burn/cubecl, mistral.rs, or `ort` |
| tokenizer/chat template | transformers/tokenizers | `tokenizers` crate or engine built-in |
| KV cache/sampling | transformers generate (or the v9 custom loop) | engine built-in |
| agent loop | Python `loop.py` | Rust (std + serde_json) |
| tools | Python `protocol.py` | Rust; reuse `image`, add `plotters` |
| plotting | matplotlib | `plotters`/`resvg` |
| TTS | piper-tts/onnxruntime | `piper-rs`, `sherpa-onnx`, `ort` + VITS, or the `piper` binary |
| STT | faster-whisper/ctranslate2/av | `whisper-rs`/`whisper.cpp` (CUDA/HIP) or `sherpa-onnx` |
| audio playback | paplay/pactl | `cpal`; or keep system tools |
| sandbox | bwrap | keep, or namespaces |
| MCP | Python `mcp` | `rmcp`/custom JSON-RPC; `jotnar-mcp` exists |
| model download | huggingface_hub | `hf-hub`/`reqwest` |
| installer | shell + Python venv | shell + prebuilt binary |

## 7. Rust-only inference options

| option | model format | CUDA | ROCm/HIP | notes |
|---|---|---|---|---|
| **llama.cpp via Rust bindings** | GGUF (Q4–Q8) | yes | **yes** (HIP) | most practical for the 7900 XTX; tokenizer/chat/KV/sampling included; mintsession2 already has HIP llama.cpp builds and a Qwen3.8-27B GGUF |
| **candle** (HF Rust) | safetensors/fp16 | yes | not first-class; verify | pure Rust, Qwen2 support; good on CUDA, ROCm needs investigation |
| **burn / cubecl** | safetensors/fp16 | yes | HIP backend in recent CubeCL; verify | pure Rust; LLM support less mature |
| **mistral.rs** | safetensors/GGUF | yes | candle-dependent; verify | Rust inference engine, CUDA/Metal/CPU |
| **ort** (ONNX Runtime) | ONNX | yes | ROCm execution provider | native ONNX Runtime dependency |

The existing `.hermes` tree on mintsession2 contains `llamacpp-hip` and
`llamacpp-vulkan` builds and a Qwen3.8-27B GGUF, which is direct evidence that
llama.cpp HIP works on that GPU.

## 8. What "no Python" does and does not remove

**Removes:** pip/venv, PyTorch, transformers, accelerate, numpy, tokenizers,
huggingface_hub, PyAV, CTranslate2, piper-tts, faster-whisper, matplotlib,
Pillow, the 78/62-package venvs, and the 6/18 GB venv footprints.

**Does not remove:** the GPU driver and CUDA/ROCm user-space, llama.cpp or
candle/Burn kernels, ONNX/CTranslate2/whisper.cpp/piper native libraries,
PipeWire/PulseAudio, `bwrap`, or the 15 GB model.

"No Python" is realistic. "No native dependencies" is not.

## 9. Proposed v11 phases

1. **Phase 0 — freeze and budget.** v10.1 is frozen; define the dependency
   budget and parity gates (exact vs acceptance lanes).
2. **Phase 1 — Rust CLI shell.** `jotnar-agent-rs` with `doctor`, backend
   detection, config, tools, and REPL; an `echo` backend for parity tests; no
   Python.
3. **Phase 2 — Rust inference.** A `Backend` trait; llama.cpp-rs GGUF Qwen2-7B
   on CUDA first, then HIP on mintsession2; compare outputs to v10.
4. **Phase 3 — tools and plotting.** Port workspace/verify/data/image/plot;
   reuse `jotnar-lab` certificates; `plotters` for plots.
5. **Phase 4 — audio.** `cpal` playback; Piper/whisper.cpp/sherpa-onnx for
   TTS/STT; no Python.
6. **Phase 5 — install/deploy.** Shell installer + prebuilt binary; SSH deploy.
7. **Phase 6 — freeze v11** after parity gates.

## 10. Decisions to make

- Inference engine: **llama.cpp-rs** (practical CUDA + HIP) vs **candle**
  (pure Rust, CUDA-first) vs **burn/cubecl** (HIP potential).
- Model format and quantization: GGUF Q5/Q6/Q8 vs safetensors fp16; quality,
  VRAM, and parity with the v10 fp32-residual lane.
- TTS/STT native stack: piper-rs/sherpa-onnx/whisper-rs/ort; which models.
- Plotting parity: how much of matplotlib is actually required.
- MCP: reuse `jotnar-mcp` or add `rmcp`.
- Distribution: prebuilt per-GPU binaries vs `cargo build` on the target.
- What parity means: the v9/v10 fp32-residual lane is a PyTorch hook; a Rust
  engine will not reproduce it bit-for-bit unless that lane is reimplemented.

## 11. Recommendation

- Do **not** try to port torch/transformers. Replace the inference runtime.
- Start with **Phase 1** (Rust CLI shell + tools + REPL, `echo` backend). It
  removes the Python agent layer immediately, gives a parity harness, and does
  not block the inference choice.
- For Phase 2, prefer **llama.cpp-rs + GGUF** because it is the only option with
  proven CUDA and ROCm/HIP support on these hosts; keep the v10 Python as the
  oracle until a gated comparison passes.
- Keep `bwrap` and the audio server initially; replace them only if the
  dependency budget demands it.
- Expect the final artifact to be a Rust binary plus native GPU/audio libraries
  and model assets — not a Python-free world with no native code.
