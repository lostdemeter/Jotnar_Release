# Dependency and language audit — v11 (Rust core)

Status: 2026-12-04, after `qwen7b-agent-v11.2`. Supersedes the v10-era
`agent/DEPENDENCY_AUDIT.md`. Covers the frozen Rust agent, the offline
bundles, and the audio port.

> **Current inventory:** see `DEPENDENCY_AUDIT_V11_5.md` for the post-cleanup
> numbers. This document is kept for the v11.1–v11.4 history.

> **v11.2 update:** STT and TTS are now Rust (`whisper-rs` + `piper-rs`).
> Python is no longer required at runtime. The v11.1 numbers in §1–§10 are
> kept as the baseline; §12 is the current inventory.

## Executive summary

- The Rust agent has **9 external runtime crates** in its base form, or
  **24 external runtime crates** with llama.cpp (25 including itself).
- The full llama build sees 48 crates, but **23 are build-only** (bindgen,
  cc, cmake, clang-sys, syn/quote, etc.), not in the binary.
- The binary is **3.5 MB** (CUDA, shared libs) or **84 MB** (ROCm, static
  HIP); the model is 5.1 GB.
- **No Python is needed to run the Rust agent.** Python remains only in the
  v10 sidecar that still provides TTS/STT/plot/image/code-exec.
- That sidecar is **62 packages / 18 GB** on mintsession2; **torch alone is
  17 GB**. The audio+plot+image packages are only ~200 MB, so deleting the
  sidecar is mostly deleting torch/transformers, which the Rust agent already
  replaced for inference.
- Remaining non-Rust code is native, not Python: the GPU driver/runtime,
  llama.cpp/ggml (C++/CUDA/HIP), and (soon) whisper.cpp/espeak/ONNX Runtime.
  "No Python" is achievable; "no native code" is not, short of a pure-Rust
  inference engine that also works on ROCm.

## 1. Rust dependency inventory

Measured with `cargo tree`.

| scope | unique crates | notes |
|---|---:|---|
| workspace (all crates) | 75 | unrelated listings/training/node/MCP crates included |
| `jotnar-agent-rs`, base | 10 | 9 external + itself |
| `jotnar-agent-rs`, `llama` | 25 runtime | 24 external + itself |
| `jotnar-agent-rs`, `llama` + build deps | 48 | 23 build-only |

Direct dependencies of the agent: **`llama-cpp-2`, `regex`, `serde_json`**.
There is no clap, no tokio, no async runtime, no torch.

### Runtime crates (base, 9 external)

| crate | why |
|---|---|
| `serde_json` / `serde_core` / `itoa` / `zmij` | protocol JSON |
| `regex` / `regex-automata` / `regex-syntax` / `aho-corasick` / `memchr` | `verify` text matching |

### Runtime crates added by `llama` (15 more)

| crate | why |
|---|---|
| `llama-cpp-2`, `llama-cpp-sys-2` | GGUF inference |
| `thiserror` | error types |
| `tracing`, `tracing-core`, `tracing-attributes` | llama-cpp-2 logging |
| `enumflags2`, `enumflags2_derive` | model params flags |
| `pin-project-lite` | pinning |
| `libloading`, `once_cell` | dynamic loading / statics |
| `proc-macro2`, `quote`, `syn`, `unicode-ident` | proc macros used by the above |

### Build-only crates (23)

`bindgen`, `clang-sys`, `cexpr`, `cc`, `cmake`, `find_cuda_helper`,
`find-msvc-tools`, `glob`, `jobserver`, `itertools`, `nom`,
`minimal-lexical`, `prettyplease`, `rustc-hash`, `same-file`, `shlex`,
`walkdir`, plus build plumbing. These compile llama.cpp and generate the
FFI bindings; they are not in the runtime binary.

## 2. Native libraries actually linked

CUDA binary (`ldd`, shared llama build):

| library | source | bundled? |
|---|---|---|
| `libllama.so.0`, `libggml*.so.0` | llama.cpp build | yes (bundle `lib/`) |
| `libcudart.so.13`, `libcublas.so.13`, `libcublasLt.so.13` | CUDA userspace | yes |
| `libcuda.so.1` | NVIDIA driver | host (must match kernel) |
| `libgomp`, `libstdc++`, `libgcc_s`, `libm`, `libc` | system | host |

ROCm binary (`ldd`, static llama build):

| library | source | bundled? |
|---|---|---|
| `libamdhip64.so.7`, `librocblas.so.5`, `libhipblas.so.3`, `libhipblaslt.so.1`, `libamd_comgr.so.3` | ROCm 7.2.4 | host `/opt/rocm-7.2.4` |
| `libdrm.so.2`, `libdrm_amdgpu.so.1` | amdgpu user-space | host |
| `libstdc++`, `libgcc_s`, `libm`, `libc` | system | host |

Artifacts:

| artifact | size |
|---|---:|
| CUDA binary | 3.5 MB |
| ROCm binary (static) | 84 MB |
| CUDA offline bundle | 5.9 GB (`tar.zst`) |
| ROCm offline bundle | 5.1 GB (`tar.zst`) |
| GGUF Q5_K_M model | 5.1 GB |

## 3. Python sidecar (to remove)

Only mintsession2 still has the v10 venv; Balrog has none at the moment.

| item | size |
|---|---:|
| v10 venv | **18 GB**, 62 packages |
| `torch` 2.5.1+rocm6.2 | **17 GB** |
| `transformers` | 116 MB |
| `numpy` | 39 MB |
| `tokenizers` | 12 MB |
| `huggingface_hub` / `safetensors` | 8.8 MB |
| `piper-tts` + `onnxruntime` | 127 MB |
| `faster-whisper` + `ctranslate2` + `av` | 31 MB |
| `matplotlib` | 34 MB |
| `Pillow` | 7.2 MB |
| Piper voice `en_US-lessac-medium` | 61 MB |
| faster-whisper small (real size) | 464 MB |
| faster-whisper base (real size) | 142 MB |

**Key fact:** torch/transformers/numpy/tokenizers (~17.2 GB) are the model
runtime the Rust agent already replaced. The packages that still provide
unique capability (audio, plot, image) are only ~200 MB. Removing the
sidecar therefore deletes ~18 GB and 62 packages, and adds back a few native
audio/plot libraries.

## 4. Where Python still enters

| place | Python use | when |
|---|---|---|
| `agent/install_rust.sh` | fallback `python3 -m venv` + `pip install libclang` | build time only, if system libclang is absent |
| `agent/deploy_ssh.sh` | probe prints `python3 --version` | not needed for Rust |
| `agent/make_bundle.sh` | hard-coded `python3.12/site-packages/nvidia/cu13` CUDA path | build time only |
| `agent/install.sh`, `agent/src/jotnar_agent/` | the v10 Python agent | legacy/sidecar |
| `bridge/qwen7b-l0-mlp/*.py` | frozen v9 oracle and task suite | test oracle |

The Rust binary itself contains no Python and no Python runtime calls.

## 5. Capability → dependency → Rust plan

| capability | current implementation | dependency | Rust direction |
|---|---|---|---|
| LLM inference | llama.cpp via `llama-cpp-2` | C++/CUDA/HIP | keep (see §7); Jotnar listing is the long-term path |
| tokenizer/chat/KV/sampling | llama.cpp built in | — | keep |
| agent loop, memory, tools, REPL | Rust | Rust crates | done |
| TTS | `piper-tts` + Python `onnxruntime` | Python + ONNX Runtime + espeak | `piper-rs` (native, reuses voice) or pure-Rust Kokoro |
| STT | `faster-whisper` + CTranslate2 + PyAV | Python + C++ | `whisper-rs` (whisper.cpp; `cuda` and `hipblas` features) |
| WAV I/O | Python `wave` | — | `hound` (pure Rust) |
| audio playback | `paplay`/`pacat`/`aplay` | PipeWire/PulseAudio CLI | `cpal` (pure Rust; still ALSA/Pulse system libs) |
| audio devices | `pactl` | PipeWire/PulseAudio CLI | `cpal` |
| plotting | `matplotlib` | Python | `plotters` (pure Rust) |
| image | `Pillow` | Python | `image` (pure Rust; already a root dep) |
| CSV/data | Python stdlib/`csv` | Python | `csv` (pure Rust) |
| code execution (`workspace_run`) | `bwrap` + `python3` | Python + bwrap | run Jotnar listings in the Rust interpreter (or `bwrap` + Rust); **not Python** |
| MCP | Python `mcp` | Python | `jotnar-mcp` (Rust) / `rmcp` |
| model download | `huggingface_hub` | Python | none at deploy; bundles carry the GGUF |

## 6. Python-elimination plan

1. **Remove Python from the Rust path (build tooling).**
   - Replace the pip `libclang` fallback with a system `libclang`
     (`libclang-dev`) or require `LIBCLANG_PATH`; no venv is created.
   - Drop the `python3` probe from `deploy_ssh.sh`.
   - Generalize the CUDA library discovery in `make_bundle.sh` instead of
     hard-coding `python3.12/site-packages`.
2. **Port audio.** `whisper-rs` for STT, `piper-rs` (or Kokoro) for TTS,
   `hound` for WAV, `cpal` for playback.
3. **Port plot/image/CSV.** `plotters`, `image`, `csv`.
4. **Replace `workspace_run`.** Execute Jotnar listings through the Rust
   `jotnar` interpreter; keep `bwrap` only if an OS sandbox is still wanted.
5. **Retire the v10 sidecar.** Stop installing it; keep the v9 Python bridge
   only as the pinned regression oracle until parity is measured.
6. **Then delete** the 18 GB venv, `agent/install.sh`, and the Python tool
   implementations from the deploy path.

## 7. Inference: keep llama.cpp or go pure Rust?

| option | language | CUDA | ROCm | measured / maturity |
|---|---|---|---|---|
| **`llama-cpp-2`** | Rust API, C++ core | yes | **yes (HIP)** | 146 / 108 tok/s on the two hosts |
| `candle` / `mistralrs` | pure Rust | yes | **no first-class HIP** | CUDA/Metal only |
| Burn + CubeCL | pure Rust | yes | HIP feature exists | LLM/quantized-GGUF support less mature |
| Jotnar listing | Rust interpreter + listing | research | research | long-term geometry-first goal |

Recommendation: keep llama.cpp for v11.x. It is the only option with proven
CUDA **and** HIP at the required throughput. "No Python" does not require
dropping llama.cpp; "no native code at all" would, and that costs ROCm
support and performance today.

## 8. TTS/STT options

### STT

| option | native deps | CUDA | ROCm | notes |
|---|---|---|---|---|
| **`whisper-rs` 0.16** | whisper.cpp (C++), cmake | `cuda` | `hipblas` | proven whisper.cpp; fits the existing build |
| Burn/Bunsen | pure Rust | via CubeCL | via CubeCL | experimental, larger |
| `sherpa-rs` | ONNX Runtime | `cuda` | no | no ROCm |

Recommendation: `whisper-rs`, reusing the existing faster-whisper model
converted to GGML (or download the GGML model at build time).

### TTS

| option | native deps | voice assets | Rust purity | notes |
|---|---|---|---|---|
| **`piper-rs` 0.2** | espeak-ng + ONNX Runtime (`ort`) | **reuses `en_US-lessac-medium.onnx`** | Rust API, native libs | smallest behavioral change; no Python |
| Kokoro (`kokoro-en`, `any-tts`) | Candle | new Kokoro voices | **pure Rust** | new 82M model; CUDA via Candle, no ROCm |
| `sherpa-rs` | ONNX Runtime | sherpa voices | Rust API, native | TTS+STT in one; no ROCm |
| `tract-onnx` + G2P | espeak or pure-Rust G2P | Piper voices | mostly Rust | DIY; more work |

Recommendation: `piper-rs` first — it reuses the existing voice and keeps
quality, and removes Python. Pure-Rust Kokoro is the follow-up if ONNX
Runtime/espeak are unacceptable; expect a new voice and Candle dependency.

## 9. Dependency budget

| target | today | after audio/tools port |
|---|---|---|
| Python runtime | required for TTS/STT/plot/image/exec | **none** |
| Python packages | 62 (18 GB, mintsession2) | **0** |
| Agent runtime crates | 24 external (llama) | ~+20–40 depending on audio/plot choices |
| Native runtime | llama.cpp, GPU driver, bwrap, audio CLI | llama.cpp, whisper.cpp, ONNX Runtime/espeak or Candle, GPU driver, ALSA/Pulse |
| Deploy assets | GGUF 5.1 GB + voice 61 MB + whisper 464 MB | same |

The hard rule to enforce: **no Python at runtime**. Native C/C++ libraries
remain where they are the performant or only practical implementation
(llama.cpp, whisper.cpp, GPU runtimes, optionally ONNX Runtime/espeak).

## 10. Recommended next slices

1. **Port STT with `whisper-rs`** (CUDA + hipblas), WAV via `hound`, and add a
   `transcribe` tool + silent test. This removes `faster-whisper`,
   `ctranslate2`, `av`, and PyAV.
2. **Port TTS with `piper-rs`** (reuses the existing voice), plus `cpal` for
   playback and a `say` tool + silent test. This removes `piper-tts` and
   Python `onnxruntime`.
3. **Port plot/image/CSV** (`plotters`, `image`, `csv`).
4. **Replace `workspace_run` with a Jotnar listing runner.**
5. **Retire the v10 sidecar** and delete `agent/install.sh` from the deploy
   path; keep the v9 bridge as the oracle.
6. **Fold voice/whisper assets into the offline bundle** and re-run the
   acceptance gates (16/16, 40 tok/s, audio).

## 11. Reproduction

```sh
cargo tree -p jotnar-agent-rs --features llama --prefix none | \
  awk '{print $1}' | sed 's/@.*//' | sort -u | wc -l
cargo tree -p jotnar-agent-rs --features llama -e normal --prefix none | ...
ldd target/release/jotnar-agent-rs
ls -lh target/release/jotnar-agent-rs
du -sh ~/.local/share/jotnar-agent/venv
```

## 12. v11.2 — audio in Rust (current)

`qwen7b-agent-v11.2` ports speech-to-text and text-to-speech into the Rust
binary. No Python is required to run the agent, including audio.

### Rust inventory (current)

| scope | crates |
|---|---:|
| base | 9 external |
| + `llama` | 24 external |
| + `stt,tts` | 30 external |
| + `cuda,stt,tts` | **41 external** (42 incl. self) |
| + build deps | 93 total (51 build-only) |
| direct deps | `llama-cpp-2`, `whisper-rs`, `piper-rs`, `hound`, `regex`, `serde_json` |

Audio adds: `whisper-rs`/`whisper-rs-sys` (whisper.cpp), `piper-rs`
(vendored), `ort`/`ort-sys` (ONNX Runtime, statically linked), `espeak-rs`/
`espeak-rs-sys` (espeak-ng), `ndarray`, `hound`, and the rustls/download
chain used to fetch ONNX Runtime at build time.

Artifacts:

| artifact | v11.1 | v11.2 |
|---|---:|---:|
| CUDA binary | 3.5 MB | **62 MB** |
| ROCm binary | 84 MB | **108 MB** |
| CUDA offline bundle | 5.9 GB | **6.3 GB** |
| ROCm offline bundle | 5.1 GB | **5.6 GB** |
| Python venv | 18 GB (required for audio) | **0 (not needed)** |

### Native dependencies after the port

| dependency | role | Python-free |
|---|---|---|
| CUDA / ROCm driver + user-space | GPU execution | yes |
| llama.cpp / ggml | LLM inference | yes |
| whisper.cpp (via `whisper-rs`) | STT | yes |
| ONNX Runtime (via `ort`, static) | Piper TTS inference | yes |
| espeak-ng (via `espeak-rs`) | Piper phonemization | yes |
| `paplay`/`pacat`/`aplay` | optional playback | yes (system tool) |
| `pactl` | audio device listing | yes (system tool) |

### Build notes

- `piper-rs` is vendored at `crates/jotnar-agent-rs/vendor/piper-rs` and its
  `ort` features are switched to `tls-rustls`, so builds need no system
  OpenSSL.
- `whisper-rs-sys` unconditionally links `culibos` on Linux; `build.rs`
  creates an empty `libculibos.a` shim when the CUDA toolkit lacks it. ggml
  links cudart dynamically, so no culibos symbols are needed.
- `whisper.cpp` vendors its own ggml. `build.rs` adds
  `-Wl,--exclude-libs,ALL` so the static whisper/ggml symbols do not preempt
  the shared llama ggml (which otherwise aborts llama graph construction).
- Playback intentionally uses the existing system player instead of `cpal`;
  cpal needs ALSA development headers at build time and adds another native
  link for no acceptance gain (tests are silent by default).

### Verified (v11.2)

| check | CUDA (3090 Ti) | ROCm (7900 XTX) |
|---|---|---|
| TTS → WAV | 1.36 s audio in 0.93 s | 1.61 s audio |
| STT | "Machines are alive." in 1.17 s | "Machines are alive." |
| llama + whisper one process | calc → 4, then STT | calc → 4, then STT |
| offline bundle install | 6.3 GB, audio pass | 5.6 GB via `--bundle`, audio pass |
| throughput | 145.0 tok/s | 107.8 tok/s |
| Rust tests | 13/13 | 13/13 |
| frozen v9 suite | 16/16 | — |

### What is left

- `workspace_run`: replace Python execution with the Rust/Jotnar interpreter.
- `image`, `plot`, CSV/template tools (`image`, `plotters`, `csv`).
- Retire `agent/install.sh` and the v10 Python package from the deploy path;
  keep the v9 bridge only as the regression oracle.
- Optional: pure-Rust TTS (Kokoro/Candle) if ONNX Runtime/espeak are judged
  too heavy; current choice favors voice reuse and quality.

## 13. v11.3 — full Rust tool parity

The remaining tools are Rust now:

| capability | implementation |
|---|---|
| plotting | `image` crate, 840x540 PNG renderer |
| image ops | `image` crate (gray/edges/blur/resize/crop/rotate/threshold) |
| CSV stats/templates | `csv` crate; all v10 templates native |
| code tool | `workspace_run` executes Jotnar listings via the Rust `jotnar` binary |
| correctness | `jotnar-agent-rs parity` (deterministic 16/16) |

`workspace_run` is not a Python executor. It accepts a Jotnar listing plus a
JSON payload, invokes the Rust `jotnar run` binary, and returns parsed output
streams. Python execution is rejected with a hint to use a listing or a
template.

Dependency additions: `image` (pure Rust, PNG-only) and `csv` (pure Rust).
The `jotnar` runner is a separate 6.8 MB Rust binary, installed as
`$JOTNAR_HOME/bin/jotnar` and referenced by `JOTNAR_JOTNAR_BIN`; offline
bundles carry it.

v11.4 adds **LLM-driven parity**: `jotnar-agent-rs tasks` runs the same 16
goals through the Rust loop + llama backend and passes 16/16 on CUDA and
ROCm. The two Python code tasks are covered by a Jotnar listing and a native
template.

v11.5 cleanup removes the v10 Python package (`agent/src/jotnar_agent`),
`agent/install.sh`, `pyproject.toml`, and the Python tests. `deploy_ssh.sh` is
Rust-only and the installer no longer creates a pip/libclang venv. The only
Python left in the repository is the frozen v9 bridge under
`bridge/qwen7b-l0-mlp/`, kept as the regression oracle.

What remains:

- Optional: pure-Rust TTS (Kokoro/Candle) instead of ONNX Runtime + espeak.
