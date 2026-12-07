# `jotnar-agent-rs` — v11

Rust CLI shell for the Jotnar agent. No Python, no torch, no virtualenv.

This slice deliberately ports the **easy** pieces:

- `doctor`: backend detection (ROCm/CUDA/MPS/CPU), GPU/VRAM, model existence
  and size, model-fit advice, TTS paths, STT status, `bwrap`, audio sinks.
- tools: `calc`, `now`, `echo`, `plot`, `image`, `workspace_list`,
  `workspace_read`, `workspace_write`, `workspace_run` (Jotnar listings),
  `verify` (file/text/json/value/image), `csv_stats`, `template_list`,
  `template_run`, `remember`, `recall`, `say`, `transcribe`,
  `audio_devices`.
- a tool REPL;
- the plan → execute → verify → reflect **agent loop** with memory,
  compaction/prune/metrics, and an `echo` backend;
- a `scripted` backend for tests;
- a **llama.cpp GGUF backend** (`llama` / `cuda` / `rocm` features) behind the
  same `Backend` trait.

There is **no Python execution path**: `workspace_run` executes Jotnar
listings with a JSON payload, and CSV/text tasks use native templates. A
deterministic 16-task parity check is built in (`parity`). The v9 Python suite
remains the planning oracle.

## Build and run

```sh
cargo build --release -p jotnar-agent-rs
./target/release/jotnar-agent-rs doctor
./target/release/jotnar-agent-rs doctor --json
./target/release/jotnar-agent-rs tools
./target/release/jotnar-agent-rs tool calc '{"expression":"(17*3+5)**2"}'
./target/release/jotnar-agent-rs run --goal "Use calc to compute 2+2." \
  --tools calc
./target/release/jotnar-agent-rs repl --tools calc
./target/release/jotnar-agent-rs parity
./target/release/jotnar-agent-rs tasks --gguf model.gguf   # LLM-driven 16 tasks
./target/release/jotnar-agent-rs bench --gguf model.gguf \
  --tokens 128 --min-tok-s 40
```

The REPL is a tool shell: `/doctor`, `/tools`, `/tool NAME JSON`, `/calc`,
`/now`, `/echo`, `/workspace`, `/memory`, `/reset`, `/quit`. Plain text runs
one agent cycle.

`bench` reports model load, prompt eval, and steady-state decode tok/s, and
exits non-zero when `--min-tok-s` is not met.

Measured v11 decode throughput:

| host | GPU | tok/s |
|---|---|---:|
| Balrog | RTX 3090 Ti (CUDA) | 146.3 |
| mintsession2 | RX 7900 XTX (ROCm) | 107.9 |

## llama backend

CPU build (static, no CUDA):

```sh
export LIBCLANG_PATH=/path/to/libclang
export BINDGEN_EXTRA_CLANG_ARGS="-I$(gcc -print-file-name=include) -I/usr/include/x86_64-linux-gnu -I/usr/include"
cargo build --release -p jotnar-agent-rs --features llama
```

CUDA build (tested on the RTX 3090 Ti):

```sh
export CUDAToolkit_ROOT=/path/to/nvidia/cu13
export CMAKE_CUDA_COMPILER=$CUDAToolkit_ROOT/bin/nvcc
export CMAKE_ARGS="-DCMAKE_CUDA_ARCHITECTURES=86 -DCUDAToolkit_ROOT=$CUDAToolkit_ROOT"
export LLAMA_BUILD_SHARED_LIBS=1
cargo build --release -p jotnar-agent-rs --features cuda
```

Run:

```sh
out=$(find target/release/build -path '*llama-cpp-sys-2*/out/lib' -type d | head -1)
export LD_LIBRARY_PATH="$out:$CUDAToolkit_ROOT/lib:$LD_LIBRARY_PATH"
./target/release/jotnar-agent-rs run --backend llama \
  --gguf /home/balrog/models/qwen2-7b-instruct-q5_k_m.gguf \
  --goal "Use calc to compute 2+2." --tools calc
```

Result: Qwen2-7B-Instruct **Q5_K_M** on the 3090 Ti, `calc → 4`,
**~2.6 s wall**. The CUDA build is shared because static cudart needs
`culibos`, which the pip CUDA toolkit does not ship; the binary therefore
needs the build libs on `LD_LIBRARY_PATH` (the installer will bundle them).
### ROCm (tested on mintsession2, RX 7900 XTX)

Prerequisites: cmake, a Rust toolchain (`rustup`), `libclang` (bindgen), GCC
headers, ROCm 7.2.4. Build statically (do **not** set
`LLAMA_BUILD_SHARED_LIBS`); the crate's `build.rs` adds `-no-pie` for `rocm`
because the static HIP libs are not PIC.

```sh
export ROCM_PATH=/opt/rocm-7.2.4
export HIP_PATH=/opt/rocm-7.2.4
export CMAKE_ARGS="-DCMAKE_HIP_ARCHITECTURES=gfx1100 -DAMDGPU_TARGETS=gfx1100"
cargo build --release --features rocm
export LD_LIBRARY_PATH=/opt/rocm-7.2.4/lib:$LD_LIBRARY_PATH
./target/release/jotnar-agent-rs run --backend llama \
  --gguf ~/models/qwen2-7b-instruct-q5_k_m.gguf \
  --goal "Use calc to compute 2+2." --tools calc
```

Result: Qwen2-7B Q5 on the **RX 7900 XTX**, `calc → 4`, **~5.5 s**;
`cargo test --features rocm` **15/15**.

## Audio (Rust)

STT and TTS are now part of the Rust binary; Python is not involved.

- **STT**: `whisper-rs` (whisper.cpp) with `cuda`/`hipblas`; GGML model
  (`ggml-small.bin`, 466 MB).
- **TTS**: `piper-rs` (vendored) with the existing Piper voice
  (`en_US-lessac-medium.onnx`, 61 MB). `ort` uses rustls and static ONNX
  Runtime; no system OpenSSL or Python.
- **WAV**: `hound`. **Playback** (optional): `paplay`/`pacat`/`aplay`.
- Tools: `say`, `transcribe`, `audio_devices`. Silent by default.

```sh
# CUDA
cargo build --release -p jotnar-agent-rs --features cuda,stt,tts
# ROCm
cargo build --release -p jotnar-agent-rs --features rocm,stt,tts
```

`whisper.cpp` vendors its own ggml; `build.rs` adds
`-Wl,--exclude-libs,ALL` so static whisper symbols do not preempt llama's
shared ggml. On CUDA, `build.rs` also provides the `libculibos.a` shim that
`whisper-rs-sys` expects but the pip CUDA toolkit omits.

```sh
jotnar-agent-rs tool say '{"text":"Machines are alive.","output":"speech.wav"}'
jotnar-agent-rs tool transcribe '{"path":"speech.wav"}'
```

Verified round-trip on both GPUs: **"Machines are alive."**

## Tests and gates

```sh
cargo test -p jotnar-agent-rs          # 15 unit tests
cargo run -p jotnar-agent-rs -- parity  # 16/16 deterministic tool tasks
```

Verified in this slice:

- `calc`, `echo`, `verify value`, and workspace write/read match the Python
  tools exactly.
- The copied release binary runs on `mintsession2`; `doctor` reports
  `backend=rocm`, `Radeon RX 7900 XTX`, `25.75 GB`, TTS ready.
- `install_rust.sh` prebuilt install on Balrog (CUDA): doctor shows the GGUF
  (`format=gguf`, 5.44 GB, fit ok) and the llama selftest returns `calc -> 4`.
- `deploy_ssh.sh --rust --rust-build` on `mintsession2`: remote ROCm build,
  launcher, doctor, and llama selftest all pass.
- The echo loop: single goal, a `then` two-step goal (calc once, then actor),
  and forced compaction/prune/metrics (`L0 -> L1`, 2 metrics rows).
- The Rust REPL runs a plain goal through the loop.
- Rust audio: `say` → WAV → `transcribe` returns "Machines are alive." on
  CUDA (1.17 s) and ROCm; llama and whisper run in the same process
  (calc → 4, then STT).
- Offline bundles with audio: CUDA 6.4 GB (144.x tok/s), ROCm 5.6 GB
  (107.x tok/s), silent audio self-test pass.
- **LLM-driven 16-task suite** (`tasks`) through the Rust loop + llama:
  **16/16 CUDA**, **16/16 ROCm**. The two Python code tasks are covered by a
  Jotnar `IADD` task and native `csv_mean`.
- The frozen v9 task suite: **16/16** after every v11 refactor (loop, CUDA
  llama, ROCm llama, installer, bench, audio).

## Install

`agent/install_rust.sh` installs a prebuilt binary (fast) or builds from source
with the validated CUDA/ROCm recipes. It copies the GGUF and audio assets
(whisper GGML + Piper voice), writes a launcher that sets `LD_LIBRARY_PATH`,
and runs `doctor`, a llama self-test (`calc 2+2 -> 4`), the throughput gate,
and a silent TTS→STT self-test. `--no-audio` skips audio features/assets.

```sh
# prebuilt binary (CUDA example)
agent/install_rust.sh \
  --backend cuda \
  --binary target/release/jotnar-agent-rs \
  --lib-dir <llama-out>/lib \
  --cuda-root /path/to/cuda \
  --gguf /path/to/qwen2-7b-instruct-q5_k_m.gguf

# build from source (ROCm example)
ROCM_PATH=/opt/rocm-7.2.4 agent/install_rust.sh \
  --backend rocm --build --gguf /path/to/qwen2-7b-instruct-q5_k_m.gguf
```

Defaults: home `~/.local/share/jotnar-agent`, launcher
`~/.local/bin/jotnar-agent-rs`, GGUF
`~/.local/share/jotnar-agent/models/qwen2-7b-instruct-q5_k_m.gguf` (downloaded
if absent). `--no-gguf` installs without a model.

`doctor` prefers `JOTNAR_GGUF` (set by the installer) and reports
`format=gguf`.

## Deploy over SSH

`agent/deploy_ssh.sh --rust` syncs the crate/binary, copies the GGUF, and runs
the remote installer. `--rust-build` builds on the target (use this when the
local binary does not match the remote GPU, e.g. Balrog CUDA -> ROCm host);
otherwise pass `--rust-binary PATH`.

```sh
# build and install on the ROCm host
agent/deploy_ssh.sh --host mintsession2 --backend rocm --rust --rust-build

# push a prebuilt CUDA binary + llama libs
agent/deploy_ssh.sh --host balrog --backend cuda --rust \
  --rust-binary target/release/jotnar-agent-rs
```

`--gguf PATH` copies a specific model; `--gguf-download` lets the remote
installer download it; `--no-model` skips the model.

## Offline bundle

`agent/make_bundle.sh` (build time, network allowed) produces a tarball that
installs with no downloads: binary, GGUF, native libs, launcher, and
`install.sh` + `SHA256SUMS`.

```sh
# CUDA bundle (includes cudart/cublas)
agent/make_bundle.sh --backend cuda \
  --gguf ~/models/qwen2-7b-instruct-q5_k_m.gguf

# ROCm bundle (uses the host ROCm runtime)
agent/make_bundle.sh --backend rocm --binary <rocm-binary> \
  --gguf ~/models/qwen2-7b-instruct-q5_k_m.gguf --rocm-lib /opt/rocm-7.2.4/lib

# deploy the archive; the remote extracts and installs offline
agent/deploy_ssh.sh --host mintsession2 --bundle dist/<name>.tar.zst
```

The bundled installer verifies `SHA256SUMS`, then runs doctor, llama selftest,
the 40 tok/s throughput gate, and a silent TTS→STT self-test. Verified offline
installs with audio: CUDA 6.3 GB, 145.0 tok/s; ROCm 5.6 GB, 107.8 tok/s.
Bundles include `ggml-small.bin` and the Piper voice; Python is not required.

## Design notes

- Base dependencies: `serde_json` + `regex`. The optional `llama` feature adds `llama-cpp-2`; `cuda`/`rocm` select the GPU build; `stt` adds `whisper-rs` + `hound`; `tts` adds vendored `piper-rs`. No clap, no tokio, no torch, no Python.
- Backend detection uses `nvidia-smi`, `rocminfo`, `/dev/kfd`, and `lspci`;
  it does not import a Python or torch stack.
- Workspace paths are canonicalized and confined to the workspace root.
- Memory is a Rust JSONL at `$JOTNAR_HOME/memory/rust.jsonl`; the Rust shell no
  longer shares state with the Python agent.
- Playback uses the system player (`paplay`/`pacat`/`aplay`); tests stay silent.

## Next

- Keep the v9 Python bridge only as the regression oracle (the v10 package
  and Python deploy path are gone).
- Optional: fold the LLM task suite timing/token report into `results.json`
  for cross-host comparison.
- Longer term: express the model/inference/tool core as Jotnar listings while
  keeping the llama.cpp path as the practical backend.
- Longer term: express the model/inference/tool core as Jotnar listings while
  keeping the llama.cpp path as the practical backend.
