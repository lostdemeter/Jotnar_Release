# Freeze — `qwen7b-agent-v11`

Status: 2026-12-04. Tag `qwen7b-agent-v11`. This freezes the Rust agent core:
a Rust binary with GGUF inference, the agent harness, tools, and a REPL —
deployable with one command on CUDA and ROCm.

Code freeze commit: `5b0db5d` (`jotnar-agent-rs` 0.11.0).
Requirements: `REQUIREMENTS_V11.md`.

## What is frozen

| layer | version |
|---|---|
| `jotnar-agent-rs` | 0.11.0 |
| inference | `llama-cpp-2` 0.1.161, llama.cpp GGUF |
| model | Qwen2-7B-Instruct Q5_K_M, 5.44 GB |
| backends | CUDA (RTX 3090 Ti), ROCm 7.2.4 (RX 7900 XTX), CPU fallback |
| harness | plan → execute → verify → reflect, bounded |
| memory | JSONL, hierarchical compaction/prune/rotate/metrics |
| tools | `calc`, `now`, `echo`, `workspace_list/read/write`, `verify`, `remember`, `recall` |
| REPL | doctor, tools, tool, calc, now, echo, workspace, memory, reset |
| installer | `agent/install_rust.sh` (prebuilt or `--build`) |
| SSH deploy | `agent/deploy_ssh.sh --rust [--rust-build]` |
| audio | frozen v10 Python sidecar (TTS/STT), silent by default |
| Rust deps | `serde_json`, `regex`, optional `llama-cpp-2`; no clap, no tokio, no torch |

## Results

| check | result |
|---|---|
| Rust unit tests | **13/13** |
| frozen v9 task suite | **16/16** |
| CUDA decode | **146.3 tok/s** (128 tokens, greedy) |
| ROCm decode | **107.9 tok/s** (128 tokens, greedy) |
| perf gate | **≥ 40 tok/s** on both GPUs, pass |
| installer throughput gate | CUDA 145.5 tok/s, ROCm 107.9 tok/s, pass |
| model load | CUDA 1.07 s, ROCm 2.13 s |
| CUDA prebuilt install | doctor `format=gguf`, selftest `calc → 4` |
| ROCm remote build/install | doctor `format=gguf`, selftest `calc → 4` |
| ROCm prebuilt deploy | doctor + selftest pass |
| silent TTS → STT (mintsession2) | `speech.wav` 60,460 B → **“Machines are alive.”** (en) |
| `doctor` on both hosts | CUDA/ROCm, GGUF 5.44 GB, fit ok, TTS ready |

## Bench

```sh
jotnar-agent-rs bench --gguf model.gguf --tokens 128 --min-tok-s 40
```

Prints model load, prompt eval, and decode tok/s; exits non-zero when the
minimum is not met. The installer runs a 64-token version of this gate on
CUDA/ROCm.

## Install

```sh
# prebuilt
agent/install_rust.sh --backend cuda \
  --binary target/release/jotnar-agent-rs \
  --lib-dir <llama-out>/lib --cuda-root /path/to/cuda \
  --gguf model.gguf

# from source (ROCm)
ROCM_PATH=/opt/rocm-7.2.4 agent/install_rust.sh \
  --backend rocm --build --gguf model.gguf
```

Installs under `~/.local/share/jotnar-agent`, launcher
`~/.local/bin/jotnar-agent-rs`, runs doctor, llama selftest, and the
throughput gate.

## Deploy

```sh
agent/deploy_ssh.sh --host mintsession2 --backend rocm --rust --rust-build
agent/deploy_ssh.sh --host HOST --backend cuda --rust \
  --rust-binary target/release/jotnar-agent-rs
```

Validated on mintsession2 (`--rust-build` and prebuilt) and Balrog (prebuilt
install). The remote host needs no Rust toolchain for the prebuilt path.

## Use

```sh
jotnar-agent-rs doctor
jotnar-agent-rs run --goal "Use calc to compute 2+2." --tools calc
jotnar-agent-rs repl --tools calc
jotnar-agent-rs bench --gguf model.gguf --tokens 128 --min-tok-s 40
```

## Known gaps (open)

- TTS/STT are **not yet in the Rust core**; the frozen v10 sidecar provides
  them. Native Rust port is required by `REQUIREMENTS_V11.md` A4.
- `workspace_run` is not ported; running generated Python still needs a
  `python3` tool runtime.
- `image`, `plot`, CSV/template, and audio tools are not ported.
- Parity against v10 on free-form tasks has not been measured (blocked on
  `workspace_run`).
- Deployment is not yet offline/self-contained. Bundling is the next
  milestone (`REQUIREMENTS_V11.md` §10).

## Build recipes

CUDA (shared llama build; static cudart needs `culibos`):

```sh
export CUDAToolkit_ROOT=/path/to/nvidia/cu13
export CMAKE_CUDA_COMPILER=$CUDAToolkit_ROOT/bin/nvcc
export CMAKE_ARGS="-DCMAKE_CUDA_ARCHITECTURES=86 -DCUDAToolkit_ROOT=$CUDAToolkit_ROOT"
export LLAMA_BUILD_SHARED_LIBS=1
cargo build --release -p jotnar-agent-rs --features cuda
export LD_LIBRARY_PATH="<llama-out>/lib:$CUDAToolkit_ROOT/lib:$LD_LIBRARY_PATH"
```

ROCm (static HIP build; `build.rs` adds `-no-pie` because the static HIP libs
are not PIC):

```sh
export ROCM_PATH=/opt/rocm-7.2.4 HIP_PATH=/opt/rocm-7.2.4
export CMAKE_ARGS="-DCMAKE_HIP_ARCHITECTURES=gfx1100 -DAMDGPU_TARGETS=gfx1100"
cargo build --release -p jotnar-agent-rs --features rocm
export LD_LIBRARY_PATH=/opt/rocm-7.2.4/lib:$LD_LIBRARY_PATH
```

## Hashes

| file | sha256 |
|---|---|
| `agent/install_rust.sh` | `f54eecca0fb7f27f6c4596a89a79763da00bd7e75421dcbd7175a2d73cf639b6` |
| `agent/deploy_ssh.sh` | `b1e1d9b2e362d6aecfd1cd8b02f0887cfa216d6cca4f754d84094e654e7b2f3d` |
| `crates/jotnar-agent-rs/Cargo.toml` | `c5d9e94af3349ef7f1962d2597b4acd07f17a048cd378e9e20dd6d8cbbeac2c9` |
| `Cargo.lock` | `50e324e1e0b3f0619cb2d1cbe7eeae421210ce228f2affa45a33dc4bd4b4218f` |
| `REQUIREMENTS_V11.md` | `4244ef01101d2bdc01f203a69e5d28b257a7d5ef7ada34c9165c77390e8fd7ee` |
| model GGUF | `7aeb11bb9b36d47625bd61514a3ac085826537144b375bb1d66b42738127e425` |
