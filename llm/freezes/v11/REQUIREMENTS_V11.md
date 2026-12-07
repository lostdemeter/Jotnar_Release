# Jotnar agent — v11 requirements

Status: 2026-12-04. This document is the acceptance contract for the v11
agent. It describes what the frozen version must do, how each item is
measured, and the known gaps. It is intentionally stricter than the current
implementation; gaps are called out rather than hidden.

## 1. Artifacts

| artifact | what it is |
|---|---|
| `jotnar-agent-rs` | the Rust agent: inference, harness, tools, REPL |
| `jotnar-agent` (v10) | the Python agent: currently the TTS/STT sidecar and the v9 oracle |
| `qwen2-7b-instruct-q5_k_m.gguf` | the model (5.1 GB) |
| `agent/install_rust.sh` | one-and-done Rust installer |
| `agent/deploy_ssh.sh` | one-and-done SSH deploy (`--rust`) |

## 2. Language and dependency policy

| id | requirement |
|---|---|
| D1 | The agent core — model inference, harness, tool dispatch, REPL — is Rust or Jotnar. |
| D2 | No Python is required to run the Rust core. |
| D3 | A dependency that is not Rust or Jotnar is allowed only when it is a native runtime we cannot reasonably replace: GPU driver/runtime (CUDA/ROCm), llama.cpp kernels, the OS (`bwrap`, audio server). |
| D4 | MCP tools are exempt from the Jotnar requirement; they may wrap external systems. |
| D5 | Every removed or replaced dependency is recorded in `agent/DEPENDENCY_AUDIT.md`. |
| D6 | No Python is used at runtime or in the deploy path. The frozen v9 bridge is test-only. |

## 3. Inference

| id | requirement |
|---|---|
| I1 | Qwen2-7B-Instruct, decoded by llama.cpp through `llama-cpp-2`. |
| I2 | GGUF Q5_K_M is the default model; the path is configurable. |
| I3 | CUDA and ROCm/HIP are both supported; CPU is a fallback. |
| I4 | Prompt/eval uses the model's own tokenizer and chat/turn protocol. |
| I5 | Model load, prompt eval, and decode are timed and reportable (`bench`). |

## 4. Performance

| id | requirement |
|---|---|
| P1 | Decode throughput is **at least 40 tokens/s** on each supported GPU host. |
| P2 | The measurement is steady-state decode with greedy sampling, 128 tokens, `bench --tokens 128 --min-tok-s 40`. |
| P3 | Model load and prompt eval are reported separately and are not allowed to hide a slow decode. |
| P4 | The installer runs the throughput gate during install (64 tokens, `--min-tok-s 40`) on CUDA/ROCm. |

Measured (v11):

| host | GPU | decode | gate |
|---|---|---:|---|
| Balrog | RTX 3090 Ti | **146.3 tok/s** | pass |
| mintsession2 | RX 7900 XTX | **107.9 tok/s** | pass |

## 5. Agent harness

| id | requirement |
|---|---|
| H1 | Plan → execute → verify → reflect, bounded by rounds, cycles, tokens, seconds, and tool calls. |
| H2 | Tool failures and failed verifications queue a repair step instead of aborting. |
| H3 | Memory is durable JSONL with hierarchical compaction, prune/archive, metrics, and `continue_if_empty`. |
| H4 | Prompts are deterministic given a backend; `echo` and `scripted` backends exist for tests. |
| H5 | A plain-language goal can run end-to-end in both `run` and the REPL. |

## 6. Tools

Required now (implemented in Rust):

| tool | behavior |
|---|---|
| `calc` | safe arithmetic |
| `now` | UTC time |
| `echo` | string round-trip |
| `workspace_list` | list workspace files (optionally recursive) |
| `workspace_read` | read a workspace text file |
| `workspace_write` | write/append a workspace file |
| `workspace_run` | run a Jotnar listing (.asm) with a JSON payload; **no Python** |
| `plot` | 840x540 PNG line/bar/scatter from expr or x/y |
| `image` | info/gray/edges/blur/resize/crop/rotate/threshold |
| `verify` | `file`, `text`, `json`, `value`, `image`, `all` checks |
| `csv_stats` | count/sum/mean/min/max/stdev, optional groups/out |
| `template_list` / `template_run` | native CSV/text/JSON templates |
| `remember` / `recall` | durable notes |
| `say` | Piper text-to-speech to WAV (optional playback) |
| `transcribe` | whisper.cpp WAV-to-text |
| `audio_devices` | sinks/sources via `pactl` |

All required tools are Rust. `workspace_run` intentionally executes Jotnar
listings rather than Python; arbitrary Python execution is not a supported
capability.

## 7. TTS and STT

| id | requirement |
|---|---|
| A1 | Text-to-speech produces an audio artifact; tests are silent unless playback is requested. |
| A2 | Speech-to-text transcribes a WAV to text. |
| A3 | Both work on the supported GPU hosts. |
| A4 | The Rust core owns these: `whisper-rs` for STT, `piper-rs` for TTS. |

Status: **A1–A4 pass in Rust** (`whisper-rs` STT, `piper-rs` TTS, `hound`
WAV, silent by default; playback uses the system player). Verified on CUDA
and ROCm: "Machines are alive." round-trips through WAV. Python is no longer
involved.

## 8. Deployment

| id | requirement |
|---|---|
| X1 | One command installs the Rust agent, model, launcher, and runs doctor + llama selftest + throughput gate. |
| X2 | A prebuilt binary install is supported; `--build` is supported for hosts without a matching binary. |
| X3 | `deploy_ssh.sh --rust [--rust-build]` installs on a remote host over SSH. |
| X4 | Deployment is **self-contained**: the deploy bundle carries the binary, GGUF, required native libraries, assets, and installer; it performs **no downloads** and needs **no internet**. |
| X5 | Build time may use the internet to fetch crates, packages, and models. |
| X6 | The installer verifies checksums before installing. |
| X7 | A fresh, network-isolated host can go from bundle to passing acceptance without manual steps. |

X1–X7 are implemented and tested on Balrog and mintsession2. The offline
bundle contains the Rust core plus the whisper model and Piper voice; no
Python is required.

## 9. Acceptance gates

| gate | command | required |
|---|---|---|
| Rust unit tests | `cargo test -p jotnar-agent-rs` | all pass |
| Frozen task suite | `python3 bridge/qwen7b-l0-mlp/agent_tasks.py` | **16/16** |
| Doctor | `jotnar-agent-rs doctor` | model `format=gguf`, fit ok |
| Llama selftest | installer | `calc 2+2 -> 4` |
| Throughput | `jotnar-agent-rs bench ... --min-tok-s 40` | pass on CUDA and ROCm |
| Audio | Rust silent `say`/`transcribe` | WAV + text |
| Tool parity | `jotnar-agent-rs parity` | **16/16** deterministic tasks |
| LLM parity | `jotnar-agent-rs tasks --gguf ...` | **16/16** through the Rust loop on CUDA and ROCm |
| Deploy | `deploy_ssh.sh --rust` | doctor + selftest + throughput |
| Offline deploy | bundle install, no network commands | pass on CUDA and ROCm |
| Rust audio | silent `say` → `transcribe` | "Machines are alive." on CUDA and ROCm |

## 10. Self-contained deployment (implemented, v11.1)

A tarball per backend that installs with no network and no downloads.

```
jotnar-agent-v0.11.0-linux-x86_64-{cuda,rocm}/
  bin/jotnar-agent-rs
  lib/                     # CUDA: llama/ggml + cudart/cublas; ROCm: llama if shared
  models/qwen2-7b-instruct-q5_k_m.gguf
  models/ggml-small.bin    # whisper STT
  voices/en_US-lessac-medium.onnx(.json)  # Piper TTS
  install.sh               # offline; no curl/pip/apt/cargo
  bundle.env
  SHA256SUMS
```

- `agent/make_bundle.sh` (build-time, internet allowed) assembles the tree,
  copies the CUDA runtime libs (`cudart`, `cublas`, `cublasLt`), and writes
  `SHA256SUMS`.
- `agent/install_offline.sh` (shipped as `install.sh`) verifies every hash,
  installs the binary/libs/model, writes the launcher and `LD_LIBRARY_PATH`,
  then runs doctor + selftest + throughput. It invokes no network command.
- `agent/deploy_ssh.sh --bundle PATH` copies the archive, extracts it, and
  runs `install.sh`; the remote host never downloads anything.
- Host-provided dependency: the GPU kernel driver. CUDA userspace is bundled;
  ROCm bundles use the host `/opt/rocm-7.2.4` runtime (already required by the
  driver install).
- Verified with audio: CUDA bundle 6.3 GB → offline install → doctor,
  selftest, **145.0 tok/s**, TTS→STT "Machines are alive."; ROCm bundle
  5.6 GB via `deploy_ssh.sh --bundle` → **107.8 tok/s**, audio pass.
- Python is no longer part of the bundle or the runtime.

## 11. Definition of done

- **v11**: all §9 gates pass for the Rust core except offline deploy. Frozen
  as `qwen7b-agent-v11`.
- **v11.1**: offline bundle deploy passes for the Rust core on CUDA and ROCm.
  Frozen as `qwen7b-agent-v11.1`.
- **v11.2**: audio is Rust (`whisper-rs` + `piper-rs`), offline bundles carry
  the whisper model and Piper voice, and Python is not required at runtime.
  Frozen as `qwen7b-agent-v11.2`.
- **v11.3**: full Rust tool parity — `workspace_run` is a Jotnar listing
  runner, plot/image/CSV/templates are native, and `parity` passes 16/16.
  Frozen as `qwen7b-agent-v11.3`.
- **v11.4**: LLM-driven parity — the Rust loop + llama backend passes the
  16-task suite 16/16 on CUDA and ROCm. Frozen as `qwen7b-agent-v11.4`.
- **v11.5**: cleanup — the v10 Python package and `install.sh` are removed;
  the deploy path is Rust-only; the build no longer creates a pip venv for
  libclang. Frozen as `qwen7b-agent-v11.5`.
- Remaining: none for functionality. The v9 bridge stays as the test oracle;
  optional pure-Rust TTS is a future refinement.
