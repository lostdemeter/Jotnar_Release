# Freeze — `qwen7b-agent-v11.1`

Status: 2026-12-04. Tag `qwen7b-agent-v11.1`. Adds self-contained, offline
deployment of the frozen v11 Rust core: a bundle that installs with no
downloads and no network.

Extends `FREEZE_AGENT_V11.md`; requirements in `REQUIREMENTS_V11.md`.

## What is frozen

| layer | version |
|---|---|
| `jotnar-agent-rs` | 0.11.0 (unchanged from v11) |
| bundle builder | `agent/make_bundle.sh` |
| offline installer | `agent/install_offline.sh` |
| SSH bundle deploy | `agent/deploy_ssh.sh --bundle PATH` |
| CUDA bundle | binary + GGUF + llama/ggml + cudart/cublas/cublasLt |
| ROCm bundle | static binary + GGUF; host ROCm runtime |
| integrity | `SHA256SUMS` verified before install |

## Results

| check | result |
|---|---|
| CUDA bundle archive | 5.9 GB `tar.zst`; offline install pass |
| CUDA offline doctor | `format=gguf`, 5.44 GB, fit ok |
| CUDA offline selftest | `calc 2+2 -> 4` |
| CUDA offline throughput | **145.4 tok/s** (≥ 40) |
| ROCm bundle archive | 5.1 GB `tar.zst`; offline install pass on mintsession2 |
| ROCm offline throughput | **108.1 tok/s** (≥ 40) |
| `deploy_ssh.sh --bundle` | mintsession2: extract + offline install + **107.8 tok/s** |
| checksum gate | `sha256sum -c` before any install step |
| network use in bundle | none: no `curl`, `wget`, `pip`, `cargo`, or `apt` |

## Bundle layout

```
jotnar-agent-v0.11.0-linux-x86_64-<backend>/
  bin/jotnar-agent-rs
  lib/                     # CUDA: llama/ggml + cudart/cublas; ROCm: if shared
  models/qwen2-7b-instruct-q5_k_m.gguf
  install.sh               # offline installer
  bundle.env               # backend, version, model, ROCm lib
  SHA256SUMS
```

## Build and deploy

```sh
# build (internet allowed at build time)
agent/make_bundle.sh --backend cuda \
  --gguf ~/models/qwen2-7b-instruct-q5_k_m.gguf

agent/make_bundle.sh --backend rocm \
  --binary <rocm-binary> \
  --gguf ~/models/qwen2-7b-instruct-q5_k_m.gguf \
  --rocm-lib /opt/rocm-7.2.4/lib

# deploy the archive; remote downloads nothing
agent/deploy_ssh.sh --host mintsession2 --bundle dist/<name>.tar.zst

# or install locally on the target
JOTNAR_HOME=... JOTNAR_BIN=... ./install.sh
```

## Host dependency

The GPU kernel driver is the only host-provided dependency. The CUDA bundle
carries the CUDA userspace it needs; the ROCm bundle uses the host
`/opt/rocm-7.2.4` runtime that the driver installation already provides.

## Not in the Rust-core bundle

- TTS/STT (still the v10 Python sidecar; `REQUIREMENTS_V11.md` A4).
- `workspace_run`, image/plot/CSV/audio tools.

## Hashes

| file | sha256 |
|---|---|
| `agent/make_bundle.sh` | `a0d98028118c379191b80205c33beca094b8eddbb16eb62737a4cbbc99f01c37` |
| `agent/install_offline.sh` | `3bc8cf3970e9a8c8d9b7ce2bce475353a7e9206f88fbe13423d02ae889f1eb6e` |
| `agent/deploy_ssh.sh` | `d7027f8ae37ec278ae91522eb9c7fca904510bf8b021c7f8820527e0c4de2d5c` |
| `REQUIREMENTS_V11.md` | `9ac429d15c9335e566f8b75cbd020961808af917865c9d680f586ae7c6551f6a` |
| model GGUF | `7aeb11bb9b36d47625bd61514a3ac085826537144b375bb1d66b42738127e425` |

## Next

- Port TTS/STT to Rust (whisper.cpp/whisper-rs + Piper/ONNX) and fold the
  voice/whisper assets into the bundle, removing the Python sidecar.
- Port `workspace_run` and the remaining tools.
- Compare the GGUF backend against v10 on free-form tasks.
