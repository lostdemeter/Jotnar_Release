# jotnar-agent

Deployable Rust agent for the frozen Qwen2-7B stack. Python is not part of the
runtime or the deploy path.

## Layout

| file | purpose |
|---|---|
| `install_rust.sh` | one-command install: binary or `--build`, GGUF + whisper + voice, doctor, selftest, throughput, silent audio |
| `install_offline.sh` | the no-network installer shipped inside a bundle |
| `make_bundle.sh` | build a self-contained tarball (binary, GGUF, audio assets, `jotnar` runner, checksums) |
| `deploy_ssh.sh` | Rust-only SSH deploy: build on target, push a prebuilt binary, or `--bundle` |
| `DEPENDENCY_AUDIT_V11_5.md` | current dependency/language audit |

The agent crate is `crates/jotnar-agent-rs`. The frozen Python v9 bridge in
`bridge/qwen7b-l0-mlp/` remains only as the regression oracle; the v10 Python
package and `install.sh` were retired in v11.5.

## Install

```sh
# prebuilt (CUDA example)
./install_rust.sh --backend cuda \
  --binary ../target/release/jotnar-agent-rs \
  --lib-dir <llama-out>/lib --cuda-root /path/to/cuda \
  --gguf ~/models/qwen2-7b-instruct-q5_k_m.gguf

# from source (ROCm example)
ROCM_PATH=/opt/rocm-7.2.4 ./install_rust.sh \
  --backend rocm --build --gguf ~/models/qwen2-7b-instruct-q5_k_m.gguf
```

Source builds need `cargo`, `cmake`, and a system `libclang` (set
`LIBCLANG_PATH` if needed). There is no Python/pip fallback.

The installer copies the model and audio assets, writes the launcher, and runs:

- `doctor`
- llama selftest (`calc 2+2 -> 4`)
- 40 tok/s throughput gate (CUDA/ROCm)
- silent `say` → `transcribe` audio self-test

## Deploy over SSH

```sh
# build and install on the target
./deploy_ssh.sh --host mintsession2 --backend rocm --rust-build

# push a prebuilt binary
./deploy_ssh.sh --host balrog --backend cuda \
  --rust-binary ../target/release/jotnar-agent-rs

# offline bundle
./deploy_ssh.sh --host mintsession2 --bundle ../dist/<name>.tar.zst
```

`--gguf PATH` copies a model; `--gguf-download` lets the target download it;
`--no-model` skips it.

## Offline bundle

```sh
./make_bundle.sh --backend cuda \
  --gguf ~/models/qwen2-7b-instruct-q5_k_m.gguf \
  --whisper-model ~/models/ggml-small.bin \
  --tts-voice ~/.local/share/jotnar-tts/voices/en_US-lessac-medium.onnx \
  --jotnar-binary ../target/release/jotnar
```

The bundle carries the binary, GGUF, whisper model, Piper voice, the `jotnar`
listing runner, `install.sh`, and `SHA256SUMS`. The installer performs no
network access.

## Verify

```sh
jotnar-agent-rs doctor
jotnar-agent-rs parity          # deterministic 16-task tool check
jotnar-agent-rs tasks --gguf model.gguf   # LLM-driven 16 tasks
jotnar-agent-rs bench --gguf model.gguf --tokens 128 --min-tok-s 40
```

Fresh-OS VM test:

```sh
sudo apt-get install -y qemu-system-x86   # one-time
./qemu_mint_test.sh prepare               # ISO + disks (already prepared)
./qemu_mint_test.sh install               # boot Mint 22.3 over VNC
./qemu_mint_test.sh boot                  # after install
```

See `crates/jotnar-agent-rs/README.md` and
`bridge/qwen7b-l0-mlp/FREEZE_AGENT_V11_4.md`.
