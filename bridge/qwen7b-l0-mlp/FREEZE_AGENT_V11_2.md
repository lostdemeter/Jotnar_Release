# Freeze — `qwen7b-agent-v11.2`

Status: 2026-12-04. Tag `qwen7b-agent-v11.2`. Ports text-to-speech and
speech-to-text into the Rust binary, so the agent no longer needs Python for
any runtime capability.

Extends `FREEZE_AGENT_V11_1.md`; requirements in `REQUIREMENTS_V11.md`;
dependency audit in `agent/DEPENDENCY_AUDIT_V11.md`.

## What is frozen

| layer | version |
|---|---|
| `jotnar-agent-rs` | 0.11.0 |
| LLM inference | llama.cpp via `llama-cpp-2` |
| STT | `whisper-rs` 0.16 (whisper.cpp, CUDA / hipBLAS) |
| TTS | `piper-rs` 0.2 (vendored; `ort` rustls; espeak-ng) |
| WAV | `hound` |
| playback | `paplay` / `pacat` / `aplay` (optional) |
| tools | prior tools + `say`, `transcribe`, `audio_devices` |
| build fixes | culibos shim, `--exclude-libs,ALL`, short `CARGO_TARGET_DIR` |

## Results

| check | CUDA (3090 Ti) | ROCm (7900 XTX) |
|---|---|---|
| TTS → WAV | 1.36 s audio in 0.93 s | 1.61 s audio |
| STT | "Machines are alive." in 1.17 s | "Machines are alive." |
| llama + whisper same process | calc → 4, then STT | calc → 4, then STT |
| throughput | **145.0 tok/s** | **107.8 tok/s** |
| offline bundle | 6.3 GB, audio pass | 5.6 GB, `--bundle` audio pass |
| installer `--rust-build` | prebuilt pass | source build pass, 107.7 tok/s |
| Rust tests | 13/13 | 13/13 |
| frozen v9 suite | **16/16** | — |

Piper synthesis is stochastic; the audio self-test checks that the
transcript contains "alive" rather than an exact first phoneme (one run
transcribed "Rachines are alive.").

## Audio behavior

```sh
jotnar-agent-rs tool say '{"text":"Machines are alive.","output":"speech.wav"}'
jotnar-agent-rs tool transcribe '{"path":"speech.wav"}'
jotnar-agent-rs tool audio_devices
```

REPL: `/say TEXT`, `/transcribe PATH`, `/audio`. Playback is off by default
inside the tools/self-tests (`"play": false`).

## Dependency footprint

| metric | v11.1 | v11.2 |
|---|---:|---:|
| runtime crates (CUDA + audio) | 25 | **42** |
| total crates incl. build deps | 48 | **93** |
| CUDA binary | 3.5 MB | **62 MB** |
| ROCm binary | 84 MB | **108 MB** |
| CUDA bundle | 5.9 GB | **6.3 GB** |
| ROCm bundle | 5.1 GB | **5.6 GB** |
| Python at runtime | required for audio | **none** |

Audio adds `whisper-rs`/`whisper-rs-sys`, `piper-rs`, `ort`/`ort-sys`
(static ONNX Runtime), `espeak-rs`/`espeak-rs-sys`, `hound`, `ndarray`, and
the rustls/download chain (build time).

## Build notes

- `piper-rs` is vendored at `crates/jotnar-agent-rs/vendor/piper-rs`; its
  `ort` dependency uses `tls-rustls` so builds need no system OpenSSL.
- `whisper-rs-sys` links `culibos` unconditionally on Linux. `build.rs`
  creates an empty `libculibos.a` shim when the CUDA toolkit lacks it (ggml
  links cudart dynamically, so no culibos symbols are needed).
- whisper.cpp vendors ggml. `build.rs` adds `-Wl,--exclude-libs,ALL` so the
  static whisper symbols do not preempt llama's shared ggml; without it,
  llama graph construction aborts.
- espeak-ng's data compiler has a fixed path buffer. The installer builds
  with `CARGO_TARGET_DIR=~/.jotnar-target` (short path); a deep build dir
  truncates phoneme filenames and fails.
- The CUDA installer no longer needs an external shim or `RUSTFLAGS`.

## Hashes

| file | sha256 |
|---|---|
| `agent/install_rust.sh` | `0d23ecc276d8d8afe2d7db53c6ad8888fbe21c273c218294da30516f019721bf` |
| `agent/install_offline.sh` | `e75b9347043c993891149a5944465c6432f731f84266c3aace72bba612138a2b` |
| `agent/make_bundle.sh` | `18deb97a13a6b06d43643d08a1a63272b296b23d22910d18770ad31ea85bd0e8` |
| `crates/jotnar-agent-rs/Cargo.toml` | `30976e52fc5e61d9175fe5f4e7cb6e909ba00cbd4814ac5cef6f26a8a07c24d6` |
| `crates/jotnar-agent-rs/build.rs` | `3e017d726bd977af6506fefd2bf737b89d553189b6e995c4cc58b4af1c7c8bea` |
| `crates/jotnar-agent-rs/src/audio.rs` | `7ffbc5615ccc9abfc7a8b01f5074c95d0e652f8cc460f09b70da8f5fed2661fe` |
| `Cargo.lock` | `12fc67cb498be259875d3f863855211321fd20254fe3d9cdc2aa2bb20f035bc3` |
| `REQUIREMENTS_V11.md` | `40ba1d626e3f56a7d057415b903051619b04a7cbcd08bd1a6295f1654e61f5b3` |

## Not yet Rust / next

- `workspace_run`: replace Python execution with the Rust/Jotnar interpreter.
- `image`, `plot`, CSV/template tools (`image`, `plotters`, `csv`).
- Retire `agent/install.sh` and the v10 Python package from the deploy path;
  keep the v9 bridge only as the regression oracle.
- Optional: pure-Rust TTS (Kokoro/Candle) instead of ONNX Runtime + espeak.
