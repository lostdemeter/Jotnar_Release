# Freeze — `qwen7b-agent-v11.5`

Status: 2026-12-04. Tag `qwen7b-agent-v11.5`. Cleanup release: the v10 Python
package and deploy path are gone; the repository, installer, and deploy tool
are Rust-only. No Python exists at runtime or in the deploy path.

Extends `FREEZE_AGENT_V11_4.md`; requirements in `REQUIREMENTS_V11.md`;
dependency audit in `agent/DEPENDENCY_AUDIT_V11.md`.

## Removed

| item | was |
|---|---|
| `agent/src/jotnar_agent/` | the v10 Python agent package |
| `agent/install.sh` | the v10 Python installer |
| `agent/pyproject.toml` | the Python package definition |
| `agent/tests/` | Python tests |
| `agent/.gitignore` | Python build/egg-info rules |
| pip libclang fallback | build-time Python venv in `install_rust.sh` |

`agent/deploy_ssh.sh` is now Rust-only:

```sh
agent/deploy_ssh.sh --host HOST --backend rocm --rust-build
agent/deploy_ssh.sh --host HOST --backend cuda --rust-binary PATH
agent/deploy_ssh.sh --host HOST --bundle dist/<name>.tar.zst
```

The Python-only flags (`--model-path`, `--download-model`, `--tts`, `--stt`,
`--mcp`) are gone. `--rust` is accepted as a compatibility no-op.

## Build/deploy changes

- `install_rust.sh` requires system libclang (`LIBCLANG_PATH` or
  `libclang-dev`) and no longer creates a pip venv.
- CUDA toolkit discovery uses a generic `nvidia/cu*` lookup instead of a
  hard-coded `python3.12` path.
- `make_bundle.sh` discovers the CUDA runtime the same way.
- `agent/README.md` documents the Rust-only flow.

The only Python left in the repository is the frozen v9 bridge under
`bridge/qwen7b-l0-mlp/`, kept as the regression oracle.

## Host cleanup

| host | reclaimed |
|---|---|
| mintsession2 | **85 GB** (175 → 90 GB used): 18 GB v10 venv, 15 GB HF model, 12 GB bundles, 2 GB rust-src, 1.6 GB target, 2.2 GB old crate, 15 GB HF cache, 5.6 GB duplicate models, temp tests |
| Balrog | extracted bundle stages, test homes, Python Piper venv; offline `dist/` archives kept |

The installed mintsession2 agent was verified after cleanup:

```
doctor: backend=rocm, GGUF 5.44 GB, tts ready, stt ready
parity: 16/16
tasks --only calc_explain: PASS
```

## Results

| check | result |
|---|---|
| Rust tests | 15/15 |
| deterministic `parity` | 16/16 |
| LLM `tasks` (v11.4 binaries) | 16/16 CUDA / 16/16 ROCm |
| v9 planning oracle | **16/16** |
| deploy dry-run | Rust-only plan |
| scripts `bash -n` | pass |

## Remaining

- The v9 Python bridge stays as the test oracle.
- Optional: pure-Rust TTS (Kokoro/Candle) instead of ONNX Runtime + espeak.

## Hashes

| file | sha256 |
|---|---|
| `agent/deploy_ssh.sh` | `f168635573d29d8fa3280693c4d6d3492b11e2c7bd3b3d29c3c4c95496d1c756` |
| `agent/install_rust.sh` | `28d352e4e9c504786f565e675c642883094b9554f5389b9a78692083c09d1356` |
| `agent/make_bundle.sh` | `aeca6f8f70ee5e315399705facc70f80681fe8e3a33d3503236dbbbb3dfab6e5` |
| `agent/README.md` | `ece2e411633c9812446e3a9e76023db2c3062c61f4ff74dd63fffe0c9ab0bd45` |
| `REQUIREMENTS_V11.md` | `7213199fbc29d051290f67a5590bce55db0e4fd2fe09b7c4d09669124599ce6b` |
| `DEPENDENCY_AUDIT_V11.md` | `6f634a7675a898f2d56fe7938928a97d324bfee50fa8486c36ac65504f7acf8b` |

## Post-freeze patch (v11.5.1)

- Installers now pin `JOTNAR_BACKEND` in `rust.env`, so a CPU bundle reports
  `backend=cpu` even on a host with a GPU.
- Built and verified the CPU offline bundle (5.6 GB): install, doctor,
  selftests, `parity` 16/16, and a CPU `calc_explain` task (~89 s).
- This is the bundle intended for the fresh Linux Mint QEMU test (no GPU
  passthrough).

| file (v11.5.1) | sha256 |
|---|---|
| `agent/install_rust.sh` | `8550414cc2205dd05a364c13e2d415349d96c093605cb52f3ecb5d58a670bf85` |
| `agent/install_offline.sh` | `5b5ec299ec90fa91dcd33a910e8a096a9e50707f588cf4b0bb1d248a8fc65a62` |
| `DEPENDENCY_AUDIT_V11_5.md` | `ae845f6bf771802ef23ff786c9d1635bc09b791ff3d91257ab63a5cabc9abb3a` |
