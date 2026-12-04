# v10 plan — deployable package, auto-detect, terminal REPL

Status: 2026-12-04. Investigation for v10. v9 is the frozen hand-built stack;
v10 turns it into something installable and interactive.

## Goal

One-and-done install (local or over SSH), automatic backend selection
(ROCm/HIP, CUDA, or CPU), and a terminal REPL that does not depend on Hermes or
another agent runtime.

## What exists today

- **No Python packaging.** The bridge is a flat directory of scripts. The repo
  root is a Rust workspace (`Cargo.toml`); there is no `pyproject.toml`,
  `setup.py`, or `requirements.txt` for the agent.
- **The agent loop is monolithic.** `prompt_loop.py` is a ~580-line CLI with
  queue/chain/agent modes; the plan/execute/verify/reflect loop lives inline in
  `main()`. A REPL needs that extracted.
- **Hermes is not imported by the core.** References are confined to
  `supervisor.py`, `pipeline_supervisor.py`, `job_runner.py`, and
  `provider-snippet.yaml` (external orchestration). The agent itself is
  self-contained.
- **Backends are already proven**: CUDA on Balrog (RTX 3090 Ti), ROCm on
  mintsession2 (RX 7900 XTX), CPU fallback works.
- **Current tools**: workspace, verify, plot/image, data, templates, memory,
  `say`, `transcribe`, `audio_devices`. Dependencies: torch, transformers,
  accelerate, numpy, safetensors, Pillow, matplotlib, piper-tts,
  faster-whisper, optional mcp.

## Package layout

```text
agent/
  pyproject.toml
  install.sh
  deploy_ssh.sh
  src/jotnar_agent/
    __init__.py
    __main__.py          # `python -m jotnar_agent`
    cli.py               # console_scripts: jotnar-agent
    doctor.py            # backend/model/asset report
    runtime.py           # backend detect + model load
    loop.py              # extracted plan/execute/verify/reflect
    repl.py              # terminal REPL
    prompts.py
    memory.py
    sandbox.py
    assets.py            # model/voice/whisper download + verify
    tools/
      base.py
      workspace.py
      verify.py
      media.py           # plot/image
      audio.py           # say/transcribe/audio_devices
      data.py            # csv_stats/templates
```

Keep the v9 bridge directory intact as the frozen reference; v10 moves the code
into a package and updates imports. The old CLI stays as `jotnar-agent run` so
existing scripts keep working.

## Backend auto-detection

At install and at runtime:

```text
if torch.version.hip:        rocm   (AMD gfx…)
elif torch.cuda.is_available: cuda  (NVIDIA)
elif torch.backends.mps:      mps    (Apple; optional)
else:                         cpu
```

`jotnar-agent doctor` reports: OS/arch, Python, torch build, backend, GPU name,
VRAM, model path, TTS/STT availability, sandbox, audio sinks.

Validated on the two hosts:

```text
balrog        torch 2.14.1+cu130    hip=None              cuda=True   RTX 3090 Ti
mintsession2  torch 2.5.1+rocm6.2   hip=6.2.41133-dd7f…   cuda=True   RX 7900 XTX
```

Both report `cuda=True`, so `torch.version.hip` is the reliable discriminator
(and `nvidia-smi` / `rocminfo` / `/dev/kfd` confirm it without torch).

Installer mapping:

| detected | torch wheel |
|---|---|
| NVIDIA | CUDA wheel (driver-derived; default cu124/cu126) |
| AMD | `torch==2.5.1+rocm6.2` from the ROCm index (tested) |
| CPU | `torch` from the CPU index |
| Apple | default wheel with MPS |

A constraints file pins torch so a later `pip install` cannot replace the ROCm
wheel with CUDA (this already happened once).

### VRAM guard

Qwen2-7B fp16 needs ~16 GB. `doctor`/`run` checks VRAM:

- ≥ 20 GB: 7B fp16 on GPU.
- 12–19 GB: warn; offer CPU or a smaller model.
- < 12 GB or no GPU: CPU (slow) or a smaller model.

Do not silently fall back; print the decision and the reason.

## Installer (`install.sh`)

One command:

```sh
./install.sh                 # auto-detect backend, venv, assets, smoke
./install.sh --backend rocm  # force
./install.sh --cpu
./install.sh --no-model      # use an existing HF cache
./install.sh --tts --stt
```

Steps:

1. Detect OS/arch, Python ≥ 3.10, `python3-venv`, `bubblewrap`.
2. Create `~/.local/share/jotnar-agent/venv`.
3. Install the package with the right torch index + constraints.
4. Fetch assets:
   - Qwen2-7B-Instruct (download, or `--model-path` / existing HF cache).
   - Piper `en_US-lessac-medium` voice if `--tts`.
   - Warm faster-whisper `small` if `--stt`.
5. Install `~/.local/bin/jotnar-agent` launcher.
6. `jotnar-agent doctor` + a silent `selftest` (TTS→STT round-trip with
   `--no-play`).

Everything is idempotent; `--force` rebuilds.

## SSH deploy (`deploy_ssh.sh`)

```sh
./deploy_ssh.sh --host mintsession2
./deploy_ssh.sh --host mintsession2 --backend rocm --tts --stt
```

1. Probe the remote: OS/arch, Python, GPU vendor (`lspci`, `rocminfo`,
   `nvidia-smi`), disk.
2. Rsync the package to a staging dir.
3. Run `install.sh` remotely.
4. Optionally `rsync -aL` the model from the local HF cache (much faster than
   re-downloading).
5. Run the remote `doctor` + `selftest`.

This generalizes `deploy_mintsession2.sh`; the v9 script becomes a thin wrapper
or is replaced.

## Terminal REPL

```sh
jotnar-agent repl
jotnar-agent repl --backend auto --tts --stt --workspace ~/agent-ws
```

```
jotnar> /help
jotnar> /doctor
jotnar> summarize data.csv and make a plot
jotnar> /say hey Marty, don't freak out. Machines are alive.
jotnar> /transcribe sample.wav
jotnar> /quit
```

- Load the model once; stream tokens.
- Plain line = a goal; run plan → execute → verify → reflect and print the
  summary.
- Commands: `/help`, `/quit`, `/clear`, `/tools`, `/tool NAME JSON`,
  `/say`, `/transcribe`, `/audio`, `/doctor`, `/backend`, `/workspace`,
  `/memory`, `/reset`.
- Use stdlib `readline` for history/editing; no `prompt_toolkit` dependency.
- Ctrl-C cancels the current turn, not the process.
- No Hermes, no gateway, no Zero Claw dependency; the REPL is the front end.

## Dependencies

| group | packages |
|---|---|
| core | torch (backend-managed), transformers, accelerate, numpy, safetensors, Pillow, matplotlib |
| `[tts]` | piper-tts |
| `[stt]` | faster-whisper |
| `[mcp]` | mcp |
| system | bubblewrap (optional), PulseAudio/ALSA |

The installer owns the torch wheel; `pyproject.toml` takes it as a dependency
but the install command chooses the index and constraints.

## Milestones

1. **v9 freeze** — current stack (done separately).
2. Package skeleton + `doctor` + backend detection.
3. Extract the agent loop; `jotnar-agent run` parity with `prompt_loop.py`.
4. REPL.
5. Local `install.sh`.
6. `deploy_ssh.sh`; run it against mintsession2.
7. `qwen7b-agent-v10` freeze.

## Open questions

- Package/distribution name: `jotnar-agent` vs `qwen7b-agent`.
- Model distribution: download from HF vs copy from a cache vs require the
  user to supply it.
- Default CUDA wheel (cu124 vs cu126) and driver probing.
- Whether to support macOS/MPS in v10 or Linux-only.
- Keep the flat v9 scripts as the frozen reference, or fully replace them.
- How much of the Hermes/MCP surface to preserve as optional adapters.

## Non-goals for v10

- 8-bit quantization / low-VRAM support (separate experiment; ROCm bitsandbytes
  is not reliable).
- Live microphone capture / streaming conversation (still prerecorded STT).
- A GUI.

## Slice 2 status (done)

- `install.sh`: backend detect, venv, torch index + constraints, deps, assets,
  config.env, launcher, doctor.
- `deploy_ssh.sh`: remote probe, backend choice, package sync, model copy,
  remote install, doctor.
- Validated end-to-end on mintsession2: fresh v10 venv, ROCm
  `2.5.1+rocm6.2`, RX 7900 XTX, model 15.24 GB, TTS + STT ready.
- Next: extract the loop/tools and add the REPL.

## Slice 1 status (done)

- `agent/` package skeleton with `pyproject.toml`, console script, unit tests.
- `jotnar-agent doctor` / `version`.
- Backend detect + VRAM/model fit + TTS/STT/sandbox/audio report.
- Verified on Balrog (CUDA, 3090 Ti) and mintsession2 (ROCm, 7900 XTX).
- `pip install --no-deps ./agent` installs the console script.

## Slice 3 status (done)

- Extracted the plan → execute → verify → reflect loop into
  `jotnar_agent/loop.py`.
- Added `jotnar-agent run` and the streaming `jotnar-agent repl`.
- Packaged `protocol.py` (tools, memory, prompts), `model_lane.py`
  (fp32 residual lane), `generate.py`, `stt_transcribe.py`.
- Pinned `transformers==5.18.0` and `accelerate==1.10.1`; transformers 5.26
  requires torch >= 2.6 and breaks the ROCm 2.5.1 wheel.
- Installer writes Python include paths to `config.env` (Triton/Python.h).
- Validated on Balrog (CUDA source tree): `run` and a model-loaded REPL turn.
- Validated on mintsession2 (ROCm, installed): doctor, `run`, REPL turn, and
  silent `/say` → `/transcribe` (`"Machines are alive."`).
- v10 is frozen as `qwen7b-agent-v10`.

## Post-v10 patch (v10.1)

- Restored hierarchical compaction/prune/rotate/metrics in `jotnar_agent/loop.py`
  with CLI flags: `--compact-every`, `--compact-batch`, `--max-level`,
  `--prune`, `--prune-every`, `--no-archive`, `--archive-max-mb`, `--metrics`,
  `--continue-if-empty`.
- Verified on Balrog: `L0 x1 -> L1` compaction, 1 covered record pruned to the
  archive, 2 metrics rows; memory file has `cycle_summary` L0 + `epoch_summary`
  L1.
- Fresh CUDA install validated in an isolated home: driver 595.99,
  torch 2.15.0+cu132, RTX 3090 Ti, TTS/STT ready, `run` calc -> 4.
- Triton may still print a non-fatal Python.h probe warning on Balrog; the run
  succeeds.
- Tag `qwen7b-agent-v10.1`.

## v11 Rust agent (frozen 2026-12-04, tag `qwen7b-agent-v11`)

- `crates/jotnar-agent-rs`: Rust CLI shell with `doctor`, the pure tools,
  a tool REPL, the plan/execute/verify/reflect loop, JSONL memory with
  hierarchical compaction/prune/metrics, and `echo`/`scripted` backends.
- `llama-cpp-2` GGUF backend (`llama`/`cuda`/`rocm` features), Qwen2-7B
  Q5_K_M. CUDA: 3090 Ti, ~2.6 s for a calc turn. ROCm: RX 7900 XTX, ~5.5 s.
- CUDA uses a shared llama build (`LLAMA_BUILD_SHARED_LIBS=1`) because static
  cudart needs `culibos`; the binary needs the build libs on
  `LD_LIBRARY_PATH`. ROCm uses a static build; `build.rs` adds `-no-pie`
  because the static HIP libs are non-PIC; runtime needs `/opt/rocm-7.2.4/lib`.
- `agent/install_rust.sh`: prebuilt or `--build` install, backend detection,
  GGUF copy/download, launcher with `LD_LIBRARY_PATH`, doctor + llama selftest.
- `agent/deploy_ssh.sh --rust [--rust-build]`: sync crate/binary, copy/reuse
  the GGUF, run the remote installer, print doctor.
- `bench`: decode throughput gate. CUDA 146.3 tok/s, ROCm 107.9 tok/s
  (128 tokens, greedy; required >= 40). The installer runs a 64-token gate.
- Verified: prebuilt CUDA install on Balrog; remote ROCm build/install on
  mintsession2; both doctor + selftest `calc -> 4`; Rust tests 13/13; frozen
  v9 suite 16/16 after each refactor; silent TTS -> STT "Machines are alive."
- Requirements: `REQUIREMENTS_V11.md`; record: `FREEZE_AGENT_V11.md`.
- Still missing: `workspace_run` (needs a `python3` tool runtime), image/audio/
  plot tools, and parity comparison against v10 on free-form tasks.

## v11.1 offline bundles (frozen 2026-12-04, tag `qwen7b-agent-v11.1`)

- `agent/make_bundle.sh` builds a self-contained tarball: Rust binary, GGUF,
  CUDA llama/ggml + cudart/cublas libs, offline installer, `SHA256SUMS`.
- `agent/install_offline.sh` uses no network commands; verifies checksums,
  installs, then runs doctor + selftest + 40 tok/s gate.
- `agent/deploy_ssh.sh --bundle PATH` copies/extracts the archive and runs the
  offline installer on the remote host.
- Verified: CUDA 5.9 GB archive offline install 145.4 tok/s; ROCm 5.1 GB
  archive on mintsession2 108.1 tok/s; `deploy_ssh.sh --bundle` 107.8 tok/s.
- Host dependency: GPU kernel driver only (CUDA userspace bundled; ROCm uses
  host `/opt/rocm-7.2.4`).
- Audio is not in the Rust-core bundle; v10 sidecar until the Rust audio port.

## v11.2 audio in Rust (frozen 2026-12-04, tag `qwen7b-agent-v11.2`)

- STT: `whisper-rs` (whisper.cpp, CUDA/hipBLAS), GGML small model.
- TTS: `piper-rs` (vendored, `ort` rustls + espeak-ng), existing Piper voice.
- Tools: `say`, `transcribe`, `audio_devices`; WAV via `hound`; playback via
  `paplay`/`pacat`/`aplay`.
- Build fixes: `libculibos.a` shim for the pip CUDA toolkit;
  `-Wl,--exclude-libs,ALL` so whisper's static ggml does not preempt llama's
  shared ggml; short `CARGO_TARGET_DIR` for espeak-ng's path buffer.
- Verified: CUDA 145.0 tok/s + audio; ROCm 107.8 tok/s + audio; remote
  `--rust-build` 107.7 tok/s + audio; 6.3/5.6 GB offline bundles; silent
  TTS→STT smoke test contains "alive"; v9 suite 16/16.
- Runtime dependencies: 42 crates with `cuda,stt,tts` (93 incl. build deps);
  binaries 62 MB CUDA / 108 MB ROCm. Python is no longer required at runtime.
- Freeze: `FREEZE_AGENT_V11_2.md`.

## v11.3 full Rust tool parity (frozen 2026-12-04, tag `qwen7b-agent-v11.3`)

- Native `plot` (840x540 PNG) and `image` ops via the pure-Rust `image` crate.
- Native `csv_stats` and all v10 templates (`csv_mean`, `csv_group_mean`,
  `csv_plot`, `csv_filter`, `json_summary`, `text_upper`, `sum_numbers`,
  `text_wordcount`) via `csv` + `serde_json`.
- `workspace_run` is a **Jotnar listing runner** (Rust `jotnar` binary,
  `$JOTNAR_HOME/bin/jotnar`, `JOTNAR_JOTNAR_BIN`). Python is rejected.
- `jotnar-agent-rs parity`: deterministic 16-task tool check; 16/16 on CUDA,
  ROCm, and both offline bundles.
- Verified: CUDA 144.4 tok/s, ROCm 107.9 tok/s, audio pass, Rust tests 15/15,
  v9 planning suite 16/16.
- Dependencies: 59 runtime crates with `cuda,stt,tts` (108 incl. build);
  binaries 63 MB CUDA / 109 MB ROCm + 6.8 MB runner; bundles 6.4/5.6 GB.
- Freeze: `FREEZE_AGENT_V11_3.md`.

## v11.4 LLM-driven parity (frozen 2026-12-04, tag `qwen7b-agent-v11.4`)

- `jotnar-agent-rs tasks --gguf PATH` runs the 16 v9 goals through the Rust
  loop + llama backend, with Jotnar/native replacements for the two Python
  code tasks.
- **16/16 CUDA**, **16/16 ROCm**, and **16/16 from both offline bundles**.
- Loop fixes: plot `expr` planning rule/example, planner tokens 512,
  summary tokens 512, and concrete verify-subgoal replacement derived from
  the goal.
- Verified: deterministic parity 16/16, Rust tests 15/15, v9 planning suite
  16/16, CUDA 144.6 tok/s, ROCm 108.0 tok/s, audio pass.
- Freeze: `FREEZE_AGENT_V11_4.md`.

## v11.5 cleanup (frozen 2026-12-04, tag `qwen7b-agent-v11.5`)

- Removed the v10 Python package (`agent/src/jotnar_agent`), `agent/install.sh`,
  `pyproject.toml`, Python tests, and the agent-local `.gitignore`.
- `agent/deploy_ssh.sh` is Rust-only: build on target, prebuilt binary, or
  offline bundle. Python model/venv flags are gone.
- `install_rust.sh` no longer creates a pip/libclang venv; it requires system
  libclang (`LIBCLANG_PATH` or `libclang-dev`) and generalizes CUDA discovery.
- `make_bundle.sh` discovers the CUDA runtime without a hard-coded
  `python3.12` path.
- Host cleanup: mintsession2 reclaimed 85 GB (18 GB v10 venv, 15 GB HF model,
  12 GB bundles/build caches, duplicate models); Balrog removed test homes,
  extracted bundle stages, and the Python Piper venv. Offline archives kept.
- Verified after cleanup: mintsession2 doctor + parity 16/16 + LLM
  `calc_explain`; Rust tests 15/15; v9 oracle 16/16.
- Freeze: `FREEZE_AGENT_V11_5.md`.
