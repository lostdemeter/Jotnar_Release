# Freeze — `qwen7b-agent-v10`

Status: 2026-12-04. Tag `qwen7b-agent-v10`. Packages the frozen v9 bridge as
`jotnar-agent` with one-and-done install, backend auto-detect, and a terminal
REPL.

## What is frozen

| layer | version |
|---|---|
| package | `jotnar-agent` 10.0.0.dev0 |
| backend detect | ROCm / CUDA / MPS / CPU (`torch.version.hip` discriminator) |
| installer | `agent/install.sh` (local one-and-done) |
| SSH deploy | `agent/deploy_ssh.sh` (remote one-and-done) |
| commands | `doctor`, `run`, `repl`, `version` |
| loop | plan → execute → verify → reflect (extracted from v9) |
| tools | v9 tools + `say`, `transcribe`, `audio_devices` |
| ROCm stack | torch 2.5.1+rocm6.2, transformers 5.18.0, accelerate 1.10.1, numpy 1.26.4 |
| CUDA stack | PyPI torch (backend-managed), same transformers/accelerate/numpy pins |
| v9 bridge | unchanged and still frozen |

## Results

| check | result |
|---|---|
| `doctor` on Balrog (CUDA) | RTX 3090 Ti, 25.26 GB, model 15.24 GB, fit ok |
| `doctor` on mintsession2 (ROCm) | RX 7900 XTX, 25.75 GB, TTS + STT ready |
| one-and-done SSH deploy | fresh v10 venv, model reused, doctor green |
| `run` on Balrog | calc → 3136 |
| `run` on mintsession2 | calc → 4 |
| REPL model turn on both | calc → 6, summary written |
| REPL commands | `/help`, `/tools`, `/doctor`, `/audio`, `/workspace`, `/reset` |
| silent `/say` → `/transcribe` | 1.5 s WAV → **“Machines are alive.”** |
| v9 bridge suite | **16/16** (unchanged; v10 packages it) |

## Install

```sh
./agent/install.sh --tts --stt
./agent/install.sh --backend rocm
./agent/install.sh --cpu --no-model
./agent/install.sh --dry-run
```

It detects the backend, creates `~/.local/share/jotnar-agent/venv`, installs
the right torch wheel + constraints, deps, assets, `config.env`, and the
`~/.local/bin/jotnar-agent` launcher.

## Deploy over SSH

```sh
./agent/deploy_ssh.sh --host mintsession2 --tts --stt
./agent/deploy_ssh.sh --host mintsession2 --backend rocm
./agent/deploy_ssh.sh --host mintsession2 --no-model
./agent/deploy_ssh.sh --host mintsession2 --dry-run
```

It probes the remote GPU, picks the backend, reuses an existing remote model or
copies the local 15 GB snapshot, runs `install.sh` remotely, and prints
`doctor`.

## Use

```sh
jotnar-agent doctor
jotnar-agent run --goal "Use calc to compute 2+2." --tools calc
jotnar-agent repl
```

REPL commands: `/help`, `/quit`, `/doctor`, `/backend`, `/tools`,
`/say [--play] TEXT`, `/transcribe PATH`, `/audio [HOST]`, `/workspace [PATH]`,
`/memory`, `/reset`. TTS/STT tests are silent unless `--play`.

## Hashes

| file | sha256 |
|---|---|
| `pyproject.toml` | `3274b6b79d83eeee033f7e9c4bd5d4b197ed25c3405e15e189e9249dc3632b89` |
| `install.sh` | `ce3158c8a40ea49d3468212f672bda61cd75c27834070cae6653af0dc8e2c1c7` |
| `deploy_ssh.sh` | `32c9e2b79d876aa1943dd8253c9f4a5de4ac5b17103a28455e91c174c1c327e3` |
| `README.md` | `279ea6de336d6ad4112e854c11ad0d8b51b365974ba45b5900ccdbda0d9a13b0` |
| `__init__.py` | `514e14c5467c12733ee3c4411915bdfca7414c3d950e047d6cb00b2371852924` |
| `cli.py` | `19721d1e1146d76a2c833a748513633f4b706e57e387df0b602cc7d217d788b7` |
| `doctor.py` | `75d16a09337e84ae1e9c84c6ac7cf5532625ca9020b733c2fb8189b3ebefeb84` |
| `runtime.py` | `ead829e77fcb0dbd62ea1bc7e70c649fe4bec3fb9bb658b8904db6fa592284ec` |
| `generate.py` | `d20f5cbd0e3acfeb489b3cd31287e381ef3d9b16c4c701dee4c4c6c28fb51a86` |
| `loop.py` | `7055858f53f9f14f63e82e26adfb217cf549398ffaf5d660766ccc041031df39` |
| `repl.py` | `a041daf8500dc175423c40c1a28ea47c477dd787609e85c1c2671476b3b019b6` |
| `protocol.py` | `a6aebf2521891550d077cb691c96aeb8a3083d4c341b8258dc726e24c941888a` |
| `model_lane.py` | `27828f8898c4124f018b96816e25ac9a89557338d205cedc2f42fb95909c0de2` |
| `stt_transcribe.py` | `c2bc06f5db2589b8885abf7ffbd4a1c86472fcb783624f116065befae07e977d` |

## Caveats

- The v10 loop keeps cycle summaries but omits v9's hierarchical compaction,
  prune/rotate, and metrics. The core plan/execute/verify/reflect behavior is
  extracted; those memory maintenance steps are a follow-up.
- The one-and-done **install** was validated on ROCm. The CUDA installer uses
  the same code path but was exercised via Balrog's system torch for `run`/`repl`,
  not a fresh CUDA venv.
- CPU/MPS are detected and selectable but were not GPU-tested.
- Model assets are not bundled; the installer copies the local snapshot or
  downloads it.
- `transformers==5.18.0` / `accelerate==1.10.1` are pinned because newer
  transformers requires torch ≥ 2.6 and breaks the ROCm 2.5.1 wheel.
- The installer writes Python include paths to `config.env`;
  Triton may otherwise fail to compile `cuda_utils` on hosts without system
  Python headers.
- `run`/`repl` planner reliability is model-dependent; malformed planner JSON
  still surfaces as a protocol error.
- `say`/`transcribe` are silent by default in tests; `--play` opts in.

## Tag map

| tag | meaning |
|---|---|
| `qwen7b-agent-v8` | + opt-in Piper TTS + audio devices + ROCm deploy |
| `qwen7b-agent-v9` | + faster-whisper STT + silent tests |
| **`qwen7b-agent-v10`** | packaged `jotnar-agent`: installer, auto-detect, run, REPL |
| `qwen7b-geo-gate-v1` | separate geometric-training lane |
