# Freeze — `qwen7b-agent-v8`

Status: 2026-12-04. Tag `qwen7b-agent-v8`. Builds on `qwen7b-agent-v7`.

v8 adds the opt-in text-to-speech tool (`say`), `audio_devices`, selectable
playback host/sink, and a reproducible **ROCm deployment** to `mintsession2`
(AMD RX 7900 XTX). `say` is opt-in, so the v7 default prompt and suite are
unchanged.

## What is frozen

| layer | version |
|---|---|
| model lane | fp16 body + fp32 residual/norm + fp32 head + fp16 KV, greedy |
| protocol | JSON plan / execute / verify / reflect; loop-owned todo |
| memory | L0/L1/L2+, root consolidation, prune/archive, rotation |
| tools | v7 tools + `say`, `audio_devices` (enabled by `--tts`) |
| TTS | Piper 1.9.0, `en_US-lessac-medium`, 22.05 kHz mono 16-bit |
| audio | local or SSH host, selectable PulseAudio sink |
| deploy | `deploy_mintsession2.sh`, ROCm torch 2.5.1+rocm6.2 |
| task suite | **16/16** |

## New in v8

- **`say`** — synthesize text to a workspace WAV; optional playback; returns
  path, duration, sample rate, and `played`.
- **`audio_devices`** — list sinks, sources, and cards locally or over SSH.
- **Selectable playback** — `host` / `sink` args plus `QWEN_TTS_HOST` /
  `QWEN_TTS_SINK`; the model can stay on the GPU box and play on the speaker
  box.
- **`audio` verify check** — duration, sample rate, channels, sample width.
- **ROCm deploy** — the bridge, model snapshot, Piper voice, and pinned Python
  env are provisioned to `mintsession2` from Balrog.

## Frozen results

| check | result |
|---|---|
| v7 task suite (re-run on v8) | **16/16** |
| TTS on Balrog | 3.216 s, 22.05 kHz, `played: true` |
| TTS on mintsession2 | 3.007 s, `played: true` |
| agent end-to-end on mintsession2 | planner called `say`, 3.204 s, `played: true` |
| Qwen2-7B on RX 7900 XTX | **15.23 GB** VRAM, generated "…Paris…" |
| deploy from Balrog | provision + sync + smoke pass |

## ROCm / HIP target

- Inference runs on **ROCm** with `torch 2.5.1+rocm6.2` on `gfx1100`
  (Radeon RX 7900 XTX), `transformers 5.18.0`.
- `accelerate 1.10.1` is pinned: 1.16 requires torch ≥ 2.6.
- `numpy 1.26.4` is pinned.
- hipBLASLt is unsupported on Navi 31; torch falls back to hipBLAS. Flash /
  memory-efficient attention is experimental; `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1`
  is optional.
- Jotnar's HIP codegen (`src/codegen/hip.rs`) and the GPU runner are a
  **separate lane**; this freeze covers the agent inference target, not emitted
  HIP kernels.

## Deploy

Balrog is the source of truth; `mintsession2` is disposable.

```sh
./bridge/qwen7b-l0-mlp/deploy_mintsession2.sh
PLAY=1 ./bridge/qwen7b-l0-mlp/deploy_mintsession2.sh   # also play the test
FORCE_VENV=1 ./bridge/qwen7b-l0-mlp/deploy_mintsession2.sh
FORCE_MODEL=1 ./bridge/qwen7b-l0-mlp/deploy_mintsession2.sh
```

The script provisions `python3.12-venv`, the ROCm venv, the 15 GB model
snapshot, the bridge, and the Piper voice, then runs the GPU/TTS/audio smoke.
It repairs a CUDA torch if a later `pip install` swapped it in.

## Hashes

| file | sha256 |
|---|---|
| `agent_protocol.py` | `e0ad5f11bff8558c398b560eb6bd8789f73466ea1f0d78760bfa09ea30e2c31e` |
| `prompt_loop.py` | `73bcb74aa3984dbeb5dc20a71b33623373bbb43b12c7b9b90fc2fb886091a869` |
| `mcp_server.py` | `fe16ec8954f7d8883c33536dffa5161d9a3fa79a052edc98f53eeb7d462be7a0` |
| `tts_test.py` | `ea70c331245b1e760fec95a4512c7ef95cd29f6eae1e4fbb916367f5bea92a9b` |
| `deploy_mintsession2.sh` | `d6d5859e2b075e0787615dc01fc9356b447626e4972f2ae079f960a3fdf836ac` |
| `TTS.md` | `caee20164dce1a4de7f46c14168c31a6a0f5ed3f68b52030043cca45067f23d8` |
| `MINTSESSION2.md` | `1e0b58dda7435a1fbf6eb7926c54609b061ad1e1b3372396bc8171ae23f1089e` |
| `SANDBOX.md` | `43941d771827a6dcf86ade7b0214f21ce265776f6fa8e56a7e4b30e7a88ae3ac` |
| `WORKSPACE_VERIFY.md` | `51322cef01742341e9b6246e738bcc7043e6d84be31cfc0516fa16a3c12b1769` |
| `AGENT_PROTOCOL.md` | `d7e73bdadf780b96844d131be37b50ec8f585645c030b77a424593ae19fe94f0` |

## Reproduce

```sh
export TMPDIR=/tmp/opencode/tmp
export TRITON_CACHE_DIR=/tmp/opencode/triton_cache
export CPATH=$HOME/.local/pydev/include/python3.12:$HOME/.local/pydev/include
export CPLUS_INCLUDE_PATH=$CPATH

python3 bridge/qwen7b-l0-mlp/agent_tasks.py          # 16/16
python3 bridge/qwen7b-l0-mlp/tts_test.py             # speaks the line
./bridge/qwen7b-l0-mlp/deploy_mintsession2.sh        # provision + smoke
```

## Caveats

- `mintsession2` is treated as ephemeral. The deploy script is the recovery
  path; nothing critical lives only there.
- `played: true` is pipeline-level. The user confirmed the line-out is audible.
- No microphone or speech-to-text yet. `audio_devices` lists the analog input
  and the sink monitor.
- A future `pip install` can replace the ROCm torch with a CUDA build; the
  deploy script detects and repairs that.
- The 17 tok/s figure from the short agent run is not a throughput benchmark.

## Tag map

| tag | meaning |
|---|---|
| `qwen7b-fp32-head-v1` | full-forward fp32-head lane |
| `qwen7b-cache-resid-v1` / `v1.1` | cache + fp32 residual lane / + stress |
| `qwen7b-agent-v1` | protocol + memory + plot/image, 5/5 |
| `qwen7b-agent-v2` | + workspace + verify, 8/8 |
| `qwen7b-agent-v3` | + bubblewrap sandbox, 8/8 |
| `qwen7b-agent-v4` | + MCP + data/templates + auto-verify, 11/11 |
| `qwen7b-agent-v5` | + syntax preflight + failed-tool repair, 12/12 |
| `qwen7b-agent-v6` | + template coverage, 16/16 |
| `qwen7b-agent-v7` | + stdlib gate + verify details + φ probe, 16/16 |
| **`qwen7b-agent-v8`** | + opt-in Piper TTS + audio devices + ROCm deploy, 16/16 |
| `qwen7b-geo-gate-v1` | separate geometric-training lane (VJP + gate) |
