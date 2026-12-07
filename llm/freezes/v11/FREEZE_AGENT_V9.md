# Freeze — `qwen7b-agent-v9`

Status: 2026-12-04. Tag `qwen7b-agent-v9`. Builds on `qwen7b-agent-v8`.

v9 adds speech-to-text (`transcribe`, faster-whisper), makes TTS tests silent
by default, and teaches the deploy script to install/warm STT. The v7/v8 tool
surface and suite are unchanged by default; `say` and `transcribe` remain
opt-in (`--tts`, `--stt`).

## What is frozen

| layer | version |
|---|---|
| model lane | fp16 body + fp32 residual/norm + fp32 head + fp16 KV, greedy |
| protocol | JSON plan / execute / verify / reflect; loop-owned todo |
| memory | L0/L1/L2+, root consolidation, prune/archive, rotation |
| tools | v8 tools + `transcribe` (STT) |
| TTS | Piper 1.9.0, `en_US-lessac-medium`, silent by default in tests |
| STT | faster-whisper 1.2.1, CTranslate2 CPU int8, `small` default |
| deploy | `deploy_mintsession2.sh`, ROCm torch 2.5.1+rocm6.2 |
| task suite | **16/16** |

## New in v9

- **`transcribe`** — WAV/FLAC/MP3 → text via faster-whisper, local or SSH.
- **`--stt`** — opt-in tool set; adds `transcribe` and `audio_devices`.
- **Silent TTS tests** — `tts_test.py` defaults to no playback; `--play` opts in.
  The deploy smoke is silent; `PLAY=1` opts in.
- **STT deploy** — the deploy script installs faster-whisper, pins numpy, and
  warms the `small` model with a silent TTS→STT smoke.
- **PyAV 19 shim** — faster-whisper 1.2.1 passes `metadata_errors` to `av.open`;
  `stt_transcribe.py` drops it.

## Frozen results

| check | result |
|---|---|
| v7/v8 task suite (re-run on v9) | **16/16** |
| TTS silent | 2.949 s, 22.05 kHz, `played: false` |
| STT `base`, 4 phrases | 3/4 within WER 0.25 |
| STT `small`, 4 phrases | **4/4** within WER 0.25 |
| Marty line | **WER 0.000** (base and small) |
| remote STT (Balrog → mintsession2) | 2/2, WER 0.000 |
| agent end-to-end STT on mintsession2 | exact transcript, `small`, local |
| deploy smoke | silent TTS + STT round-trip |

## Backends

| host | torch | backend | GPU |
|---|---|---|---|
| Balrog | 2.14.1+cu130 | CUDA | RTX 3090 Ti |
| mintsession2 | 2.5.1+rocm6.2 | ROCm | RX 7900 XTX |

`torch.version.hip` is the reliable discriminator; both report `cuda=True`.
`nvidia-smi`, `rocminfo`, and `/dev/kfd` confirm without torch.

## Deploy

Balrog is the source of truth; `mintsession2` is disposable.

```sh
./bridge/qwen7b-l0-mlp/deploy_mintsession2.sh
PLAY=1 ./bridge/qwen7b-l0-mlp/deploy_mintsession2.sh   # audible TTS test
FORCE_VENV=1 ./bridge/qwen7b-l0-mlp/deploy_mintsession2.sh
FORCE_MODEL=1 ./bridge/qwen7b-l0-mlp/deploy_mintsession2.sh
```

The script provisions `python3.12-venv`, the ROCm venv, the 15 GB model, the
bridge, the Piper voice, faster-whisper, and the `small` STT model, then runs
the GPU/TTS/STT/audio smoke.

## Hashes

| file | sha256 |
|---|---|
| `agent_protocol.py` | `6bbb30f9dc21317c0b7fcad335344babf62cfa37c5a68e049af27fbbc3230a6a` |
| `prompt_loop.py` | `3e8fa40031cc615960e84578b26fb5da81b06fd725e75784d96924279a993e06` |
| `mcp_server.py` | `173598a04e9589c002d0f1c8ce5e27b4f565f8e58a664c2bec81c8da156daae8` |
| `tts_test.py` | `7b7ef0a9f3712595a4d5ffcec92bf25cb98b302ee7caa7dfd717aba02d49b9f3` |
| `stt_transcribe.py` | `c2bc06f5db2589b8885abf7ffbd4a1c86472fcb783624f116065befae07e977d` |
| `stt_test.py` | `c43a85b9692866acea2426481a2a2c3737151f230e93faacc15348b09137ca6a` |
| `deploy_mintsession2.sh` | `92243860b5072486db1df82459c2483275383334c1ccdbfee064c30c85d7e154` |
| `TTS.md` | `62073b8c374d294e27eddfb0d62d512de7bf958ba7c432dfdc7ab8c061184fed` |
| `STT.md` | `1d543063b7c6467c1f3ae8ec8f47ab536f800061d2504340de51ecab5ad37d38` |
| `MINTSESSION2.md` | `fc3529cf7968ece6cbf56c979f360cd0eb8bdf5b8ced3d67d2dc3f262f7ffb85` |
| `AGENT_PROTOCOL.md` | `a5f33f909c964839604d4e07a14774751a72c594453fdbaf9f87a7740cfd3d4d` |

## Reproduce

```sh
export TMPDIR=/tmp/opencode/tmp
export TRITON_CACHE_DIR=/tmp/opencode/triton_cache
export CPATH=$HOME/.local/pydev/include/python3.12:$HOME/.local/pydev/include
export CPLUS_INCLUDE_PATH=$CPATH

python3 bridge/qwen7b-l0-mlp/agent_tasks.py          # 16/16
python3 bridge/qwen7b-l0-mlp/tts_test.py             # silent
python3 bridge/qwen7b-l0-mlp/stt_test.py             # silent round-trip
./bridge/qwen7b-l0-mlp/deploy_mintsession2.sh        # provision + smoke
```

## Caveats

- STT is CPU int8; proper nouns are the weak spot (`Hal` → `hell`).
- The PyAV 19 shim is load-bearing for faster-whisper 1.2.1.
- No microphone/live capture yet; STT is prerecorded files.
- TTS/STT tests are silent by default; `--play`/`PLAY=1` opt in.
- A later `pip install` can replace the ROCm torch with CUDA; the deploy script
  detects and repairs.
- v9 is still a hand-built script stack. v10 (`V10_PLAN.md`) is the packaged
  installer + auto-detect + terminal REPL.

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
| `qwen7b-agent-v8` | + opt-in Piper TTS + audio devices + ROCm deploy, 16/16 |
| **`qwen7b-agent-v9`** | + faster-whisper STT + silent tests, 16/16 |
| `qwen7b-geo-gate-v1` | separate geometric-training lane (VJP + gate) |
