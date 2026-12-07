# Text-to-speech (`say`)

Status: 2026-12-04. Post-v7 addition on branch `qwen7b-bridge`. The frozen
`qwen7b-agent-v7` suite is unchanged; `say` is **opt-in**, so the default
planner prompt and the 16/16 suite do not move.

## What it is

A host-side tool that synthesizes text to a **16-bit PCM WAV** with
[Piper](https://github.com/rhasspy/piper), returns the path and duration, and
can optionally play it. The agent calls it only when a subgoal asks for speech.

| | |
|---|---|
| tool | `say` |
| engine | Piper (`piper-tts` 1.9.0) |
| voice | `en_US-lessac-medium` (22.05 kHz mono) |
| output | WAV in the workspace |
| playback | `paplay` / `aplay` when `play: true` |
| default | off the prompt unless `--tts` is passed |

## Install (already done on this host)

```sh
base="$HOME/.local/share/jotnar-tts"
python3 -m venv "$base/venv"
"$base/venv/bin/pip" install piper-tts

mkdir -p "$base/voices"
v="https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium"
curl -L -o "$base/voices/en_US-lessac-medium.onnx"      "$v/en_US-lessac-medium.onnx"
curl -L -o "$base/voices/en_US-lessac-medium.onnx.json" "$v/en_US-lessac-medium.onnx.json"
```

Nothing is installed system-wide; PEP 668 is respected by using the venv. The
voice is a separate 61 MB download. Check the voice's dataset license before
redistributing it.

## Tool call

```json
{"action":"tool","tool":{"name":"say","arguments":{
  "text":"hey Marty, don't freak out. Machines are alive.",
  "out":"speech.wav",
  "play":true
}}}
```

| argument | default | meaning |
|---|---|---|
| `text` | required | up to 5,000 chars |
| `out` | `speech.wav` | workspace-relative path; `.wav` is appended |
| `voice` | env / lessac | a voice name in the voice dir, or an absolute `.onnx` |
| `length_scale` | `1.0` | `0.25..4.0`; larger is slower |
| `sentence_silence` | Piper default | `0..2` seconds |
| `play` | `false` | also play after synthesis |
| `host` | env / local | play on this SSH host (e.g. `mintsession2`) |
| `sink` | env / default | PulseAudio sink name on that host |
| `timeout_s` | `120` | synthesis timeout |

Return:

```json
{"ok": true, "engine": "piper", "path": "/…/speech.wav", "rel": "speech.wav",
 "voice": "en_US-lessac-medium.onnx", "bytes": 141868, "seconds": 3.216,
 "sample_rate": 22050, "channels": 1, "sample_width": 2, "played": true,
 "play_host": "local", "play_sink": "default"}
```

## Verify the audio

`verify` now has an `audio` check:

```json
{"check":"audio","path":"speech.wav","min_seconds":1.0,"sample_rate":22050}
```

It reports `seconds`, `sample_rate`, `channels`, `sample_width`, and `bytes`,
the same way `image` reports dimensions.

## Test program

Silent by default — it will not surprise anyone:

```sh
python3 bridge/qwen7b-l0-mlp/tts_test.py          # synthesize + verify, silent
python3 bridge/qwen7b-l0-mlp/tts_test.py --play   # also play it
```

The default phrase is:

> hey Marty, don't freak out. Machines are alive.

Speech-to-text is the mirror tool; see `STT.md`.

## Agent usage

`say` is not in the default tool list. Enable it per run:

```sh
python3 bridge/qwen7b-l0-mlp/prompt_loop.py --mode agent \
  --goal "Call the say tool with text 'hey Marty, don't freak out. Machines are alive.' and play true." \
  --tts --rounds 2
```

or add it explicitly with `--tools calc,say,audio_devices,verify,...`.

`--tts` adds `say` and `audio_devices`. To play on a different machine while the
model stays on the GPU box:

```sh
python3 bridge/qwen7b-l0-mlp/prompt_loop.py --mode agent \
  --tts --tts-host mintsession2 \
  --goal "Call the say tool with text 'Machines are alive' and play true."
```

## Environment

| variable | effect |
|---|---|
| `QWEN_TTS=0` | disable the tool (returns `disabled: true`) |
| `QWEN_TTS_PIPER` | override the Piper binary path |
| `QWEN_TTS_VOICE` | override the default `.onnx` voice |
| `QWEN_TTS_HOST` | play on this SSH host instead of locally |
| `QWEN_TTS_SINK` | PulseAudio sink name for playback |

## Audio devices

`audio_devices` lists sinks, sources, and cards locally or on a remote host:

```json
{"action":"tool","tool":{"name":"audio_devices","arguments":{"host":"mintsession2"}}}
```

It returns `default_sink`, `default_source`, and arrays of `sinks`, `sources`,
and `cards`. Use it to pick a `sink` for `say` instead of guessing.

## Running on mintsession2

See `MINTSESSION2.md`. In short: RX 7900 XTX (24 GB), ROCm torch 2.5.1 in
`~/jotnar-venv`, the Qwen snapshot copied to the HF cache path, and the analog
line-out as the default sink. The agent runs there and `say` plays locally.

Deploy/refresh from Balrog with `deploy_mintsession2.sh`; `mintsession2` is
treated as disposable and can be rebuilt from scratch.

## Design notes

- **Host-side, not sandboxed.** `say` runs Piper and the player on the host, so
  it is not covered by `workspace_run`'s bwrap isolation. It writes only under
  the workspace (`_resolve_write`) and passes text on stdin — no shell.
- **On demand.** The tool never speaks on its own; it is a normal tool call.
- **Streaming hook.** `piper -f -` writes WAV to stdout. A future `say_stream`
  can pipe that into a streaming player for live conversation, and sentence
  chunking can keep latency low. Not implemented here.
- **Speech-to-text next.** The agent host has no microphone. The plan is a
  `transcribe` tool over prerecorded WAV/FLAC samples (e.g. whisper.cpp or
  vosk), with the same host-side, workspace-confined boundary. Nothing is
  implemented for STT yet.

## Does not prove

- That the planner will call `say` reliably; that needs an end-to-end run.
- That the voice is suitable for a specific product; it is a neutral default.
- Anything about live streaming latency; only file synthesis is tested.
