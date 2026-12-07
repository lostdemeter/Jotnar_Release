# Speech-to-text (`transcribe`)

Status: 2026-12-04. Post-v8 addition on branch `qwen7b-bridge`. `qwen7b-agent-v8`
is unchanged; `transcribe` is opt-in with `--stt`.

## What it is

A host-side tool that transcribes a prerecorded audio file with
[faster-whisper](https://github.com/SYSTRAN/faster-whisper) (CTranslate2,
CPU int8). Works locally or on an SSH host; remote audio is streamed on stdin.

| | |
|---|---|
| tool | `transcribe` |
| engine | faster-whisper 1.2.1 / CTranslate2 |
| models | `small` (default, ~466 MB), `base` (~145 MB) |
| device | CPU, `int8` |
| formats | WAV/FLAC/MP3 (via PyAV) |
| default | off the prompt unless `--stt` is passed |

## Install

```sh
~/jotnar-venv/bin/pip install faster-whisper
~/jotnar-venv/bin/pip install --force-reinstall "numpy==1.26.4"
```

The model downloads to the Hugging Face cache on first use. The deploy script
installs faster-whisper and warms the default model on `mintsession2`.

**PyAV shim.** faster-whisper 1.2.1 passes `metadata_errors="ignore"` to
`av.open`, which PyAV 19 no longer accepts. `stt_transcribe.py` wraps
`av.open` and drops that keyword. This is why the helper exists instead of
calling faster-whisper inline.

## Tool call

```json
{"action":"tool","tool":{"name":"transcribe","arguments":{
  "path":"sample.wav","model":"small","language":"en"}}}
```

| argument | default | meaning |
|---|---|---|
| `path` | required | workspace audio file |
| `model` | `small` | `base`, `small`, or a model dir/id |
| `language` | auto | ISO code; auto-detect if empty |
| `host` | local / `QWEN_STT_HOST` | run STT on this SSH host |
| `timeout_s` | `600` | first run may download the model |

Return:

```json
{"ok": true, "text": "Hey Marty, don't freak out, machines are alive.",
 "segments": [{"start": 0.0, "end": 2.8, "text": "..."}],
 "language": "en", "language_probability": 0.995, "duration": 2.949,
 "model": "small", "device": "cpu", "compute_type": "int8",
 "path": "/…/sample.wav", "host": "local"}
```

## Tests

```sh
# silent TTS -> STT round-trip on four phrases; default model=small
python3 bridge/qwen7b-l0-mlp/stt_test.py

# faster/lighter model
python3 bridge/qwen7b-l0-mlp/stt_test.py --model base

# transcribe a prerecorded sample
python3 bridge/qwen7b-l0-mlp/stt_test.py --file /path/to/recording.wav

# model/synthesis on Balrog, STT on mintsession2
python3 bridge/qwen7b-l0-mlp/stt_test.py --host mintsession2
```

`--play` is **off by default**; the test never plays audio unless asked.

Round-trip results (Piper `lessac` → faster-whisper, CPU):

| model | phrases within WER 0.25 | note |
|---|---:|---|
| `base` | 3/4 | “pod bed doors, hell” |
| `small` | 4/4 | “pod bay doors, hell” (WER 0.167) |

The Marty line is **WER 0.000** with both models. Proper nouns remain the weak
spot (`Hal` → `hell`).

## Agent usage

```sh
python3 bridge/qwen7b-l0-mlp/prompt_loop.py --mode agent --stt \
  --goal "Transcribe sample.wav and report the text."
```

`--stt` adds `transcribe` and `audio_devices`. On `mintsession2` the tool runs
locally; from Balrog use `host: "mintsession2"` (or `QWEN_STT_HOST`).

## Prerecorded samples and future live input

There is no microphone on the agent host yet. `transcribe` accepts any
prerecorded file; `stt_test.py --file` copies it into the workspace and returns
the text. For live conversation later, the same boundary can take a captured
chunk and stream it, just as the remote path already streams a file on stdin.

## Caveats

- CPU int8: fine for short clips; long files are slower.
- `small` is the default for accuracy; `base` is faster but weaker.
- Proper nouns are the main error class.
- The remote host must have faster-whisper and the model cached; the deploy
  script handles both.
- This is not a certified/deterministic path; it is a model-based transcript.
