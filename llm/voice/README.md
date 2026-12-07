# Jotnar voice REPL

Push-to-talk voice front-end for the Jotnar-native Qwen2-7B runtime.

## Signal path

```text
USB PTT headset (QZRSKJ USB Composite Device)
  mic -> arecord -D default   (PipeWire ALSA default, 16 kHz mono s16)
      -> faster-whisper base.en (CPU int8)
      -> JotnarBackend         (Qwen2 chat template; stop_ids = eos)
      -> clean_for_speech      (1-3 spoken sentences; no code/paths/JSON)
      -> Piper en_US-lessac-medium
      -> paplay --device=<USB sink>
  speaker
```

The PTT button gates the microphone in **hardware**; it does not emit a HID
key. The loop speaks "I'm listening", starts `arecord`, and ends the utterance
on ~0.7 s of silence when the button is released. The hardware gate also keeps
the TTS out of the mic.

## Device

| item | value |
|---|---|
| USB audio card | card 2 (`QZRSKJ USB Composite Device`) |
| source | `alsa_input.usb-QZRSKJTechnology_USB_Composite_Device_433135313231342E-00.mono-fallback` |
| sink | `alsa_output.usb-QZRSKJTechnology_USB_Composite_Device_433135313231342E-00.mono-fallback` |
| capture path | `arecord -D default` (the PipeWire default source) |
| playback path | `paplay --device=<USB sink>` |

The desktop default sink is HDMI; the script selects the USB sink explicitly.

## Setup

```sh
# Python deps (the mintsession2 venv already has faster-whisper and piper-tts)
$HOME/jotnar-venv/bin/pip install faster-whisper piper-tts numpy

# Piper voice
$HOME/jotnar-venv/bin/python -m piper.download_voices en_US-lessac-medium \
  --download-dir $HOME/.local/share/piper

# Whisper model (CPU int8; downloads on first use)
$HOME/jotnar-venv/bin/python - <<'PY'
from faster_whisper import WhisperModel
WhisperModel("base.en", device="cpu", compute_type="int8")
PY
```

The system tools are `arecord`/`aplay` (alsa-utils), `paplay`/`pactl`
(pulseaudio-utils).

## Run

The model is the release HIP lane in `/tmp/opencode/llm_hip` (the
`--no-per-layer` work dir). The script sets the `JOTNAR_*` paths:

```sh
cd /tmp/opencode/Jotnar_Release
$HOME/jotnar-venv/bin/python llm/voice/voice_repl.py \
  --work /tmp/opencode/llm_hip
```

It loads the resident Jotnar model (~14 s), speaks a greeting, then loops:

1. speaks "I'm listening",
2. records from the USB mic, ending on the release silence,
3. transcribes, asks the Jotnar Qwen2-7B model (chat template),
4. rewrites the answer to 1-3 spoken sentences and speaks it.

Say "goodbye", "stop", "exit", or "quit" to end.

### Model + TTS smoke (no mic)

```sh
$HOME/jotnar-venv/bin/python llm/voice/voice_repl.py \
  --work /tmp/opencode/llm_hip \
  --test-text "Introduce yourself in one short spoken sentence."
```

## Spoken answers

The system prompt asks for 1-3 natural spoken sentences and forbids reading
code, paths, URLs, tables, JSON, or data lists. `clean_for_speech` strips code
fences, inline code, URLs, filesystem paths, JSON brackets, and Markdown, keeps
at most three sentences / 420 characters, and falls back to a plain refusal if
nothing speakable remains. The decode stops on the tokenizer's EOS
(`stop_ids`), so the answer does not run into the next turn.

## Options

| flag | default | meaning |
|---|---|---|
| `--work` | `/tmp/opencode/llm_hip` | Jotnar runtime work dir |
| `--sink` / `--source` | USB names above | PipeWire sink/source |
| `--whisper` | `base.en` | faster-whisper model |
| `--voice` | `~/.local/share/piper/en_US-lessac-medium.onnx` | Piper voice |
| `--n` | `128` | max generated tokens |
| `--test-text` | empty | model+TTS smoke; skips the mic |

## Notes

- No weights, caches, or audio are committed; the work dir is external.
- The `input` group is not needed for the hardware PTT; it is only for a HID
  button / evdev reader.
- The model is the Jotnar runtime; the host owns audio, tokenization, and
  orchestration. The spoken answer is the model's chat answer, not a raw tool
  transcript.
