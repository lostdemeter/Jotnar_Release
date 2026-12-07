#!/usr/bin/env python3
"""Push-to-talk voice REPL for the Jotnar Qwen2-7B runtime.

The USB headset's PTT button gates the microphone in hardware (it does not emit
a HID key). The loop therefore:

  1. speaks "I'm listening" to the USB sink,
  2. records from the PipeWire default source (the USB mic) with `arecord`,
  3. ends the utterance on ~0.7 s of silence (the PTT release mutes the mic),
  4. transcribes with faster-whisper,
  5. runs the Qwen2 chat template through the resident Jotnar backend,
  6. rewrites the answer into 1-3 spoken sentences and speaks it with Piper.

The model is the Jotnar HIP lane in the release `llm_hip` work directory; the
host code is only audio, tokenization, and orchestration.
"""
import argparse
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "llm" / "runtime"))
sys.path.insert(0, str(REPO / "llm" / "gen"))

USB = "QZRSKJTechnology_USB_Composite_Device_433135313231342E-00"
DEFAULT_SINK = f"alsa_output.usb-{USB}.mono-fallback"
DEFAULT_SRC = f"alsa_input.usb-{USB}.mono-fallback"
DEFAULT_VOICE = Path.home() / ".local/share/piper/en_US-lessac-medium.onnx"

SYSTEM = (
    "You are Jotnar, a helpful voice assistant running locally on a "
    "Jotnar-emitted Qwen2-7B model. You are speaking aloud to a person. "
    "Answer in one to three short, natural sentences. Never read out code, "
    "file names, paths, URLs, tables, JSON, or long lists of data. If a result "
    "contains technical detail, summarize it in plain words. If you are unsure, "
    "say so briefly. Do not use markdown."
)

# Set in main().
args = None
SINK = DEFAULT_SINK
SRC = DEFAULT_SRC
PIPER = Path(sys.executable).parent / "piper"
VOICE = DEFAULT_VOICE
tok = None
backend = None
stt = None
history = []


def _run(cmd, **kw):
    return subprocess.run(cmd, stdout=subprocess.DEVNULL,
                          stderr=subprocess.DEVNULL, **kw)


def audio_setup(sink, src):
    uid = os.getuid()
    os.environ.setdefault("XDG_RUNTIME_DIR", f"/run/user/{uid}")
    os.environ.setdefault("PULSE_SERVER", f"unix:/run/user/{uid}/pulse/native")
    _run(["pactl", "set-sink-mute", sink, "0"])
    _run(["pactl", "set-sink-volume", sink, "85%"])
    _run(["pactl", "set-source-mute", src, "0"])
    _run(["pactl", "set-source-volume", src, "120%"])
    _run(["pactl", "set-default-source", src])


def speak(text):
    text = (text or "").strip()
    if not text:
        return
    wav = "/tmp/jotnar_voice.wav"
    r = subprocess.run([str(PIPER), "-m", str(VOICE), "-f", wav],
                       input=text.encode(), stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL)
    if r.returncode == 0:
        _run(["paplay", f"--device={SINK}", wav])


def record_until_silence(max_s=15.0, silence_s=0.7, thresh=0.010):
    cmd = ["arecord", "-D", "default", "-q", "-f", "S16_LE", "-r", "16000",
           "-c", "1", "-t", "raw", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                         stderr=subprocess.DEVNULL)
    buf = bytearray()
    speaking = False
    sil = 0.0
    t0 = time.time()
    try:
        while True:
            data = p.stdout.read(3200)  # 0.1 s of 16 kHz s16 mono
            if not data:
                break
            buf += data
            a = np.frombuffer(data, np.int16).astype(np.float32) / 32768.0
            rms = float(np.sqrt((a * a).mean())) if a.size else 0.0
            if not speaking:
                if rms > thresh:
                    speaking = True
                    sil = 0.0
            else:
                sil = 0.0 if rms > thresh * 0.6 else sil + 0.1
                if sil >= silence_s or time.time() - t0 > max_s:
                    break
    finally:
        p.terminate()
        try:
            p.wait(timeout=2)
        except Exception:
            p.kill()
    if not speaking:
        return None
    a = np.frombuffer(bytes(buf), np.int16).astype(np.float32) / 32768.0
    return a if a.size >= 8000 else None


def transcribe(audio):
    segs, _ = stt.transcribe(audio, language="en", vad_filter=False,
                             beam_size=1, temperature=0.0,
                             condition_on_previous_text=False,
                             without_timestamps=True)
    return " ".join(s.text.strip() for s in segs).strip()


def clean_for_speech(t):
    t = re.sub(r"```.*?```", " ", t, flags=re.S)
    t = re.sub(r"`[^`]*`", " ", t)
    t = re.sub(r"https?://\S+", " ", t)
    t = re.sub(r"(?<![\w])(?:/[\w.\-/]+|[A-Za-z]:\\[^\s]+)", " ", t)
    t = re.sub(r"[{}\[\]]", " ", t)
    t = re.sub(r"[|*_#>]+", " ", t)
    t = re.sub(r"^(assistant|jotnar)\s*:\s*", "", t, flags=re.I)
    t = re.sub(r"\s+", " ", t).strip()
    parts = re.split(r"(?<=[.!?])\s+", t)
    t = " ".join(parts[:3]).strip()
    if len(t) > 420:
        t = t[:420].rsplit(" ", 1)[0] + "."
    return t or "I don't have a spoken answer for that."


def ask(text):
    global history
    while True:
        msgs = ([{"role": "system", "content": SYSTEM}] + history
                + [{"role": "user", "content": text}])
        prompt = tok.apply_chat_template(msgs, tokenize=False,
                                         add_generation_prompt=True)
        n_ids = len(tok(prompt)["input_ids"])
        if n_ids <= 1500 or not history:
            break
        history = history[2:]
    toks = backend.generate_tokens(
        prompt, n=args.n, stops=[], tok=tok,
        stop_ids=[tok.eos_token_id])
    raw = tok.decode(toks, skip_special_tokens=True)
    spoken = clean_for_speech(raw)
    history += [{"role": "user", "content": text},
                {"role": "assistant", "content": spoken}]
    return spoken, raw


def main():
    global args, SINK, SRC, PIPER, VOICE, tok, backend, stt
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default=os.environ.get(
        "JOTNAR_LLM_WORK", "/tmp/opencode/llm_hip"))
    ap.add_argument("--sink", default=DEFAULT_SINK)
    ap.add_argument("--source", default=DEFAULT_SRC)
    ap.add_argument("--piper", default="")
    ap.add_argument("--voice", default=str(DEFAULT_VOICE))
    ap.add_argument("--whisper", default="base.en")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--test-text", default="")
    args = ap.parse_args()

    SINK, SRC = args.sink, args.source
    PIPER = Path(args.piper) if args.piper else Path(sys.executable).parent / "piper"
    VOICE = Path(args.voice)
    w = Path(args.work).expanduser()
    os.environ.setdefault("JOTNAR_LLM_WORK", str(w))
    os.environ.setdefault("JOTNAR_REPO", str(REPO))
    os.environ.setdefault("JOTNAR_RUN_ROOT", str(w / "runs"))
    os.environ.setdefault("JOTNAR_RUN", str(w / "runs" / "agent-jotnar"))
    os.environ.setdefault("JOTNAR_IO", str(w / "decode_io"))
    os.environ.setdefault("JOTNAR_DECODE", str(w / "decode_io"))
    os.environ.setdefault("JOTNAR_EMB", str(w / "embed_f32.npy"))
    os.environ.setdefault("JOTNAR_PREFILL", str(w / "runs" / "agent-prefill"))
    os.environ.setdefault("JOTNAR_PREFILL_1024",
                          str(w / "runs" / "agent-prefill-1024"))
    os.environ.setdefault("JOTNAR_PREFILL_IO_1024", str(w / "prefill1024_io"))
    os.environ.setdefault("JOTNAR_PREFILL_IO_2048", str(w / "decode_io"))
    os.environ.setdefault("JOTNAR_IPC", str(w / "jotnar_ipc.txt"))
    audio_setup(SINK, SRC)

    from jotnar_backend import JotnarBackend
    from model_paths import SNAP
    from transformers import AutoTokenizer
    from faster_whisper import WhisperModel

    print("loading Jotnar model...", flush=True)
    backend = JotnarBackend()
    print(f"model warmup {backend.warmup_s:.1f}s", flush=True)
    tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)
    stt = WhisperModel(args.whisper, device="cpu", compute_type="int8",
                       cpu_threads=args.threads)

    if args.test_text:
        spoken, raw = ask(args.test_text)
        print("RAW:", raw, flush=True)
        print("SPOKEN:", spoken, flush=True)
        speak(spoken)
        backend.close()
        return

    speak("Jotnar voice agent ready. Hold the talk button, speak, and I will "
          "answer. Say goodbye to stop.")
    while True:
        speak("I'm listening.")
        time.sleep(0.35)
        audio = record_until_silence()
        if audio is None:
            speak("I did not hear anything. Try again.")
            continue
        text = transcribe(audio)
        print("USER:", text, flush=True)
        if not text:
            continue
        if re.search(r"\b(goodbye|good bye|stop|exit|quit)\b", text.lower()):
            speak("Goodbye.")
            break
        spoken, raw = ask(text)
        print("AGENT:", spoken, flush=True)
        speak(spoken)
    backend.close()


if __name__ == "__main__":
    main()
