#!/usr/bin/env python3
"""Voice REPL for the Jotnar Qwen2-7B runtime.

The loop:

  1. speaks "I'm listening" to the selected output(s),
  2. records from the PipeWire default source (the headset mic) with `arecord`,
  3. ends the utterance on ~0.9 s of silence,
  4. transcribes with faster-whisper,
  5. runs the Qwen2 chat template through the resident Jotnar backend,
  6. executes a host audio tool if the model asks for one,
  7. rewrites the answer into 1-3 spoken sentences and speaks it with Piper.

The model is the Jotnar HIP lane in the release `llm_hip` work directory; the
host code is only audio, tokenization, tool dispatch, and orchestration.
"""
import argparse
import json
import os
import random
import re
import struct
import subprocess
import sys
import time
import wave
from pathlib import Path

import numpy as np

try:
    import pvporcupine
except ImportError:
    pvporcupine = None

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "llm" / "runtime"))
sys.path.insert(0, str(REPO / "llm" / "gen"))

USB = "Generic_Wireless_Gaming_Headset_20210726905921-00"
DEFAULT_SINK = f"alsa_output.usb-{USB}.iec958-stereo"
DEFAULT_SRC = f"alsa_input.usb-{USB}.mono-fallback.6"
DEFAULT_VOICE = Path.home() / ".local/share/piper/en_US-lessac-medium.onnx"

CONFIG_DIR = Path.home() / ".config" / "jotnar"
PORCUPINE_ENV = CONFIG_DIR / "porcupine.env"
PORCUPINE_PPN = CONFIG_DIR / "hey_jotnar.ppn"
CHIME_WAV = "/tmp/jotnar_chime.wav"

SYSTEM = (
    "You are Jotnar, a voice assistant running locally on a Linux host with a "
    "Jotnar-emitted Qwen2-7B model. You speak aloud. You control the host "
    "audio with tools; never say you cannot access hardware. To call a tool, "
    "output exactly one line and nothing else:\n"
    'CALL {"name": "<tool>", "args": {<json>}}\n'
    "Tools: list_outputs {}; set_output {\"id\": \"...\"} (switch); "
    "add_output {\"id\": \"...\"} (also play there); clear_outputs {}; "
    "set_volume {\"id\": \"...\", \"percent\": 0-150}; "
    "test_output {\"id\": \"...\"}; list_inputs {}; "
    "set_input {\"id\": \"...\"}; "
    "roll_dice {\"count\": 3, \"sides\": 6}. "
    "Use add_output when the user says 'as well' or 'also'; use set_output "
    "when the user says 'switch'. The id can be a natural name such as "
    "'line out', 'speaker', 'headset', or 'hdmi'. "
    "If the user asks for more than one thing, first output a plan:\n"
    'CALL {"name": "plan", "args": {"steps": [{"say": "..."}, '
    '{"tool": "roll_dice", "args": {"count": 3}}]}}\n'
    "Use 'say' for anything that is just speech (a greeting, a wish, an "
    "explanation). Use 'tool' only for the listed tools. The host executes "
    "every step and returns PLAN_RESULT; then give the final spoken answer. "
    "Only the listed tools exist; never invent a tool. Never claim a step is "
    "done unless the host result says it is. The host returns TOOL_RESULT or "
    "PLAN_RESULT <json>; then answer in one to three short, natural spoken "
    "sentences. Never read out code, paths, URLs, JSON, tables, or long "
    "lists. Do not use markdown."
)

# Set in main().
args = None
SINK = DEFAULT_SINK
SRC = DEFAULT_SRC
EXTRA_SINKS = []
PIPER = Path(sys.executable).parent / "piper"
VOICE = DEFAULT_VOICE
tok = None
backend = None
stt = None
history = []


def _run(cmd, **kw):
    return subprocess.run(cmd, stdout=subprocess.DEVNULL,
                          stderr=subprocess.DEVNULL, **kw)


def _pactl_json(kind):
    r = subprocess.run(["pactl", "-f", "json", "list", kind],
                       capture_output=True, text=True)
    if r.returncode != 0:
        return []
    try:
        return json.loads(r.stdout)
    except Exception:
        return []


def _volume(s):
    for v in (s.get("volume") or {}).values():
        return v.get("value_percent", "")
    return ""


def list_outputs():
    out = []
    for s in _pactl_json("sinks"):
        props = s.get("properties") or {}
        out.append({
            "id": s.get("name", ""),
            "description": s.get("description")
            or props.get("device.description", ""),
            "port": s.get("active_port") or "",
            "volume": _volume(s),
        })
    return out


def list_inputs():
    out = []
    for s in _pactl_json("sources"):
        if s.get("monitor_of_sink"):
            continue
        props = s.get("properties") or {}
        out.append({
            "id": s.get("name", ""),
            "description": s.get("description")
            or props.get("device.description", ""),
            "state": s.get("state", ""),
        })
    return out


def _match(name, items, aliases):
    if not name:
        return None
    low = str(name).strip().lower()
    ids = {i["id"] for i in items}
    if name in ids:
        return name
    for key, val in aliases.items():
        if key in low:
            return val if val in ids else None
    for i in items:
        hay = (i["id"] + " " + i.get("description", "")).lower()
        if low in hay:
            return i["id"]
    return None


def resolve_sink(name):
    aliases = {
        "line out": "alsa_output.pci-0000_0b_00.4.analog-stereo",
        "lineout": "alsa_output.pci-0000_0b_00.4.analog-stereo",
        "speaker": "alsa_output.pci-0000_0b_00.4.analog-stereo",
        "speakers": "alsa_output.pci-0000_0b_00.4.analog-stereo",
        "analog": "alsa_output.pci-0000_0b_00.4.analog-stereo",
        "headset": DEFAULT_SINK,
        "headphones": DEFAULT_SINK,
        "hdmi": "alsa_output.pci-0000_09_00.1.hdmi-stereo-extra3",
        "tv": "alsa_output.pci-0000_09_00.1.hdmi-stereo-extra3",
    }
    return _match(name, list_outputs(), aliases)


def resolve_source(name):
    aliases = {
        "headset": DEFAULT_SRC,
        "headphones": DEFAULT_SRC,
        "line in": "alsa_input.pci-0000_0b_00.4.analog-stereo.4",
        "linein": "alsa_input.pci-0000_0b_00.4.analog-stereo.4",
        "mic": "alsa_input.pci-0000_0b_00.4.analog-stereo.4",
    }
    return _match(name, list_inputs(), aliases)


def audio_setup(sink, src):
    uid = os.getuid()
    os.environ.setdefault("XDG_RUNTIME_DIR", f"/run/user/{uid}")
    os.environ.setdefault("PULSE_SERVER", f"unix:/run/user/{uid}/pulse/native")
    _run(["pactl", "set-sink-mute", sink, "0"])
    _run(["pactl", "set-sink-volume", sink, "85%"])
    _run(["pactl", "set-source-mute", src, "0"])
    _run(["pactl", "set-source-volume", src, "100%"])
    _run(["pactl", "set-default-sink", sink])
    _run(["pactl", "set-default-source", src])


def load_access_key():
    key = os.environ.get("PICOVOICE_ACCESS_KEY", "").strip()
    if key:
        return key
    try:
        for line in PORCUPINE_ENV.read_text().splitlines():
            line = line.strip()
            if line.startswith("PICOVOICE_ACCESS_KEY="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    except Exception:
        pass
    return ""


def ensure_ppn(key):
    ppn = Path(os.environ.get("JOTNAR_PORCUPINE_PPN",
                              str(PORCUPINE_PPN))).expanduser().resolve()
    if ppn.exists():
        return ppn
    ppn.parent.mkdir(parents=True, exist_ok=True)
    print(f"training wake word 'Hey Jotnar' -> {ppn}", flush=True)
    pvporcupine.train_wake_word_from_phrase(
        access_key=key, output_path=str(ppn), language="en",
        phrase="Hey Jotnar")
    print("wake word model ready", flush=True)
    return ppn


def make_chime(path=CHIME_WAV):
    sr = 22050
    n = int(sr * 0.12)
    t = np.arange(n, dtype=np.float32) / sr
    a = 0.18 * np.sin(2 * np.pi * 880.0 * t) * np.hanning(n)
    pcm = (a * 32767).astype(np.int16)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())
    return path


def play_chime():
    if os.path.exists(CHIME_WAV):
        _run(["paplay", f"--device={SINK}", CHIME_WAV])


def wait_for_wake(porcupine):
    frame_len = porcupine.frame_length
    cmd = ["arecord", "-D", "default", "-q", "-f", "S16_LE",
           "-r", str(porcupine.sample_rate), "-c", "1", "-t", "raw", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                         stderr=subprocess.DEVNULL)
    try:
        while True:
            data = p.stdout.read(frame_len * 2)
            if len(data) < frame_len * 2:
                return False
            pcm = struct.unpack_from(f"<{frame_len}h", data)
            if porcupine.process(pcm) >= 0:
                return True
    finally:
        p.terminate()
        try:
            p.wait(timeout=2)
        except Exception:
            p.kill()


WAKE_RE = re.compile(r"\b(hey|hay|hi)\b[\s,]+j[ou]t\w*\b", re.I)


def is_wake(text):
    return bool(WAKE_RE.search((text or "").lower()))


def strip_wake(text):
    t = re.sub(
        r"^\s*(hey|hay|hi)[,\s]+j[ou]t\w*(?:\s+(?:and|n)\s*r)?",
        "", text or "", flags=re.I)
    t = re.sub(r"^[\s.,!?]+", "", t).strip()
    return t if re.search(r"[A-Za-z0-9]", t) else ""


class WhisperWake:
    """Fully local VAD-gated wake word using the command ASR model."""

    def __init__(self, model, chunk_s=0.25, window_s=2.0,
                 thresh=0.008, cooldown=0.5):
        self.model = model
        self.chunk = int(16000 * chunk_s)
        self.window = int(16000 * window_s)
        self.thresh = thresh
        self.cooldown = cooldown
        self.buf = np.zeros(0, dtype=np.float32)
        self.last = 0.0

    def _text(self, audio):
        segs, _ = self.model.transcribe(
            audio, language="en", vad_filter=False, beam_size=1,
            temperature=0.0, condition_on_previous_text=False)
        return " ".join(s.text.strip() for s in segs)

    def listen(self):
        cmd = ["arecord", "-D", "default", "-q", "-f", "S16_LE",
               "-r", "16000", "-c", "1", "-t", "raw", "-"]
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                             stderr=subprocess.DEVNULL)
        self.buf = np.zeros(0, dtype=np.float32)
        self.last = 0.0
        try:
            while True:
                data = p.stdout.read(self.chunk * 2)
                if len(data) < self.chunk * 2:
                    return None, ""
                a = np.frombuffer(data, np.int16).astype(np.float32) / 32768.0
                self.buf = np.concatenate([self.buf, a])[-self.window:]
                rms = float(np.sqrt((a * a).mean())) if a.size else 0.0
                if rms < self.thresh:
                    continue
                now = time.time()
                if now - self.last < self.cooldown:
                    continue
                self.last = now
                if len(self.buf) < int(1.5 * 16000):
                    continue
                text = self._text(self.buf)
                if is_wake(text):
                    print("WAKE:", text, flush=True)
                    return self.buf.copy(), text
        finally:
            p.terminate()
            try:
                p.wait(timeout=2)
            except Exception:
                p.kill()


def speak(text, sinks=None):
    text = (text or "").strip()
    if not text:
        return
    wav = "/tmp/jotnar_voice.wav"
    r = subprocess.run([str(PIPER), "-m", str(VOICE), "-f", wav],
                       input=text.encode(), stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL)
    if r.returncode != 0:
        return
    targets = list(sinks) if sinks is not None else [SINK] + EXTRA_SINKS
    seen = []
    for s in targets:
        s = resolve_sink(s) or s
        if s and s not in seen:
            seen.append(s)
    procs = [subprocess.Popen(["paplay", f"--device={s}", wav],
                              stdout=subprocess.DEVNULL,
                              stderr=subprocess.DEVNULL) for s in seen]
    for p in procs:
        try:
            p.wait(timeout=30)
        except Exception:
            p.kill()


def dispatch(call):
    global SINK, SRC, EXTRA_SINKS
    name = (call or {}).get("name", "")
    a = (call or {}).get("args") or {}
    try:
        if name == "list_outputs":
            return {"ok": True, "outputs": list_outputs(),
                    "current": [SINK] + EXTRA_SINKS}
        if name == "list_inputs":
            return {"ok": True, "inputs": list_inputs(), "current": SRC}
        if name == "set_output":
            sid = resolve_sink(a.get("id") or a.get("name") or "")
            if not sid:
                return {"error": "unknown output", "outputs": list_outputs()}
            SINK = sid
            EXTRA_SINKS = []
            _run(["pactl", "set-default-sink", sid])
            _run(["pactl", "set-sink-mute", sid, "0"])
            return {"ok": True, "current": [SINK]}
        if name == "add_output":
            sid = resolve_sink(a.get("id") or a.get("name") or "")
            if not sid:
                return {"error": "unknown output", "outputs": list_outputs()}
            if sid != SINK and sid not in EXTRA_SINKS:
                EXTRA_SINKS.append(sid)
            _run(["pactl", "set-sink-mute", sid, "0"])
            return {"ok": True, "current": [SINK] + EXTRA_SINKS}
        if name == "clear_outputs":
            EXTRA_SINKS = []
            return {"ok": True, "current": [SINK]}
        if name == "set_volume":
            sid = resolve_sink(a.get("id") or "") or SINK
            if not sid:
                return {"error": "unknown output"}
            pct = max(0, min(150, int(a.get("percent", 100))))
            _run(["pactl", "set-sink-volume", sid, f"{pct}%"])
            return {"ok": True, "id": sid, "percent": pct}
        if name == "roll_dice":
            count = max(1, min(20, int(a.get("count", 1))))
            sides = max(2, min(100, int(a.get("sides", 6))))
            rolls = [random.randint(1, sides) for _ in range(count)]
            return {"ok": True, "rolls": rolls, "sides": sides}
        if name == "test_output":
            sid = resolve_sink(a.get("id") or "") or SINK
            if not sid:
                return {"error": "unknown output"}
            speak("This is a test of the selected output.", sinks=[sid])
            return {"ok": True, "id": sid}
        if name == "set_input":
            sid = resolve_source(a.get("id") or a.get("name") or "")
            if not sid:
                return {"error": "unknown input", "inputs": list_inputs()}
            SRC = sid
            _run(["pactl", "set-default-source", sid])
            _run(["pactl", "set-source-mute", sid, "0"])
            return {"ok": True, "current": SRC}
        return {"error": f"unknown tool: {name}"}
    except Exception as e:
        return {"error": str(e)}


def parse_call(text):
    i = text.find("CALL")
    if i < 0:
        return None
    j = text.find("{", i)
    if j < 0:
        return None
    depth = 0
    in_str = False
    esc = False
    for k in range(j, len(text)):
        c = text[k]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
        else:
            if c == '"':
                in_str = True
            elif c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[j:k + 1])
                    except Exception:
                        return None
    return None


def looks_compound(text):
    low = (text or "").lower()
    return bool(re.search(
        r"\b(and then|then|also|after that|as well as|first|second|finally)\b",
        low)) or low.count(",") >= 2


def run_plan(steps):
    out = []
    for step in (steps or [])[:8]:
        if isinstance(step, str):
            out.append({"say": step})
            continue
        if not isinstance(step, dict):
            out.append({"error": "bad step"})
            continue
        if "say" in step:
            out.append({"say": str(step["say"])})
        elif "tool" in step:
            name = str(step.get("tool") or "")
            if name == "plan":
                out.append({"error": "nested plan"})
                continue
            res = dispatch({"name": name, "args": step.get("args") or {}})
            out.append({"tool": name, "result": res})
        else:
            out.append({"error": "step has no say/tool"})
    return out


def record_until_silence(max_s=15.0, silence_s=1.2, thresh=0.008,
                         preroll=None, grace_s=None):
    cmd = ["arecord", "-D", "default", "-q", "-f", "S16_LE", "-r", "16000",
           "-c", "1", "-t", "raw", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                         stderr=subprocess.DEVNULL)
    buf = bytearray()
    if preroll is not None and len(preroll):
        pcm = (np.clip(preroll, -1.0, 1.0) * 32767).astype(np.int16)
        buf += pcm.tobytes()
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
                elif grace_s is not None and time.time() - t0 > grace_s:
                    break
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
    t = re.sub(r"CALL\s*\{.*", " ", t, flags=re.S)
    t = re.sub(r"TOOL_RESULT\s*\{.*", " ", t, flags=re.S)
    t = re.sub(r"^\s*PLAN\s*RESULT.*?[\"']?say[\"']?\s*:\s*", " ", t,
               flags=re.I | re.S)
    t = re.sub(r"^\s*PLAN\s*RESULT\s*", " ", t, flags=re.I)
    t = re.sub(r"^[\s\"']+", "", t)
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
    user_content = text
    if looks_compound(text):
        user_content += ("\n\n[Host: this request has multiple parts. "
                         "Emit a plan first; do not answer yet.]")
    msgs = ([{"role": "system", "content": SYSTEM}] + history
            + [{"role": "user", "content": user_content}])
    raw = ""
    for _ in range(4):
        while True:
            prompt = tok.apply_chat_template(msgs, tokenize=False,
                                             add_generation_prompt=True)
            n_ids = len(tok(prompt)["input_ids"])
            if n_ids <= 1500 or len(msgs) <= 3:
                break
            del msgs[1:3]
        toks = backend.generate_tokens(
            prompt, n=args.n, stops=[], tok=tok,
            stop_ids=[tok.eos_token_id])
        raw = tok.decode(toks, skip_special_tokens=True)
        call = parse_call(raw)
        if not call:
            break
        if call.get("name") == "plan":
            steps = (call.get("args") or {}).get("steps") or []
            result = run_plan(steps)
            print("PLAN:", json.dumps(steps)[:400], "->",
                  json.dumps(result)[:400], flush=True)
            msgs.append({"role": "assistant", "content": raw})
            msgs.append({"role": "user",
                         "content": ("The host finished every plan step. "
                                     "Results: " + json.dumps(result) +
                                     "\nNow reply to the user in one to three "
                                     "short, natural spoken sentences. Do not "
                                     "repeat the JSON or say 'PLAN RESULT'.")})
            continue
        result = dispatch(call)
        print("TOOL:", json.dumps(call), "->",
              json.dumps(result)[:300], flush=True)
        msgs.append({"role": "assistant", "content": raw})
        msgs.append({"role": "user",
                     "content": "TOOL_RESULT " + json.dumps(result)})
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
    ap.add_argument("--no-wake", action="store_true")
    ap.add_argument("--sensitivity", type=float, default=0.5)
    ap.add_argument("--ppn", default="")
    ap.add_argument("--wake-engine", choices=["whisper", "porcupine", "off"],
                    default="whisper")
    ap.add_argument("--wake-threshold", type=float, default=0.008)
    ap.add_argument("--wake-window", type=float, default=2.0)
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

    engine = "off" if args.no_wake else args.wake_engine
    use_wake = False
    porcupine = None
    wake = None
    if engine == "porcupine":
        if pvporcupine is None:
            engine = "whisper"
        else:
            key = load_access_key()
            if key:
                try:
                    if args.ppn:
                        os.environ["JOTNAR_PORCUPINE_PPN"] = args.ppn
                    ppn = ensure_ppn(key)
                    porcupine = pvporcupine.create(
                        access_key=key, keyword_paths=[str(ppn)],
                        sensitivities=[args.sensitivity])
                    make_chime()
                    use_wake = True
                    print(f"wake word ready: {ppn}", flush=True)
                except Exception as e:
                    print("wake init failed:", e, flush=True)
                    porcupine = None
            else:
                print("wake: no PICOVOICE_ACCESS_KEY; falling back to "
                      "whisper", flush=True)
            if not use_wake:
                engine = "whisper"
    if engine == "whisper":
        wake = WhisperWake(stt, thresh=args.wake_threshold,
                           window_s=args.wake_window)
        make_chime()
        use_wake = True
        print("wake: whisper base.en (local)", flush=True)

    if args.test_text:
        spoken, raw = ask(args.test_text)
        print("RAW:", raw, flush=True)
        print("SPOKEN:", spoken, flush=True)
        speak(spoken)
        if porcupine is not None:
            porcupine.delete()
        backend.close()
        return

    if use_wake:
        speak("Jotnar voice agent ready. Say Hey Jotnar and your question.")
        while True:
            try:
                if engine == "whisper":
                    preroll, heard = wake.listen()
                    if preroll is None:
                        continue
                    immediate = strip_wake(heard)
                    if immediate:
                        text = immediate
                    else:
                        play_chime()
                        audio = record_until_silence(preroll=preroll)
                        if audio is None:
                            continue
                        text = strip_wake(transcribe(audio))
                else:
                    if not wait_for_wake(porcupine):
                        continue
                    play_chime()
                    audio = record_until_silence()
                    if audio is None:
                        continue
                    text = strip_wake(transcribe(audio))
            except Exception as e:
                print("wake read error:", e, flush=True)
                time.sleep(0.5)
                continue
            print("USER:", text, flush=True)
            if not text:
                continue
            if re.search(r"\b(goodbye|good bye|stop|exit|quit)\b", text.lower()):
                speak("Goodbye.")
                break
            spoken, raw = ask(text)
            print("AGENT:", spoken, flush=True)
            speak(spoken)
            if engine == "porcupine" and porcupine is not None:
                try:
                    porcupine.reset()
                except Exception:
                    pass
        if porcupine is not None:
            porcupine.delete()
    else:
        speak("Jotnar voice agent ready. Speak after the prompt, pause when "
              "you are done, and I will answer. You can also tell me to "
              "switch or add audio outputs. Say goodbye to stop.")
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
