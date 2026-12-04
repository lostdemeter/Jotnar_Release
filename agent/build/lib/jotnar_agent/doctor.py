"""`jotnar-agent doctor`: backend, model, TTS/STT, sandbox, audio."""
import os
import platform
import shutil
import subprocess

from . import __version__
from . import runtime


def _run(args, timeout=3):
    try:
        r = subprocess.run(args, capture_output=True, text=True,
                           timeout=timeout)
        return r.stdout.strip() if r.returncode == 0 else None
    except Exception:
        return None


def _tts():
    base = os.path.expanduser("~/.local/share/jotnar-tts")
    piper = (os.environ.get("JOTNAR_TTS_PIPER")
             or os.environ.get("QWEN_TTS_PIPER")
             or os.path.join(base, "venv", "bin", "piper"))
    if not os.path.isfile(piper):
        piper = shutil.which("piper") or ""
    voice = (os.environ.get("JOTNAR_TTS_VOICE")
             or os.environ.get("QWEN_TTS_VOICE")
             or os.path.join(base, "voices", "en_US-lessac-medium.onnx"))
    return {"piper": piper, "voice": voice,
            "ready": bool(piper and os.path.isfile(piper)
                          and os.path.isfile(voice))}


def _stt():
    try:
        import faster_whisper
        info = {"ready": True,
                "version": getattr(faster_whisper, "__version__", "?")}
    except Exception as e:
        info = {"ready": False, "error": f"{type(e).__name__}: {e}"}
    try:
        import av
        info["av"] = av.__version__
    except Exception:
        pass
    return info


def _sandbox():
    bwrap = shutil.which("bwrap")
    return {"bwrap": bwrap or "", "ready": bool(bwrap),
            "version": _run([bwrap, "--version"]) if bwrap else None}


def _audio():
    if not shutil.which("pactl"):
        return {"ready": False, "players": []}
    players = [p for p in ("paplay", "pacat", "aplay") if shutil.which(p)]
    return {"ready": bool(players),
            "default_sink": _run(["pactl", "get-default-sink"]),
            "default_source": _run(["pactl", "get-default-source"]),
            "players": players}


def report(model=None):
    info = runtime.detect_torch()
    mp = runtime.model_path(model)
    size = runtime.dir_size_gb(mp)
    fit = runtime.vram_advice(info.get("vram_gb"), size or runtime.MODEL_GB)
    return {
        "ok": bool(info.get("available")),
        "version": __version__,
        "system": {
            "hostname": platform.node(),
            "platform": platform.platform(),
            "python": platform.python_version(),
            "arch": platform.machine(),
        },
        "runtime": info,
        "device": runtime.pick_device(info),
        "model": {"path": mp, "exists": os.path.exists(mp),
                  "size_gb": size, "fit": fit},
        "tts": _tts(),
        "stt": _stt(),
        "sandbox": _sandbox(),
        "audio": _audio(),
    }


def render(rep):
    s, r, m = rep["system"], rep["runtime"], rep["model"]
    lines = [f"Jotnar agent doctor ({rep['version']})",
             f"host      {s['hostname']}  ({s['platform']})",
             f"python    {s['python']}  {s['arch']}"]
    if r.get("available"):
        lines.append(f"torch     {r['version']}  backend={r['backend']}  "
                     f"device={rep['device']}")
        if r.get("gpu"):
            lines.append(f"gpu       {r['gpu']}  {r.get('vram_gb')} GB")
        else:
            lines.append(f"gpu       none (backend={r['backend']})")
    else:
        lines.append(f"torch     unavailable: {r.get('error')}")

    lines.append(f"model     {m['path']}")
    lines.append(f"          exists={m['exists']}  size={m['size_gb']} GB  "
                 f"fit={m['fit']['status']}")
    if m["fit"]["status"] != "ok":
        lines.append(f"          {m['fit']['message']}")

    t, st = rep["tts"], rep["stt"]
    lines.append(f"tts       piper={t['piper'] or '-'}  "
                 f"voice={os.path.basename(t['voice']) if t['voice'] else '-'}"
                 f"  ready={t['ready']}")
    lines.append(f"stt       faster-whisper="
                 f"{st.get('version', st.get('error', '-'))}  "
                 f"ready={st['ready']}")

    sb = rep["sandbox"]
    lines.append(f"sandbox   bwrap={sb['bwrap'] or '-'}  ready={sb['ready']}")
    a = rep["audio"]
    lines.append(f"audio     sink={a.get('default_sink') or '-'}  "
                 f"source={a.get('default_source') or '-'}")
    lines.append(f"          players={','.join(a.get('players', [])) or '-'}")
    print("\n".join(lines))
