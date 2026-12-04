#!/usr/bin/env python3
"""Transcribe an audio file with faster-whisper; emit one JSON object.

Used by the agent's `transcribe` tool (local or over SSH via `--stdin`).

PyAV compatibility: faster-whisper 1.2.1 passes `metadata_errors="ignore"` to
`av.open`, which PyAV 19 no longer accepts. The shim drops that keyword.
"""
import argparse
import json
import os
import sys
import tempfile


def _pyav_shim():
    try:
        import av
    except Exception:
        return
    orig = av.open

    def open_(*a, **kw):
        kw.pop("metadata_errors", None)
        return orig(*a, **kw)

    av.open = open_


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--path")
    ap.add_argument("--stdin", action="store_true")
    ap.add_argument("--model", default="small")
    ap.add_argument("--language", default="")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--compute-type", default="int8")
    ap.add_argument("--beam-size", type=int, default=5)
    a = ap.parse_args()

    tmp = None
    try:
        _pyav_shim()
        from faster_whisper import WhisperModel

        path = a.path
        if a.stdin:
            fd, tmp = tempfile.mkstemp(suffix=".wav")
            with os.fdopen(fd, "wb") as f:
                f.write(sys.stdin.buffer.read())
            path = tmp
        if not path:
            raise ValueError("--path or --stdin is required")

        model = WhisperModel(a.model, device=a.device,
                             compute_type=a.compute_type)
        segments, info = model.transcribe(
            path, language=(a.language or None), beam_size=a.beam_size)
        segs = [{"start": round(s.start, 3), "end": round(s.end, 3),
                 "text": s.text.strip()} for s in segments]
        text = " ".join(s["text"] for s in segs).strip()
        print(json.dumps({
            "ok": True, "text": text, "segments": segs,
            "language": info.language,
            "language_probability": round(info.language_probability, 4),
            "duration": round(info.duration, 3),
            "model": a.model, "device": a.device,
            "compute_type": a.compute_type}))
    except Exception as e:
        print(json.dumps({"ok": False,
                          "error": f"{type(e).__name__}: {e}"}))
        return 1
    finally:
        if tmp and os.path.exists(tmp):
            os.unlink(tmp)
    return 0


if __name__ == "__main__":
    sys.exit(main())
