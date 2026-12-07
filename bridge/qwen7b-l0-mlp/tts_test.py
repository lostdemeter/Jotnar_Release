#!/usr/bin/env python3
"""Test the agent's `say` (text-to-speech) tool.

Default: synthesize and play "hey Marty, don't freak out. Machines are alive."
and verify the resulting WAV with the `audio` check.
"""
import argparse
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from agent_protocol import call_tool  # noqa

PHRASE = "hey Marty, don't freak out. Machines are alive."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", default=PHRASE)
    ap.add_argument("--out", default="speech.wav")
    ap.add_argument("--play", dest="play", action="store_true", default=False,
                    help="also play the audio (default: silent)")
    ap.add_argument("--no-play", dest="play", action="store_false")
    ap.add_argument("--workspace", default="")
    a = ap.parse_args()

    ws = a.workspace or "/tmp/opencode/jobs/tts_ws"
    if not a.workspace:
        shutil.rmtree(ws, ignore_errors=True)
    os.makedirs(ws, exist_ok=True)
    os.environ["QWEN_WORKSPACE"] = ws
    os.environ["QWEN_PLOT_DIR"] = os.path.join(ws, "plots")

    r = call_tool("say", {"text": a.text, "out": a.out, "play": a.play})
    print(json.dumps(r, indent=1))
    if not r.get("ok"):
        print("FAIL: say", file=sys.stderr)
        return 1

    v = call_tool("verify", {"check": "audio", "path": r["rel"],
                             "min_seconds": 1.0, "sample_rate": 22050,
                             "channels": 1})
    print(json.dumps(v, indent=1))
    if not v.get("ok"):
        print("FAIL: audio verify", file=sys.stderr)
        return 1

    print(f"PASS: {r['path']} ({r['seconds']}s, {r['sample_rate']} Hz, "
          f"{r['bytes']} bytes)")
    if a.play and not r.get("played"):
        print("note: playback did not succeed: " + str(r.get("play_error")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
