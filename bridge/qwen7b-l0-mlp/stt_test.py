#!/usr/bin/env python3
"""Speech-to-text test.

Default: synthesize a few phrases with `say` (silently), transcribe them with
`transcribe`, and report word error rate. Use `--file` to transcribe a
pre-recorded sample instead.

Run on mintsession2 for local STT, or from Balrog with `--host mintsession2`.
"""
import argparse
import json
import os
import re
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from agent_protocol import call_tool  # noqa

PHRASES = [
    "hey Marty, don't freak out. Machines are alive.",
    "The quick brown fox jumps over the lazy dog.",
    "Please remember to water the plants.",
    "Open the pod bay doors, Hal.",
]


def norm(s):
    return re.sub(r"[^a-z0-9 ]+", "", s.lower()).split()


def wer(ref, hyp):
    r, h = norm(ref), norm(hyp)
    dp = [[0] * (len(h) + 1) for _ in range(len(r) + 1)]
    for i in range(len(r) + 1):
        dp[i][0] = i
    for j in range(len(h) + 1):
        dp[0][j] = j
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            cost = 0 if r[i - 1] == h[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1,
                           dp[i - 1][j - 1] + cost)
    return dp[len(r)][len(h)] / max(len(r), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default="", help="transcribe a file instead")
    ap.add_argument("--host", default="", help="run STT on this SSH host")
    ap.add_argument("--model", default="small")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--play", action="store_true", default=False,
                    help="play the TTS samples (default: silent)")
    a = ap.parse_args()

    ws = "/tmp/opencode/jobs/stt_test"
    shutil.rmtree(ws, ignore_errors=True)
    os.makedirs(ws, exist_ok=True)
    os.environ["QWEN_WORKSPACE"] = ws
    os.environ["QWEN_PLOT_DIR"] = os.path.join(ws, "plots")

    if a.file:
        ext = os.path.splitext(a.file)[1] or ".wav"
        dst = os.path.join(ws, "input" + ext)
        shutil.copy(a.file, dst)
        r = call_tool("transcribe", {"path": os.path.basename(dst),
                                     "model": a.model, "host": a.host})
        print(json.dumps(r, indent=1))
        return 0 if r.get("ok") else 1

    phrases = PHRASES[:a.limit] if a.limit else PHRASES
    rows = []
    for i, text in enumerate(phrases):
        wav = f"sample_{i}.wav"
        s = call_tool("say", {"text": text, "out": wav, "play": a.play})
        if not s.get("ok"):
            print("TTS FAIL:", json.dumps(s), file=sys.stderr)
            return 1
        t = call_tool("transcribe", {"path": wav, "model": a.model,
                                     "host": a.host})
        hyp = t.get("text", "")
        e = wer(text, hyp)
        rows.append((text, hyp, e, t.get("ok", False)))
        flag = "PASS" if (t.get("ok") and e <= 0.25) else "FAIL"
        print(f"[{i}] {flag} WER {e:.3f}")
        print(f"    ref: {text}")
        print(f"    hyp: {hyp or t.get('error', '')}")

    ok = sum(1 for _, _, e, good in rows if good and e <= 0.25)
    print(f"\n{ok}/{len(rows)} transcribed within WER 0.25 "
          f"(model={a.model}, host={a.host or 'local'})")
    return 0 if ok == len(rows) else 1


if __name__ == "__main__":
    sys.exit(main())
