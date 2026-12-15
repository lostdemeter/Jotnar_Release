#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Drive Longboat with the official OpenAI SDK.

Nothing here knows that Jotnar exists beyond the `extra_body` fields. If this
runs, the endpoint is OpenAI-compatible in the way that matters: a third-party
client can talk to it.

    pip install openai
    python examples/openai_client.py
"""
import json
import os

from openai import OpenAI

BASE = os.environ.get("LONGBOAT_BASE", "http://127.0.0.1:8099/v1")
MODEL = os.environ.get("LONGBOAT_MODEL", "qwen4:35b-a3b")
LISTING = os.environ.get("LONGBOAT_LISTING", "")
PAYLOAD = os.environ.get("LONGBOAT_PAYLOAD", "")

client = OpenAI(base_url=BASE, api_key="not-needed")


def rule(title):
    print("\n" + "=" * 72 + f"\n{title}\n" + "=" * 72)


rule("models")
for m in client.models.list().data:
    print(f"  {m.id:<40} {m.owned_by}")

rule("passthrough: plain chat, verdict must be unverified")
r = client.chat.completions.create(
    model=f"{MODEL}@passthrough",
    messages=[{"role": "user", "content": "Reply with exactly: PONG"}],
    max_tokens=20,
)
print("  content:", repr(r.choices[0].message.content))
print("  jotnar :", json.dumps(r.model_dump().get("jotnar")))

if LISTING:
    rule("exact: caller supplies the graph, the gate decides")
    r = client.chat.completions.create(
        model=f"{MODEL}@exact",
        messages=[{"role": "user", "content": "run it"}],
        extra_body={"mode": "exact", "listing_path": LISTING,
                    "payload_path": PAYLOAD, "outputs": ["OUT", "D"]},
    )
    print("  content:", r.choices[0].message.content[:200].replace("\n", " "))
    print("  jotnar :", json.dumps(r.model_dump().get("jotnar")))

rule("stream")
chunks, text = 0, ""
for ev in client.chat.completions.create(
    model=f"{MODEL}@passthrough",
    messages=[{"role": "user", "content": "Say PONG"}],
    max_tokens=10, stream=True,
):
    chunks += 1
    if ev.choices and ev.choices[0].delta.content:
        text += ev.choices[0].delta.content
print(f"  events: {chunks}  assembled: {text!r}")
