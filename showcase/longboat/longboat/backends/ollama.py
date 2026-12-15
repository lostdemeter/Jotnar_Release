#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Qwen4 (Ollama) backend for Longboat.

The Jotnar-native lane talks tokens: Longboat renders the chat template with
transformers, sends input_ids to a resident decode process, and decodes the
returned ids. An Ollama-served model has already been chat-templated and
detokenised on the server, so this backend speaks at the message level
instead. It implements the one method the loop needs in that mode --
`generate_chat(messages, n=...)` -- and nothing else.

No third-party imports: stdlib urllib only, so the harness runs on a box with
no torch.

Usage (from longboat.py):
    python3 llm/runtime/longboat.py --backend ollama \\
        --ollama-host http://192.168.1.195:11434 \\
        --ollama-model qwen4:35b-a3b \\
        --task "..." --n 256 --steps 8
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request


class OllamaBackend:
    """Chat-level backend for a model served by Ollama."""

    is_jotnar = False

    def __init__(self, host=None, model=None, num_ctx=None, think=False,
                 timeout=900, temperature=0.0, context_chars=48000,
                 keep_alive=None, warmup=False):
        host = host or os.environ.get("OLLAMA_HOST",
                                      "http://127.0.0.1:11434")
        if not host.startswith(("http://", "https://")):
            host = "http://" + host
        self.host = host.rstrip("/")
        self.model = model or os.environ.get("OLLAMA_MODEL",
                                             "qwen4:35b-a3b")
        self.num_ctx = int(num_ctx) if num_ctx else None
        self.think = bool(think)
        self.timeout = float(timeout)
        self.temperature = float(temperature)
        # Ollama applies the model's own context window; we trim by characters
        # because there is no tokenizer here. Measured on qwen4:35b-a3b
        # (mintsession2, server default num_ctx): 31,589 chars -> 7,049 tokens,
        # 60,066 chars -> 13,377 tokens, both recalling a nonce placed at the
        # very start of the prompt (no truncation). 48,000 chars is ~10.7k
        # tokens by that ratio, inside the measured 13.4k ceiling.
        self.context_chars = int(context_chars)
        self.keep_alive = keep_alive
        self.last_thinking = ""
        self.calls = 0
        self.hidden = self.vocab = self.layers = 0
        self._info = {}
        self.warmup_s = 0.0

        info = self._show()
        self._info = info
        details = (info.get("details") or {}) if info else {}
        self.family = details.get("family") or ""
        self.parameter_size = details.get("parameter_size") or ""
        model_info = (info.get("model_info") or {}) if info else {}
        for key, val in model_info.items():
            if key.endswith(".hidden_size"):
                self.hidden = int(val)
            elif key.endswith(".vocab_size"):
                self.vocab = int(val)
            elif key.endswith(".num_hidden_layers"):
                self.layers = int(val)

        if warmup:
            t0 = time.time()
            self.generate_chat([{"role": "user", "content": "hi"}], n=1)
            self.warmup_s = time.time() - t0

    # -- transport ---------------------------------------------------------

    def _post(self, path, body):
        url = self.host + path
        data = json.dumps(body).encode()
        req = urllib.request.Request(
            url, data=data, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")[:500]
            raise RuntimeError(
                f"ollama {path} HTTP {e.code}: {detail}") from None
        except urllib.error.URLError as e:
            raise RuntimeError(
                f"ollama unreachable at {self.host}: {e.reason}") from None

    def _show(self):
        try:
            return self._post("/api/show", {"model": self.model})
        except RuntimeError:
            return {}

    # -- the one method the loop calls in chat mode ------------------------

    def generate_chat(self, messages, n=None, stop=None):
        """Return the assistant text for `messages`.

        The thinking channel is never returned as the answer: a protocol line
        belongs in the response. It is kept on `last_thinking` for the log so
        a run can be diagnosed without guessing.
        """
        opts = {"temperature": self.temperature}
        if n:
            opts["num_predict"] = int(n)
        if self.num_ctx:
            opts["num_ctx"] = self.num_ctx
        if stop:
            opts["stop"] = list(stop)
        body = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "think": self.think,
            "options": opts,
        }
        if self.keep_alive:
            body["keep_alive"] = self.keep_alive
        j = self._post("/api/chat", body)
        self.calls += 1
        msg = j.get("message") or {}
        self.last_thinking = msg.get("thinking") or ""
        text = msg.get("content") or ""
        if j.get("done_reason") == "length" and not text:
            raise RuntimeError(
                f"{self.model} hit the token limit before emitting content "
                f"(thinking={len(self.last_thinking)} chars); raise --n")
        return text

    # -- parity with the token backend's surface ---------------------------

    def describe(self):
        return (f"ollama {self.model} @ {self.host} "
                f"family={self.family or '?'} "
                f"params={self.parameter_size or '?'} "
                f"ctx={self.num_ctx or 'server-default'} "
                f"think={self.think}")

    def close(self):
        """Nothing is resident locally; Ollama owns the model process."""
        return None

    # Deliberately absent: generate_tokens / apply_chat_template. The loop
    # selects chat mode by the presence of generate_chat, so a silent
    # half-implemented token path cannot be reached.
