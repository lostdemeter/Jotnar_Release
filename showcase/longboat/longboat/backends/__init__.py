# SPDX-License-Identifier: GPL-3.0-only
"""Model backends.

A backend is anything that implements one of two methods:

  generate_chat(messages, n=...)  -> str     (chat level; used when present)
  generate_tokens(prompt, n=..., tok=...)    (token level; legacy lanes)

OllamaBackend is the reference chat backend and needs only the standard
library. The native Jotnar lane lives outside this repository.

`create()` is the single factory so the server, the doctor, and the calibrator
all construct a backend the same way from the same config object.
"""

from .ollama import OllamaBackend  # noqa: F401

__all__ = ["OllamaBackend", "create"]


def create(cfg):
    """Build a backend from a config object (argparse Namespace or Profile)."""
    backend = getattr(cfg, "backend", "ollama")
    if backend == "ollama":
        return OllamaBackend(
            host=getattr(cfg, "ollama_host", "http://127.0.0.1:11434"),
            model=getattr(cfg, "ollama_model", "qwen4:35b-a3b"),
            num_ctx=(getattr(cfg, "num_ctx", 0) or None),
            think=bool(getattr(cfg, "think", False)),
        )
    # The native lane drives a resident Jotnar decode graph instead of an HTTP
    # model. It is not part of this repository; supply it on PYTHONPATH.
    try:
        from jotnar_backend import JotnarBackend  # type: ignore
    except ImportError as e:
        raise SystemExit(
            "--backend jotnar needs the native lane module (jotnar_backend) on "
            "PYTHONPATH. It ships with the Jotnar runtime, not with longboat. "
            "Use --backend ollama for a stock OpenAI-compatible model."
        ) from e
    return JotnarBackend()
