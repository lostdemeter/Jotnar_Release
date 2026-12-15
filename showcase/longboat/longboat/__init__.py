# SPDX-License-Identifier: GPL-3.0-only
"""Longboat: an OpenAI-compatible endpoint for the Jotnar gate.

Longboat wraps a chat model in an agent loop that can call a Jotnar MCP server,
so a request can end in a machine-checked verdict instead of prose. The wire
interface is the ordinary OpenAI one; the guarantee is not.

The guarantee is narrow and stated in every response:

  * `verdict` is derived from the gate's own output, never from the model;
  * no gate call means `unverified`;
  * a failing gate returns HTTP 422 carrying the gate's error, not a summary.

Longboat does not make a model's weights geometric. It gives a model a
calculator and a gate, and it reports which of the two produced the answer.
"""

__version__ = "0.1.0"

from .agent import MCPClient, run_model_loop  # noqa: F401

__all__ = ["MCPClient", "run_model_loop", "__version__"]
