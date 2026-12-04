#!/usr/bin/env python3
"""Optional MCP server exposing the agent and its tools.

Requires: pip install mcp

Tools:
  calc(expression)        safe arithmetic
  now()                   current UTC time
  echo(text)              echo a string
  agent_tools()           MCP-shaped tool manifest
  agent_run(goal, ...)    run the bounded agent loop, return the transcript

The agent tool shells out to prompt_loop.py so the server stays thin; for a
resident deployment, load the model once and call the loop in-process.
"""
import os
import subprocess
import sys

try:
    from mcp.server.fastmcp import FastMCP
except Exception as e:  # pragma: no cover
    raise SystemExit(
        "mcp is not installed; run `pip install mcp` to serve this file") from e

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from agent_protocol import TOOLS, call_tool, tool_specs  # noqa

mcp = FastMCP("qwen7b-agent")


@mcp.tool()
def calc(expression: str) -> dict:
    """Evaluate a safe arithmetic expression."""
    return call_tool("calc", {"expression": expression})


@mcp.tool()
def now() -> dict:
    """Return the current UTC time."""
    return call_tool("now", {})


@mcp.tool()
def echo(text: str) -> dict:
    """Echo back a string."""
    return call_tool("echo", {"text": text})


@mcp.tool()
def agent_tools() -> list:
    """MCP-shaped manifest of the agent's tools."""
    return tool_specs(list(TOOLS))


@mcp.tool()
def agent_run(goal: str, rounds: int = 5, n: int = 96) -> str:
    """Run the bounded planner/executor loop and return its transcript."""
    here = os.path.dirname(os.path.abspath(__file__))
    cmd = [sys.executable, os.path.join(here, "prompt_loop.py"),
           "--goal", goal, "--mode", "agent",
           "--rounds", str(rounds), "--n", str(n), "--no-stream"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    return r.stdout + (r.stderr if r.returncode else "")


if __name__ == "__main__":
    mcp.run()
