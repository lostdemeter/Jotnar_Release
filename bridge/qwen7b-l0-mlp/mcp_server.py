#!/usr/bin/env python3
"""Optional MCP server exposing the agent, workspace, verify, and data tools.

Requires the MCP SDK. This environment uses an isolated venv:
  python3 -m venv --system-site-packages /tmp/opencode/mcp_venv
  /tmp/opencode/mcp_venv/bin/pip install mcp
  /tmp/opencode/mcp_venv/bin/python bridge/qwen7b-l0-mlp/mcp_server.py

Supports both mcp 1.x (`FastMCP`) and 2.x (`MCPServer`).
"""
import os
import subprocess
import sys

try:
    from mcp.server.fastmcp import FastMCP as _Server  # mcp < 2
    MCP_API = "fastmcp"
except Exception:
    try:
        from mcp.server.mcpserver import MCPServer as _Server  # mcp >= 2
        MCP_API = "mcpserver"
    except Exception as e:  # pragma: no cover
        raise SystemExit(
            "mcp is not installed; create the venv described in the docstring"
        ) from e

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from agent_protocol import (TOOLS, MemoryStore, call_tool, set_memory,  # noqa
                            tool_specs)

WORKSPACE = os.path.abspath(os.environ.get(
    "QWEN_WORKSPACE", "/tmp/opencode/jobs/mcp_workspace"))
PLOT_DIR = os.environ.get("QWEN_PLOT_DIR", os.path.join(WORKSPACE, "plots"))
MEM = os.environ.get(
    "QWEN_AGENT_MEMORY", "/tmp/opencode/jobs/agent_memory/mcp.jsonl")
os.makedirs(WORKSPACE, exist_ok=True)
os.makedirs(PLOT_DIR, exist_ok=True)
os.environ["QWEN_WORKSPACE"] = WORKSPACE
os.environ["QWEN_PLOT_DIR"] = PLOT_DIR
os.environ.setdefault("QWEN_SANDBOX", "bwrap")
set_memory(MemoryStore(MEM, goal="mcp"))

mcp = _Server("qwen7b-agent")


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
def workspace_list(path: str = ".", recursive: bool = False,
                   limit: int = 200) -> dict:
    """List files under the workspace."""
    return call_tool("workspace_list", {"path": path, "recursive": recursive,
                                        "limit": limit})


@mcp.tool()
def workspace_read(path: str, max_chars: int = 20000) -> dict:
    """Read a text file under the workspace or plot root."""
    return call_tool("workspace_read", {"path": path,
                                        "max_chars": max_chars})


@mcp.tool()
def workspace_write(path: str, text: str = "",
                    lines: list[str] | None = None,
                    append: bool = False) -> dict:
    """Write or append a text file under the workspace."""
    args = {"path": path, "append": append}
    if lines is not None:
        args["lines"] = lines
    else:
        args["text"] = text
    return call_tool("workspace_write", args)


@mcp.tool()
def workspace_run(code: str = "", file: str = "",
                  code_lines: list[str] | None = None,
                  cwd: str = ".", timeout_s: float = 10) -> dict:
    """Run Python in the bubblewrap sandbox."""
    args = {"cwd": cwd, "timeout_s": timeout_s}
    if file:
        args["file"] = file
    elif code_lines is not None:
        args["code_lines"] = code_lines
    else:
        args["code"] = code
    return call_tool("workspace_run", args)


@mcp.tool()
def verify(check: str, path: str = "", contains: str = "",
           width: int | None = None, height: int | None = None,
           min_bytes: int = 0, keys: list[str] | None = None,
           value: float | str | None = None,
           expected: float | str | None = None,
           code: str = "", timeout_s: float = 10) -> dict:
    """Run a verification check (file/image/text/json/value/python)."""
    args = {"check": check}
    if path:
        args["path"] = path
    if contains:
        args["contains"] = contains
    if width is not None:
        args["width"] = width
    if height is not None:
        args["height"] = height
    if min_bytes:
        args["min_bytes"] = min_bytes
    if keys:
        args["keys"] = keys
    if value is not None:
        args["value"] = value
    if expected is not None:
        args["expected"] = expected
    if code:
        args["code"] = code
    if timeout_s:
        args["timeout_s"] = timeout_s
    return call_tool("verify", args)


@mcp.tool()
def csv_stats(path: str, column: str, out: str = "",
              group_by: str = "") -> dict:
    """Compute stats for a numeric CSV column."""
    args = {"path": path, "column": column}
    if out:
        args["out"] = out
    if group_by:
        args["group_by"] = group_by
    return call_tool("csv_stats", args)


@mcp.tool()
def template_list() -> dict:
    """List safe data/script templates."""
    return call_tool("template_list", {})


@mcp.tool()
def template_run(name: str, args: dict | None = None,
                 timeout_s: float = 20) -> dict:
    """Run a safe template (csv_mean, csv_group_mean, csv_plot, ...)."""
    return call_tool("template_run", {"name": name, "args": args or {},
                                      "timeout_s": timeout_s})


@mcp.tool()
def plot(expr: str = "", x: list[float] | None = None,
         y: list[float] | None = None, x_min: float = 0.0,
         x_max: float = 10.0, steps: int = 100, kind: str = "line",
         title: str = "", xlabel: str = "x", ylabel: str = "y",
         name: str = "plot") -> dict:
    """Render a line/bar/scatter plot to PNG."""
    args = {"kind": kind, "title": title, "xlabel": xlabel,
            "ylabel": ylabel, "name": name}
    if expr:
        args.update({"expr": expr, "x_min": x_min, "x_max": x_max,
                     "steps": steps})
    else:
        args.update({"x": x or [], "y": y or []})
    return call_tool("plot", args)


@mcp.tool()
def image(op: str, input_path: str = "", name: str = "image") -> dict:
    """Inspect/transform the last or given plot image."""
    args = {"op": op, "name": name}
    if input_path:
        args["input_path"] = input_path
    return call_tool("image", args)


@mcp.tool()
def say(text: str, out: str = "speech.wav", voice: str = "",
        length_scale: float = 1.0, play: bool = False) -> dict:
    """Synthesize text to a WAV file with Piper; optionally play it."""
    args = {"text": text, "out": out, "length_scale": length_scale,
            "play": play}
    if voice:
        args["voice"] = voice
    return call_tool("say", args)


@mcp.tool()
def transcribe(path: str, model: str = "small", language: str = "",
               host: str = "") -> dict:
    """Transcribe an audio file with faster-whisper."""
    args = {"path": path, "model": model}
    if language:
        args["language"] = language
    if host:
        args["host"] = host
    return call_tool("transcribe", args)


@mcp.tool()
def remember(text: str, tags: list[str] | None = None) -> dict:
    """Append a durable note to cycle memory."""
    return call_tool("remember", {"text": text, "tags": tags or []})


@mcp.tool()
def recall(query: str = "", limit: int = 5) -> dict:
    """Search cycle memory, or return recent entries."""
    return call_tool("recall", {"query": query, "limit": limit})


@mcp.tool()
def agent_tools() -> list:
    """MCP-shaped manifest of all agent tools."""
    return tool_specs(list(TOOLS))


@mcp.tool()
def agent_run(goal: str, rounds: int = 5, cycles: int = 1,
              n: int = 96, tools: str = "", sandbox: str = "bwrap") -> str:
    """Run the bounded agent loop and return its transcript."""
    here = os.path.dirname(os.path.abspath(__file__))
    cmd = [sys.executable, os.path.join(here, "prompt_loop.py"),
           "--goal", goal, "--mode", "agent",
           "--rounds", str(rounds), "--agent-cycles", str(cycles),
           "--n", str(n), "--no-stream",
           "--memory", MEM, "--workspace", WORKSPACE,
           "--sandbox", sandbox]
    if tools:
        cmd += ["--tools", tools]
    r = subprocess.run(cmd, capture_output=True, text=True)
    return r.stdout + (r.stderr if r.returncode else "")


if __name__ == "__main__":
    mcp.run()
