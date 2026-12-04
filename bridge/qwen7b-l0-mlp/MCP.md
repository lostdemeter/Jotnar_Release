# MCP server

Status: 2026-12-04. `mcp_server.py` exposes the agent, workspace, verify, and
data tools over MCP. It supports both MCP 1.x (`FastMCP`) and 2.x
(`MCPServer`).

## Setup

The system Python is PEP 668 managed, so the SDK lives in an isolated venv that
still sees the model stack:

```bash
python3 -m venv --system-site-packages /tmp/opencode/mcp_venv
/tmp/opencode/mcp_venv/bin/pip install mcp
/tmp/opencode/mcp_venv/bin/python bridge/qwen7b-l0-mlp/mcp_server.py
```

The server chooses `FastMCP` on 1.x and `MCPServer` on 2.x automatically.

## Tools (17)

`calc`, `now`, `echo`, `workspace_list`, `workspace_read`, `workspace_write`,
`workspace_run`, `verify`, `csv_stats`, `template_list`, `template_run`,
`plot`, `image`, `remember`, `recall`, `agent_tools`, `agent_run`.

- `workspace_run` is bubblewrap-sandboxed (`QWEN_SANDBOX=bwrap` by default).
- `verify` accepts file/image/text/json/value/python checks.
- `template_run` runs the safe templates (`csv_mean`, `csv_group_mean`,
  `csv_plot`, `text_wordcount`) inside the sandbox.
- `agent_tools()` returns the full MCP-shaped manifest.
- `agent_run(goal, rounds, cycles, n, tools, sandbox)` shells out to
  `prompt_loop.py` with the venv Python and the shared workspace/memory.

## Verified

- **17 tools registered** under MCP 2.x (`MCPServer`).
- `workspace_write` → `csv_stats` → `verify`:
  `mean: 6`, text check ok.
- `template_run("csv_mean", ...)` → `{"count": 5, "mean": 6.0}` in `bwrap`.
- `template_run("csv_plot", ...)` → 840×540 PNG; image check ok.
- `agent_run("Use calc to compute 2 + 2. Then explain ...")` ran end-to-end:
  plan, calc `4`, summary, 377 tokens, 9.0 s.

## Client config

```json
{
  "mcpServers": {
    "qwen7b-agent": {
      "command": "/tmp/opencode/mcp_venv/bin/python",
      "args": ["/home/balrog/Documents/OpenCode/jotnar-bridge/bridge/qwen7b-l0-mlp/mcp_server.py"],
      "env": {
        "QWEN_WORKSPACE": "/tmp/opencode/jobs/mcp_workspace",
        "QWEN_PLOT_DIR": "/tmp/opencode/jobs/mcp_workspace/plots",
        "QWEN_AGENT_MEMORY": "/tmp/opencode/jobs/agent_memory/mcp.jsonl",
        "QWEN_SANDBOX": "bwrap"
      }
    }
  }
}
```

## Caveats

- stdio transport by default; no authentication or remote exposure.
- The server runs in the MCP venv; sandboxed scripts use `/usr/bin/python3`
  plus `PYTHONPATH` to `~/.local`, so the venv does not leak into the sandbox.
- `agent_run` reloads the model per call; for a resident service, load once and
  call the loop in-process.
- The 7B planner still occasionally repeats a tool instead of switching to
  `next`; the loop and verify step bound the damage.
