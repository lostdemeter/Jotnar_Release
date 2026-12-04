# Agent protocol — fixed JSON, loop-owned plan, MCP-shaped tools

Status: 2026-12-04. The agent loop now uses a strict JSON protocol with an
explicit plan, instead of parsing prose. It runs on the frozen v2 lane
(`qwen7b-cache-resid-v1.1`), no fallback.

## Two planner calls

**Plan (once):**

```json
{"todo": ["subgoal 1", "subgoal 2"]}
```

**Execute (one action per subgoal):**

```json
{"action": "next" | "tool" | "done",
 "instruction": "required when action=next",
 "tool": {"name": "calc", "arguments": {"expression": "..."}},
 "reason": "short"}
```

The loop, not the model, owns the subgoal stack: after each completed action it
pops `todo[0]`. The planner cannot re-issue the same instruction forever; the
next call sees a different current subgoal.

## Bounds

| control | default | meaning |
|---|---:|---|
| `--rounds` | 5 | hard cap on executed subgoals/actions |
| `--max-total-tokens` | 2000 | all planner + actor tokens |
| `--max-seconds` | 300 | wall-clock cap |
| `--max-tool-calls` | 5 | tool calls |
| plan length | 2–5 | prompt-enforced |
| `--tools` | `calc,now,echo` | enabled tools |

Agent mode clamps `--rounds` to ≥1, so it cannot run forever. The queue/chain
modes still support `--cycles 0`, but agent mode does not.

## Tools (MCP-shaped)

| tool | input | output |
|---|---|---|
| `calc` | `{"expression": "..."}` | safe arithmetic result |
| `now` | `{}` | UTC timestamp |
| `echo` | `{"text": "..."}` | the text |

`agent_protocol.py --manifest` prints the MCP tool list
(`name`, `description`, `input_schema`). `mcp_server.py` is an optional
FastMCP wrapper exposing `calc`, `now`, `echo`, `agent_tools`, and
`agent_run`; it needs `pip install mcp`.

## Demo

Goal: “Use the calc tool to compute (17*3+5)**2, then explain the result in one
sentence.”

```
[plan] ["Compute (17*3+5)**2 with the calc tool", "Explain the result in one sentence"]

[agent 1/4] current: Compute (17*3+5)**2 with the calc tool
planner: {"action": "tool", "tool": {"name": "calc", "arguments": {"expression": "(17*3+5)**2"}}}
tool calc({"expression": "(17*3+5)**2"}) -> {"expression": "(17*3+5)**2", "result": 3136}

[agent 2/4] current: Explain the result in one sentence
planner: {"action": "next", "instruction": "Explain the result in one sentence"}
instruction: Explain the result in one sentence
The result of computing (17*3+5)**2 is 3136.

[agent stopped: todo empty (done)]
todo: []
tool calls: 1
```

The actor sees the tool result through the transcript context, so the
explanation is grounded in `3136`, not re-derived.

## Parser behavior

- Takes the **first balanced, valid JSON object** in the output; prose around
  it is ignored.
- If the plan is malformed, it falls back to `[goal]` as a single step.
- If an execute decision is malformed, the loop stops with a protocol error
  (it does not guess).
- Stop strings (`\nassistant`, `\nHuman:`, `\nUser:`, `\nSystem:`) cut chat
  role leakage from the actor output.

## Caveats

- Qwen2-7B still sometimes emits prose or duplicate JSON; the parser takes the
  first valid object, and the bounds stop the loop if the planner misbehaves.
- The plan can collapse to one subgoal; the prompt asks for 2–5 and gives a
  worked example, but it is not guaranteed.
- The actor is one v2 generation per subgoal; tool calls do not consume actor
  tokens.
- The exact T2 bridge remains the guaranteed reference; this is a control
  protocol, not a verification layer.

## Run

```bash
# tool-using agent
python3 bridge/qwen7b-l0-mlp/prompt_loop.py \
  --goal "Use the calc tool to compute (17*3+5)**2, then explain it in one sentence." \
  --mode agent --rounds 4

# tool manifest (MCP shape)
python3 bridge/qwen7b-l0-mlp/agent_protocol.py

# optional MCP server
pip install mcp
python3 bridge/qwen7b-l0-mlp/mcp_server.py
```

## Artifacts

- `agent_protocol.py` — schema, parser, planner/actor prompts, tool registry.
- `prompt_loop.py` — queue/chain/agent modes.
- `mcp_server.py` — optional FastMCP wrapper.
