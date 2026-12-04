# Agent protocol — fixed JSON, durable cycle memory, MCP-shaped tools

Status: 2026-12-04. The agent runs on the frozen v2 lane
(`qwen7b-cache-resid-v1.1`). It uses a strict JSON protocol, a loop-owned
subgoal stack, and a durable cycle memory with an automatic reflection
template. No fallback.

## Two-level context

| level | what | bound |
|---|---|---|
| working transcript | actions, tool results, actor outputs **within one cycle** | `--history-chars` (2000) |
| durable memory | append-only JSONL: notes and cycle summaries | `--memory-chars` brief (1500) |

At the start of a cycle the planner receives a **compact memory brief** built
from recent records, not the full transcript. At the end of the cycle a
**reflection template** compacts the transcript into one structured record.
This is the context-window loop: working set in, compact memory out.

## Planner calls

**Plan (per cycle):**
```json
{"todo": ["subgoal 1", "subgoal 2"]}
```

**Execute (one action per subgoal):**
```json
{"action": "next" | "tool" | "done",
 "instruction": "...",
 "tool": {"name": "calc", "arguments": {"expression": "..."}},
 "reason": "..."}
```

**Reflect (end of cycle, automatic):**
```json
{"summary": "one short paragraph",
 "completed": ["..."],
 "learned": ["..."],
 "open": ["..."],
 "next": "one concrete next goal, or an empty string"}
```

The loop owns the todo stack: it pops `todo[0]` after each completed action.
The reflection record is appended to memory, and `next` becomes the goal of the
following cycle.

## Memory store

JSONL, one record per line:

```json
{"ts": "...", "run": "...", "goal": "...",
 "kind": "note" | "cycle_summary" | "cycle_raw",
 "text": "...", "data": {...}}
```

- `note`: written by the `remember` tool.
- `cycle_summary`: written automatically after each cycle.
- `cycle_raw`: fallback if the reflection JSON cannot be parsed.

Default path is per run:
`/tmp/opencode/jobs/agent_memory/run_<timestamp>.jsonl`. Pass `--memory` to
continue the same store across runs.

## Bounds

| control | default | meaning |
|---|---:|---|
| `--agent-cycles` | 1 | hard cap on plan/execute/reflect cycles |
| `--rounds` | 5 | actions per cycle |
| `--max-total-tokens` | 2000 | plan + execute + reflect tokens |
| `--max-seconds` | 300 | wall-clock cap |
| `--max-tool-calls` | 5 | tool calls |
| `--summary-tokens` | 192 | reflection budget |
| `--memory-chars` | 1500 | brief size |

Agent mode clamps both `--agent-cycles` and `--rounds` to ≥1, so it cannot run
forever. If the reflection's `next` is empty, the chain stops early too.

## Tools (MCP-shaped)

| tool | input | output |
|---|---|---|
| `calc` | `{"expression": "..."}` | safe arithmetic result |
| `now` | `{}` | UTC timestamp |
| `remember` | `{"text": "...", "tags": [...]}` | appends a durable note |
| `recall` | `{"query": "...", "limit": n}` | matching / recent memories |
| `echo` | `{"text": "..."}` | optional; not in the default set |

Default tools: `calc,now,remember,recall`. `agent_protocol.py` prints the MCP
manifest (`name`, `description`, `input_schema`).

## Demos

**Closed task (one cycle):** “Use calc to compute (17*3+5)**2, then explain it.”

```
plan: ["Compute (17*3+5)**2 with the calc tool", "Explain the result in one sentence"]
tool calc -> 3136
actor: The result of computing (17*3+5)**2 is 3136.
summary: Calculated ... next: ""   -> stop (goal complete)
```

**Open task (three cycles):** a three-part rainbow guide, one part per cycle.

```
cycle 1 -> summary: "Explained how rainbows form."
           next: "Describe reflection and refraction in more detail."
cycle 2 -> memory brief: [cycle 1 summary]
           plan from the new goal, execute, summary
           next: "Explain specific examples ..."
cycle 3 -> memory brief: [cycle 1, cycle 2 summaries]
           plan 4 subgoals, execute, summary
stopped: cycle cap (3)
memory: 3 records
```

The planner in cycle 2 and cycle 3 sees only the compact summaries, not the
earlier transcripts.

**Memory tools:**

```
plan: ["remember the fact 'The sky is blue'", "recall it and state it"]
tool remember({"text": "The sky is blue", "tags": ["sky", "color"]})
tool recall({"query": "The sky is blue"})
   -> [{"kind": "note", "text": "The sky is blue"}]
```

## Context-window reading

This is the answer to “wouldn’t this be building the context window?”:
the full transcript is the working context; the reflection template is the
compaction; the memory brief is the rebuilt context for the next cycle. The
agent does not carry every prior token forward, only the decisions and open
work it chose to keep.

## Caveats

- Planner granularity: compound subgoals (“recall and state”) may collapse into
  one tool call. Split them in the plan, or add a narration step after tools.
- Qwen2-7B still occasionally emits prose or duplicate JSON; the parser takes
  the first balanced object, and the bounds stop the loop.
- Memory is append-only; there is no eviction or hierarchical summarization yet.
- The exact T2 bridge remains the guaranteed reference; this is a control and
  memory protocol, not a verification layer.

## Run

```bash
# one cycle with a tool
python3 prompt_loop.py \
  --goal "Use calc to compute (17*3+5)**2, then explain it in one sentence." \
  --mode agent --rounds 4

# three cycles with memory
python3 prompt_loop.py \
  --goal "Write a three-part guide to rainbows; one part per cycle." \
  --mode agent --agent-cycles 3 --rounds 3 \
  --memory /tmp/opencode/jobs/agent_memory/guide.jsonl

# MCP manifest
python3 agent_protocol.py

# optional MCP server (pip install mcp)
python3 mcp_server.py
```

## Artifacts

- `agent_protocol.py` — schema, parser, memory store, prompts, tools.
- `prompt_loop.py` — queue/chain/agent modes; agent cycles + reflection.
- `mcp_server.py` — optional FastMCP wrapper with `remember`/`recall`.
