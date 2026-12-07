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

## Hierarchical memory

Records carry a `level`:

| level | content |
|---|---|
| 0 | notes and cycle summaries |
| 1 | epoch summary of a batch of L0 records |
| 2 | epoch summary of a batch of L1 summaries |
| … | up to `--max-level` |

An epoch summary stores `data.covers = [source_id, ...]`,
`data.source_level`, `count`, `facts`, `open`, and `next`.

Compaction runs automatically after each cycle:

- If a level has at least `--compact-every` uncovered records, the oldest
  `--compact-batch` are summarized by the model into one level+1 record.
- The loop repeats, so L0 folds into L1, L1 into L2, and so on.
- At `--max-level` the target is the same level: **root consolidation** keeps
  the uncovered top bounded instead of accumulating.
- The brief prefers the highest-level summaries plus recent uncovered records;
  covered raw records are hidden.

`--prune` archives covered records to `<memory>.archive` and rewrites the
active file; `--archive-max-mb` rotates the archive to `.1`, `.2`, … when it
grows. `recall` searches the active file and all archives. The **brief** stays
bounded, and pruning keeps the active file bounded too.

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
| `--compact-every` | 6 | records at a level before compaction |
| `--compact-batch` | 4 | records folded into one summary |
| `--max-level` | 3 | highest source level to compact |
| `--archive-max-mb` | 8 | rotate the archive above this size |

Agent mode clamps both `--agent-cycles` and `--rounds` to ≥1, so it cannot run
forever. If the reflection's `next` is empty, the chain stops early too.

## Tools (MCP-shaped)

| tool | input | output |
|---|---|---|
| `calc` | `{"expression": "..."}` | safe arithmetic result |
| `now` | `{}` | UTC timestamp |
| `remember` | `{"text": "...", "tags": [...]}` | appends a durable note |
| `recall` | `{"query": "...", "limit": n}` | matching / recent memories |
| `plot` | `{"expr": "x**2", "x_min": 0, "x_max": 10, "steps": 11}` or `x`/`y` arrays | PNG path |
| `image` | `{"op": "edges", "input_path": "last"}` | PNG path + width/height/mean |
| `workspace_list` | `{}` | files under the workspace |
| `workspace_read` | `{"path": "notes.txt"}` | text + size |
| `workspace_write` | `{"path": "notes.txt", "lines": [...]}` | bytes written |
| `workspace_run` | `{"file": "script.py"}` | stdout/stderr + exit code |
| `verify` | `{"check": "image", "path": "...", "width": 840, "height": 540}` | ok + detail |
| `say` | `{"text": "...", "out": "speech.wav", "play": false}` | WAV path, duration, sample rate |
| `audio_devices` | `{"host": "mintsession2"}` | sinks, sources, cards |
| `transcribe` | `{"path": "speech.wav", "model": "small"}` | text + segments |
| `csv_stats` | `{"path": "data.csv", "column": "y"}` | count/mean/min/max/stdev |
| `template_list` | `{}` | safe template schemas |
| `template_run` | `{"name": "csv_mean", "args": {...}}` | sandboxed stdout/stderr |

Templates: `csv_mean`, `csv_group_mean`, `csv_filter`, `csv_plot`,
`json_summary`, `text_upper`, `sum_numbers`, `text_wordcount`.
| `echo` | `{"text": "..."}` | optional; not in the default set |

Default tools: `calc, now, remember, recall, plot, image, verify,
workspace_list/read/write/run, csv_stats, template_list, template_run`.
`say` is opt-in with `--tts`; `transcribe` is opt-in with `--stt`. Both add
`audio_devices`. `say` is on demand only; `QWEN_TTS=0` disables it. See
`TTS.md` and `STT.md`.

`plot` and `image` maintain a **LAST ARTIFACT** pointer; the planner prompt
includes it, and `image` falls back to it when `input_path` is omitted or
`"last"`. That is what makes plot → edges → explain a real chain. `agent_protocol.py` prints the MCP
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

**Hierarchical compaction (8 cycles, `--compact-every 3 --compact-batch 2`):**

```
cycle 3: [memory compact] L0 x2 -> L1: In the forest at dusk, a fox finds a lantern...
cycle 5: [memory compact] L0 x2 -> L1: The fox navigates through the forest at night...
cycle 7: [memory compact] L0 x2 -> L1: The fox investigates the area...
         [memory compact] L1 x2 -> L2: A fox in the forest at dusk finds a lantern...
cycle 8 brief:
  - [L2:epoch_summary] A fox in the forest at dusk finds a lantern, using it to navigate...
  - [L1:epoch_summary] The fox investigates the area around and cautiously approaches...
  - [L0:cycle_summary] The fox cautiously approaches the lantern to examine its surroundings...
```

The old raw records covered by the L1/L2 summaries are hidden from the brief,
so the context stays bounded even as the file grows.

**Memory tools:**

```
plan: ["remember the fact 'The sky is blue'", "recall it and state it"]
tool remember({"text": "The sky is blue", "tags": ["sky", "color"]})
tool recall({"query": "The sky is blue"})
   -> [{"kind": "note", "text": "The sky is blue"}]
```

## Verification and workspace

- `verify` checks file/image/audio/JSON/text/values/Python, and the planner has
  a first-class `action=verify` with a `checks` list.
- A failed check queues `Fix the failed verification: …` as the next subgoal.
- `workspace_write` supports `lines` arrays; `workspace_run` supports `code`,
  `code_lines`, or `file`, with a 10 s default timeout and a minimal env.
- Writes stay under `QWEN_WORKSPACE`; reads also allow `QWEN_PLOT_DIR`.
- `workspace_run` is **bubblewrap-sandboxed** by default (`--sandbox
  bwrap|auto|off`): no network, read-only system, rw workspace, resource
  limits. See `SANDBOX.md`. It is per-task isolation, not a multi-tenant
  security boundary.
- `workspace_run` preflights syntax and a **stdlib import allowlist**; a failed
  tool call queues a repair instead of advancing the subgoal. Templates are
  trusted and may use matplotlib.
- `verify` returns structured details (`expected`/`actual`, `sample`,
  `missing`, `delta`, `stdout`/`stderr`), which feed the repair prompt.

## Task suite

`agent_tasks.py` runs sixteen end-to-end tasks with fresh memory/workspace/plot
dirs: plot/explain, plot/edges, plot/grayscale, plot/verify, calc, memory,
three workspace tasks, and seven data/template tasks. **16/16 pass**, no
protocol errors, 387–1249 tokens and 15–35 s per task. See `TASK_SUITE.md`.

```bash
python3 bridge/qwen7b-l0-mlp/agent_tasks.py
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
- The memory file is append-only; hierarchical compaction bounds the **brief**,
  not the file. A future step can archive or prune covered records.
- Compaction is model-driven; a parse failure falls back to a deterministic
  concatenation and is marked `fallback: true`. Coverage is a list of source
  IDs, not a global range.
- `--continue-if-empty` is a demo aid: if a summary has no `next` but cycles
  remain, it continues from the original goal. Without it, an empty `next`
  stops the chain.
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
  --mode agent --agent-cycles 8 --rounds 1 \
  --compact-every 3 --compact-batch 2 --max-level 3 \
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
