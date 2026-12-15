# Architecture

```
OpenAI client
      │  POST /v1/chat/completions
      ▼
longboat.server                     the product surface
      │  mode = passthrough | agent | exact
      ▼
longboat.agent.run_model_loop       the loop: render → generate → parse → dispatch
      │                                   ▲
      │  CALL {"name":"jotnar", ...}      │ tool result
      ▼                                   │
MCPClient (stdio JSON-RPC)  ──────────────┘
      │
      ▼
jotnar-mcp-v2                       the gate: scope, check, verify, run, certify
      │
      ▼
typed-stream engine
```

The model is never in the trust path. It produces a `CALL` line; the gate
produces `ok`/`error`. `derive_verdict()` reads only the second.

## Layers

| layer | file | depends on |
|---|---|---|
| HTTP surface | `longboat/server.py` | stdlib `http.server` |
| agent loop | `longboat/agent.py` | stdlib `subprocess` |
| model | `longboat/backends/ollama.py` | stdlib `urllib` |
| gate | external `jotnar-mcp-v2` | — |

No runtime dependencies. That is deliberate: the deploy target may have no pip,
and a verification endpoint that cannot be installed is not a verification
endpoint.

## Why the verdict is derived, not reported

A model can write "the gate passed" without having called it, or after a call
that returned `ok: false`. Both are indistinguishable in prose. So the verdict
is computed from the recorded tool calls:

- no gate call → `unverified`
- any `ok: false` → `fail` (and HTTP 422)
- all `ok: true` → `pass`
- anything unparseable → `unverified`

`unverified` is the fallback in every ambiguous case. A gate that cannot say no
is not a gate; a verdict that defaults to success is not a verdict.

## Backend interface

A backend is either:

```python
generate_chat(messages, n=...) -> str          # chat level
generate_tokens(prompt, n=..., tok=...) -> ids # token level, legacy lanes
```

The loop picks chat mode when `generate_chat` exists. An Ollama-served model has
already been templated and detokenised server-side, so a token round-trip is
both wasteful and unavailable on a box with no tokenizer.

## Constraints worth knowing

**The MCP transport is stdio.** One process per client, one stdout, one request
counter. Concurrent requests need a pool of clients, and a borrowed client must
be exclusive or replies interleave. `MCPPool` does that with a bounded queue.

**Read and write calls have different costs.** `check`/`verify`/`run` are
sub-second; `certify` emits C and compiles, and can take minutes. They share a
pool here; a larger deployment should split the queues.

**Emitted artifacts are not portable.** A non-FPU artifact compiled for one CPU
can `SIGILL` on another. Compile on target, or build with a baseline `-march`.

**Backend errors are surfaced, not retried.** An Ollama failure (for example a
transient `CUBLAS_STATUS_ALLOC_FAILED` during model reload) returns 503 with the
backend's own text. Silent retries would hide the failure mode.

**Streaming is coarse.** One chunk carries the whole message. The agent loop
interleaves generation with tool calls, so incremental token streaming needs
step-level events, which are not implemented.

## Extension points

- **New backend**: implement `generate_chat`; register in `make_backend`.
- **New mode**: add to `MODES` and branch in `Server.run_turn`; keep verdict
  derivation out of the model path.
- **New gate tool**: add to `GATE_TOOLS` only if it can return `ok: false`.

## Measured

Pool exclusivity was checked with `tests/loadtest.py`, because the failure mode
is a *wrong answer*, not a crash: two threads on one client would interleave
replies and return another request's result.

| scenario | result |
|---|---|
| 8 × `exact`, 2 workers | 8/8 correct, 12.5 s wall, one tool sequence |
| 8 × `exact`, 4 workers | 8/8 correct, 6.5 s wall |
| 4 × `agent`, 4 workers | 4/4 correct, 22.6 s wall, same tool sequence |

Wall time halving with worker count is the evidence that the pool parallelises
rather than serialising. What this does not show is behaviour under a slow or
failing model, many more clients, or a mix of read and write gate calls; those
are unmeasured.
