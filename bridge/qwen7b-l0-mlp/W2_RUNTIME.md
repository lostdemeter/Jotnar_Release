# W2 runtime — dependency-sealed queue and watchdog

Status: 2026-12-03. `job_queue.py` drives the persistent `qwen_service.py`.
A job starts only when every dependency has a sealed manifest
(`state=done`, `verdict=pass`); a fail, a stale heartbeat, or a dead service
stops the queue and seals fail. Completion is the manifest, not a schedule.

## Components

- `queue.json` — `{queue, batch, jobs:[{id, prompts, n, ref, deps}]}`.
- `qwen_service.py` — long-lived worker. Loads the MLP into RAM (74 s) and the
  attention/head into tmpfs (25 s) once, prints `READY`, then serves JSON-line
  jobs. Per-prompt prefill states are cached; progress goes to stderr.
- `job_queue.py` — starts the service, waits for `READY`, checks dependencies,
  sends each job, copies the service manifest into the queue job dir, and seals
  the queue manifest. A watchdog thread uses the service's stderr progress as a
  heartbeat (300 s timeout) and checks process liveness.
- `status.json` — live state/job/verdict/heartbeat; `manifest.json` — the seal.

## Pass gate

Two jobs, p1–p8, n=2; j2 depends on j1:

| job | elapsed | verdict |
|---|---:|---|
| j1 (no deps) | 76.9 s | pass |
| j2 (dep j1) | 77.0 s | pass |
| **QUEUE** | **246.1 s** (incl. service load) | **pass** |

Status `done`, queue manifest `pass`, both job manifests `pass`.

## Fail gate

`queue_fail.json` replaces p8 with `pX` (no prepared prompt):

```
QUEUE FAIL: service closed during bad
```

Queue manifest `verdict=fail`, status `failed`, no next job runs. The watchdog
and the EOF path both stop the queue; it does not hang.

## HTTP endpoint (`qwen_http.py`)

A long-lived `ThreadingHTTPServer` spawns the worker once and serves:

```
GET  /health
GET  /v1/models
GET  /v1/jotnar/state
POST /v1/chat/completions      (synchronous, OpenAI-shaped)
POST /v1/jotnar/jobs           (async; returns a job id)
GET  /v1/jotnar/jobs/<id>
```

The port is bound **before** the worker is spawned, so a bind conflict does not
leak a 35 GB worker. `/health` is 503 while the worker loads and 200 when ready.
Unknown prompts are refused with 400; the exact lane supports the prepared
p1–p8 five-token prompts.

Test on `:8899`:

| request | result |
|---|---|
| `/health` | ready after ~95 s |
| `/v1/models` | `qwen2-7b-instruct-t2-exact` |
| chat p1, n=2 | `" Paris."`, tokens `[12095,13]`, verdict pass |
| async job p1, n=2 | queued → done, `" Paris."`, verdict pass |

The service stays up across requests: the load and the prefill cache are reused.

## Next

1. Variable-length prompts, or a real queue driving the async endpoint.
2. Longer horizons; an n=8 cached job is ~537 s decode.
3. Optionally run the watchdog as a separate process for main-loop liveness.
