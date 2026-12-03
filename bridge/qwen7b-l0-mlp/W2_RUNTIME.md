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

## Next

1. Socket/HTTP endpoint over the JSON-line protocol (`/health`,
   `/v1/jotnar/state`, OpenAI-compatible `/v1/chat/completions`).
2. Longer horizons and a real job queue; an n=8 cached job is ~537 s decode.
3. Optionally run the watchdog as a separate process to cover main-loop hangs.
