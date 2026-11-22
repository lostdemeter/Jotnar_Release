# Fleet admission: telemetry, leases, priority, and the interactive SLO

**Status:** experimental (phase 2) — the device gates last passed on the live
CUDA/HIP fleet on 2026-11-22 and were not re-run when this branch was
integrated. Treat the SLO and exactness numbers below as historical evidence,
not a per-host claim.
**Scope:** controller-side planning above the executors; executors only report

The workload controller is now a **fleet controller** for batch and interactive
work on the same executors. It can see live executor state, reserve capacity,
admit or defer batch work, and explain every decision in the receipt.

> North star: a distributed machine that runs typed dataflow graphs and can
> prove, for every stage, what ran, where, why, and whether it matched the
> reference.

## Boundary

```text
jotnar-noded          model-blind listing execution; reports health
jotnar-gpu-runner     target-aware GPU execution; reports health
jotnar-native-runner  model-blind process execution; reports health
jotnar-workload       planning, leases, admission, ledger, receipt
jotnar-doom-coord     interactive streaming coordinator; registers leases
jotnar-fleet          read-only status/audit of the shared directory
```

Discovery stays static inventory. Live telemetry is a request/response call.
No executor gains placement policy; no placement decision moves into a runner.

## Telemetry

`health` is a normal framed request on the job contract, authenticated by the
existing token:

```json
{"v": 1, "id": 7, "type": "health", "auth": "..."}
```

```json
{
  "type": "health-ok", "ok": true,
  "schema": "jotnar.executor.health/1",
  "kind": "gpu", "target": "cuda", "arch": "sm_120",
  "ts_ms": 1763700000000, "uptime_ms": 812345,
  "limits": {"workers": null, "queue": null, "max_frame": 67108864},
  "activity": {"queued": 0, "running": 1, "retained": 14,
               "warm_workers": 2, "warm_artifacts": 2,
               "queued_interactive": 0, "queued_serving": 0,
               "queued_batch": 0, "served_interactive": 0,
               "batch_quantum": 8},
  "jobs": [{"id": "gpu-...-41", "state": "running",
            "created_ms": 0, "started_ms": 0, "finished_ms": null,
            "elapsed_ms": 90}]
}
```

`jobs` is a bounded window (last 32). `workers`/`queue` are `null` where the
executor has no fixed pool; the GPU and native runners spawn one thread per job
today. The controller snapshots the reply and records `age_ms`; a failed
health call is recorded, not fatal.

The CPU node, GPU runner, and native runner all implement `health`. `ping`
remains the cheap static probe; `job-list` remains result-store bookkeeping.
No live telemetry is advertised over mDNS.

## Leases

A lease is a reservation, not a lock, VM, or container. All participants share
one `--fleet-dir`; the controller and the DOOM coordinator write the same
directory.

`jotnar.lease/2` separates **what is reserved** (`reservation`) from **how the
owner's jobs are prioritized** (`job_class`). That split is the phase-2 fix:
the model server holds an exclusive interactive-class reservation while its
stage jobs run as `serving`, so DOOM's `interactive` frames still win on any
target they share.

```json
{
  "schema": "jotnar.lease/2",
  "id": "jotnar-model-serve_12345-hip-exclusive-12345-1763700000000",
  "owner": "jotnar-model-serve:12345:1763700000000",
  "reservation": "exclusive",
  "job_class": "serving",
  "target": "hip",
  "gpu_contexts": 1,
  "cpu_slots": 0,
  "deadline_ms": null,
  "affinity": {"prefer": [], "avoid": ["cuda"]},
  "created_ms": 0, "renewed_ms": 0, "expires_ms": 0,
  "pid": 12345,
  "note": "jotnar-model-serve loop"
}
```

- `reservation` is `exclusive` or `shared`. An exclusive lease is target-wide:
  a second exclusive lease, or a shared lease behind it, is refused with the
  holder named in the error. A shared lease consumes `gpu_contexts` from the
  controller's declared capacity and can coexist within it.
- `job_class` is `interactive`, `serving`, or `batch`. Runner priority is
  interactive → serving → batch; the batch quantum still bounds batch
  starvation. Old clients that send only `class` are read as `job_class`.
- `gpu_contexts` is the unit (1 today; explicit for a future partitioned GPU).
  `cpu_slots` is recorded for the controller host in B. `deadline_ms` is
  carried and recorded now; ordering is C. `affinity` is recorded, not planned
  by the fleet.
- Expiry is mandatory. A lease that is not renewed is gone; a killed owner
  leaks at most one expiry interval.
- The DOOM coordinator registers one interactive lease per GPU target before
  its frame loop (before `frames.jsonl` exists), renews it each frame, and
  revokes it on exit. Streams skip a lease on an unreachable endpoint and
  record the skip, so a dead endpoint does not claim a target another workload
  reserves exclusively.
- The batch controller holds an expiring admission per in-flight GPU stage.
- Enforcement is **advisory**: the controller refuses to over-admit, but the
  runner still accepts what it is given. The receipt says so.
- `jotnar.lease/1` files are read with defaults: `reservation=shared`,
  `job_class=class`, `gpu_contexts=slots`, `cpu_slots=0`, no deadline, and
  empty affinity. Capacity is the controller's declaration, so an interactive
  `/1` lease keeps its slot count; it is not silently made exclusive.
  New writers emit `/2`.

DOOM calibration uses 7 probes by default. Three probes produced splits from
69 to 115 CUDA columns across runs because the CUDA samples were noisy; 7 kept
the interactive p99 under budget in consecutive alone runs.

## Priority and admission

A reservation decides *whether* a target is available; the job class decides
*which queued job runs next*.

| reservation | work | policy |
|---|---|---|
| exclusive | model serving on its reserved GPU | consumes the whole target; a second exclusive or a shared lease behind it is refused; batch admissions defer with the holder named |
| shared | DOOM/stream interactive leases, model workload leases | consumes `gpu_contexts`; batch is admitted only into capacity not reserved by live shared leases |

| job class | work | runner policy |
|---|---|---|
| interactive | DOOM frames, deadline-bound in C | first |
| serving | model decode/serving stages | after interactive, before batch |
| batch | GPU pipeline stages, export chunks | idle windows plus the batch quantum |

`--fleet-slots` is the controller's declared capacity per target (default `1`).
A shared interactive lease with `gpu_contexts = 1` therefore consumes one slot
while it is live; batch work defers rather than sharing the GPU. This is a
measured choice: on the current fleet one co-resident batch stage pushed DOOM
p99 from ~58 ms to ~71 ms against a 66 ms budget. The batch work is deferred,
not rejected, and proceeds FIFO when the lease ends.

Algorithm (under one fleet lock):

1. reap expired leases, admissions, and waiters;
2. if a live exclusive lease exists on the target, `available = 0` and the
   reason names the exclusive holder;
3. otherwise sum live shared `gpu_contexts`;
4. grant if `in_flight_batch < capacity - shared_contexts` and this waiter is
   the oldest waiter for the target;
5. otherwise refresh the waiter and retry with a short backoff;
6. after `--fleet-max-wait-ms` reject with a recorded reason.

Lease registration is checked under the same lock: an exclusive lease is
refused if another owner holds anything on the target; a shared lease is
refused behind an exclusive one or beyond the declared capacity. Registration
does not wait; batch admission keeps the FIFO waiters.

Waiters are ordered by original `requested_ms` (tie: id), which gives FIFO and
round-robin across independent clients. A dead waiter expires in 2 s; an
admission expires with the stage; a rejection is a recorded policy outcome,
never a silent skip.

Per-stage receipt record:

```json
{
  "target": "hip", "class": "batch",
  "reservation": "shared", "job_class": "batch",
  "decision": "rejected",
  "waited_ms": 812, "attempts": 18, "deferrals": 18,
  "reason": "admission wait exceeded 800 ms: target hip is exclusively reserved by jotnar-model-serve:12345 (lease ..., 1 context(s), expires ...)",
  "capacity": 2, "interactive_slots": 0, "reserved_contexts": 0,
  "exclusive": true, "in_flight_batch": 0,
  "gpu_contexts": 1, "cpu_slots": 0, "deadline_ms": null,
  "lease_ids": ["jotnar-model-serve_12345-hip-exclusive-..."],
  "exclusive_leases": [{"id": "...", "reservation": "exclusive", "job_class": "serving"}],
  "interactive_leases": [{"id": "...", "reservation": "exclusive", "job_class": "serving"}]
}
```

The record keeps the leases seen during deferral even if they expired before
the grant, so the receipt shows *why* the work waited. `interactive_leases` is
the legacy name for all live leases on the target; `exclusive_leases` is the
subset that reserved it exclusively. The stage entry also carries a `lease`
object with the id/owner/reservation/job class/contexts.

## Runner-side priority (D1b)

Controller admission alone defers all batch work while a lease reserves the
target. To let an export make progress on the same fleet, the GPU runner
enforces its own execution bound:

- one execution lane per runner (`workers: 1`);
- interactive jobs are served first, then serving, then batch;
- batch jobs run in the idle window when both higher queues are empty;
- `--batch-quantum N` (default 8) forces a batch turn after that many
  higher-priority jobs if the stream never idles, so batch cannot starve;
- `--queue-limit N` (default 64) bounds the queue and reports `queue-full`.

The job header carries `job_class`, `reservation`, `lease_id`, and
`deadline_ms`. Old headers that only carry `class` keep working; `serving` is
the only new class. `health` reports `queued_interactive`, `queued_serving`,
`queued_batch`, and `served_interactive` (the count of higher-priority turns
since the last batch turn).

The controller reserves the extra slot with `--fleet-slots 2` (1 interactive +
1 batch). The admission record shows capacity 2, one shared context, and the
leases seen; the runner health shows the class queue counts and the quantum.
The interactive SLO still holds because the batch job is small enough to fit
the inter-frame gap; the export gate uses 64x64x3 chunks for DOOM.

## Fleet status and audit

`jotnar-fleet` reads the same directory and makes it legible:

```sh
jotnar-fleet status --fleet-dir DIR [--capacity N] [--json]
jotnar-fleet audit  --fleet-dir DIR [--capacity N] [--json] [--reap]
```

`status` prints per-target capacity, live leases (owner, reservation, job class,
contexts, expiry), in-flight batch admissions, waiters, available contexts, and
a verdict. `audit` checks schema, expiry, owner, id/file-stem agreement,
duplicate ids, timestamp order, capacity math, and exclusive conflicts; it
exits nonzero on an anomaly. `--reap` is the only mutation and removes expired
leases/admissions/waiters; malformed and duplicate files are always reported,
never deleted. `--capacity` is the controller's declaration because the shared
directory does not store one.

`scripts/fleet_audit_gate.py` creates a clean directory, a real controller's
leases, and one crafted-bad directory per invariant; `scripts/fleet_reservation_gate.py`
proves exclusive refusal, shared-behind-exclusive refusal, batch deferral with
the exclusive lease named, and admission after release.

## Controller/CPU leases (B)

The controller/source/state owner is part of the fleet. A stream, the DOOM
coordinator, or the model server registers a **host lease** alongside its GPU
leases:

```json
{
  "schema": "jotnar.lease/2",
  "id": "jotnar-stream_12345-host:workstation-shared-12345-...",
  "owner": "jotnar-stream:12345",
  "reservation": "shared",
  "job_class": "interactive",
  "target": "host:workstation",
  "gpu_contexts": 0,
  "cpu_slots": 1,
  "created_ms": 0, "renewed_ms": 0, "expires_ms": 0,
  "note": "jotnar-stream controller/source/state owner"
}
```

- The target is `host:<hostname>` (from `JOTNAR_HOSTNAME` or `/etc/hostname`);
  the unit is `cpu_slots`, not GPU contexts, and `gpu_contexts` is 0.
- Several controllers can share one host pool. The pool is the controller's
  declared host capacity (default 4) and is separate from the GPU capacity.
  A host lease beyond the pool is refused with the holder named.
- `jotnar-stream`/`jotnar-doom-stream` use `--fleet-host-cpu-slots N` (default
  1, 0 disables) and `--fleet-host-capacity N` (default 4). `jotnar-doom-coord`
  has the same flags. `jotnar-model-serve` uses `--host-cpu-slots` and
  `--host-capacity`.
- The lease is renewed with the GPU leases. The stream summary records
  `fleet.host_lease`; the model server records it in `ready`, `health`, and its
  result receipt; the coordinator records it in `interactive_lease.host_lease`.
- `jotnar-fleet` takes per-target capacity:
  `--capacity 2 --capacity host:workstation=4`. Without the host override the
  default capacity applies to the host target too.
- B is reservation and evidence first. External CPU admission and enforcement
  are a follow-up; the host lease is advisory, like the GPU leases.

`scripts/fleet_cpu_lease_gate.py` runs a live DOOM stream with a host lease,
checks status/audit while it is live, measures the DOOM SLO, restarts the model
server's host lease, and refuses a second controller beyond the host pool.

## Deadline admission (C)

`deadline_ms` is an absolute Unix-millisecond deadline carried in the lease,
the job header, and the receipt. A deadline does not preempt: a running job
finishes.

- **Runner:** within `interactive`, queued jobs are ordered by earliest
  deadline first (EDF). Jobs without a deadline sort after jobs with one;
  submission order breaks ties. `serving` stays FIFO and is served before
  `batch`; the batch quantum is unchanged.
- **Stream:** each measured frame sets
  `frame_deadline_ms = now_ms + frame_budget` (the stream clock's `deadline_ms`,
  66 ms at 15 fps) and stamps it on every tile job. The frame receipt keeps
  `deadline_ms` as the budget and adds `frame_deadline_ms` and
  `late_ms = work_ms - budget`. Each tile records its own `deadline_ms` and
  `late_ms = done_ms - deadline_ms`.
- **Runner record:** `health` reports `deadline_ms` and
  `late_ms = finished_ms - deadline_ms` for a finished job. A negative
  `late_ms` means the job finished early.
- **Model/batch:** the model server may leave `deadline_ms` unset; batch jobs
  have none.
- Clocks are assumed roughly synchronized between the controller and the GPU
  hosts, as the shared fleet directory already assumes.

`scripts/fleet_deadline_gate.py` starts a long running job, queues a
later-deadline interactive job before an earlier-deadline one, and verifies
the earlier one runs first and both record lateness. It also checks a batch
job completes and a live stream records frame/tile deadlines while holding the
DOOM SLO.

## Interactive model serving (phase 2)

`jotnar-workload --fleet-class interactive` holds one shared interactive lease
per GPU target for the whole run instead of taking per-stage batch admissions.
The stage header job class is `interactive`, so the runner's priority gate
serves it with the same rule as DOOM. A concurrent batch export sees the lease
in the shared table, defers, and records the model lease id in the admission
record.

The model serving batch is a bounded graph of cached decode steps, not a
long-running server. It exists to hold the lease while the export waits and to
prove the model can share the fleet with the live DOOM stream.

The long-lived `jotnar-model-serve` loop exposed a limit on shared GPUs: the
model's warm workers and the DOOM tile workers alternate GPU contexts, and the
DOOM status wait grows to 100-450 ms even though the tile worker time is 0-1 ms.
The serving policy is therefore a **reserved slot**: the model runs on HIP and
DOOM runs its split with the HIP endpoint dead, failing the right tile over to
CUDA. The model registers an **exclusive serving** lease on HIP; DOOM registers
an exclusive interactive lease on CUDA (and skips the dead HIP endpoint). The
two workloads keep separate GPU contexts; the export defers behind the leases.
The serving gate:

```sh
python3 scripts/model_serve_gate.py --no-build \
  --out /tmp/opencode/model-serve-gate
```

```text
server     exclusive serving lease on HIP; new/continuation/eviction exact
DOOM       exclusive interactive lease on CUDA; p99 59, 0 over 66
export     deferred behind both exclusive leases, waited ~3.9 s, server lease named
```

This is coexistence with a reserved GPU, not a claim that the two can share one
GPU and hold the interactive SLO.

```sh
python3 scripts/model_lease_gate.py --no-build \
  --out /tmp/opencode/model-lease-gate
```

```text
model        causal checkpoint, 8 cached steps in one run
             shared interactive leases per target, logits 2.4e-6 vs numpy
export       deferred stages, waited ~0.4 s, receipt names the model lease
DOOM live    p99 56-61 ms, max 56-61, 0 over 66 (two consecutive runs)
```

The gate warms the model and export artifacts before the live stream; a
first-use build would otherwise look like an interactive-priority tail. The
model and export controllers run on the controller host, so their CPU load is
part of the measured system. The claim is coexistence and admission, not model
quality or a latency win.

## Interactive SLO

Budget = `1000 / fps` (66 ms at 15 fps).

- **Window:** every frame the coordinator records while batch clients are
  running.
- **p99:** ≤ budget.
- **max:** ≤ 2 × budget (132 ms), zero tolerance above it.
- **Paired control rule:** the contended p99 must stay within 10 ms of the
  DOOM-alone p99 (and within budget), and the contended max must not exceed the
  alone max or 2 × budget. This separates admission-control failures from
  executor-internal stalls.
- Batch side: every output matches the single-node reference, every client
  completes, and every admission is recorded with telemetry.

The gate records both the absolute SLO and the paired control rule, plus every
frame above the ceiling and which half (core, CUDA, HIP) dominated it.

For a `jotnar.stage/1` stage, the controller also validates the descriptor's
declared output kind/shape/bytes against the executor result. The descriptor's
`determinism` class is recorded; the current comparison mode is exact bytes,
so an `exact` verdict is a stronger outcome than a `float-agreement` claim.

## Commands

```sh
# Inspect / check a shared directory (read-only; --reap is explicit).
jotnar-fleet status --fleet-dir /tmp/opencode/fleet --capacity 2
jotnar-fleet audit  --fleet-dir /tmp/opencode/fleet --capacity 2 --json

# One shared directory for the coordinator and all batch clients.
python3 scripts/doom_gpu_contention_gate.py --no-build \
  --items 16 --size 128x128x3 --clients 4 \
  --out /tmp/opencode/fleet-a/contention

# Manual run:
jotnar-doom-coord ... --fleet-dir /tmp/opencode/fleet --lease-ms 3000
jotnar-workload --token test run ... \
  --fleet-dir /tmp/opencode/fleet --fleet-slots 1 \
  --fleet-max-wait-ms 60000

# New phase-2 gates.
python3 scripts/fleet_audit_gate.py --no-build --out /tmp/opencode/fleet-audit
python3 scripts/fleet_reservation_gate.py --no-build --out /tmp/opencode/fleet-reservation
python3 scripts/fleet_cpu_lease_gate.py --no-build --out /tmp/opencode/fleet-cpu-lease
python3 scripts/fleet_deadline_gate.py --no-build --out /tmp/opencode/fleet-deadline

# Host capacity is declared per target.
jotnar-fleet status --fleet-dir /tmp/opencode/fleet --capacity 2 \
  --capacity host:workstation=4
```

Without `--fleet-dir`, behavior is unchanged (best effort).

## Limits and stop conditions

- Advisory enforcement: a runner still accepts work from a client that does
  not honor the lease table. The token is trusted-LAN, not identity.
- The fleet directory must be on shared storage visible to all controllers and
  the coordinator; timestamps assume roughly synchronized clocks.
- Capacity is an integer context count, not GPU memory or bandwidth. There is
  no preemption of a running GPU kernel. An exclusive lease reserves the target
  in the table, not in the driver.
- A co-resident batch stage on the current CUDA/HIP pair materially degrades
  the interactive tail; the implemented policy reserves one batch slot and the
  runner time-slices with interactive > serving > batch priority. GPU
  partitioning or preemption of a running kernel is not implemented.
- Rare 200 ms+ executor stalls were present even in the DOOM-alone baseline
  on an idle-clock GPU. On the current CUDA host, persistence mode plus a
  210 MHz clock floor removed them (three consecutive post-fix gates had zero
  stalls over the ceiling). The receipt records any stall above the ceiling
  separately if the host is allowed to idle again.
- CPU stages are not yet admitted through the lease table. B records the
  controller host lease and its `cpu_slots`; external CPU admission and
  enforcement are a follow-up.
- `deadline_ms` orders interactive jobs by EDF and lateness is recorded; it
  does not preempt a running job. `affinity` is recorded, not planned by the
  fleet.

See the phase artifacts (`PROPOSAL_PHASE2.md`, `PROPOSAL_F_A.md`, and
`RESULTS.md` under `artifacts/jotnar-fleet/`) for the design decision record and
measurements. Those files live with the phase evidence, outside this
repository.
