# Executor contract

**Status:** GPU and native runners implement the async job contract; CPU node
already did
**Scope:** controller-to-executor boundary

## Contract

Both executors speak the same framed job API:

```text
submit      -> submit-ok      { job_id, state }
job-status  -> job-status-ok  { job }
job-result  -> job-result-ok  { job_id, outputs, ... } + result payload
job-cancel  -> job-cancel-ok  { job_id, accepted, previous, state }
ping        -> pong           static capability probe
health      -> health-ok      { schema, limits, activity, jobs[] }
```

A `submit` header carries the executor-specific job spec. The result envelope
is executor-independent: `job-result-ok` preserves the target's output
descriptors and may carry a binary payload.

`health` is the live view used by the fleet controller: queue depth, running
jobs, warm workers, bounded recent-job timing, and a timestamp. It is reporting
only; the executor never places work. `ping` stays static and cheap, and live
telemetry is never put in mDNS adverts.

The controller-side trait is
`jotnar_node_tools::executor::Executor`:

```rust
fn capability(&self) -> &Json;
fn submit(&self, spec: &Json, payload: &[u8]) -> Result<Json, (String, String)>;
fn status(&self, job_id: &str) -> Result<Json, (String, String)>;
fn result(&self, job_id: &str) -> Result<(Json, Vec<u8>), (String, String)>;
fn cancel(&self, job_id: &str) -> Result<Json, (String, String)>;
fn telemetry(&self) -> Result<Json, (String, String)>;
```

A listing that declares `CONFIG serve_inputs`/`serve_outputs` additionally
exposes a synchronous session family (`session-open`, `session-frame`,
`session-close`), described under the GPU runner.

## Binary payloads

A streaming controller can avoid JSON expansion by setting
`payload_format: "binary"` on a `submit`/`run` header:

```text
body = {"listing": "...", "payload": {"streams": {
         "X": {"kind": "F32", "shape": [H, W, C], "off": 0, "bytes": N}
       }}}
       \n
       raw little-endian values (F32/F64/I64/U8/Bool)
```

The runner decodes the metadata line and the bytes into the same `Feeds` the
JSON path produces, then compiles and runs the same listing. The JSON payload
path is unchanged and remains the default. A `payload_id` request still uses
the JSON cache; binary payloads are inline in this slice.

For streaming image results, `output_u8: true` asks the runner to round and
clamp F32/F64 output values to `U8` before transport. The result descriptor
says `kind: "U8"`, with one byte per value. This is a transport encoding, not
a different program: the listing still computes in F32. It cuts the four-tile
wall output from ~11 MB/frame to ~2.8 MB/frame.

The executor still receives one listing plus one payload per job. It does not
learn about streams, tiles, source adapters, or sinks.

`RemoteExecutor` pairs a discovery capability record with a `JobClient`.
`validate_binary_result` checks descriptor bounds, frame indices, kinds,
shapes, and byte widths before a controller trusts a binary result.

## CPU node

`jotnar-noded` already had `submit`, `job-status`, `job-result`, and
`job-cancel`. Jobs are queued against an immutable registry snapshot, get a
bounded worker pool, and retain inline/stored results for a lease. The
controller keeps the model-blind boundary.

## GPU runner

`jotnar-gpu-runner` now exposes the same four methods:

- `submit` queues a job and executes it in a background thread through the
  existing `run`/`run-batch` path;
- `job-status` reports queued/running/done/failed/canceled;
- `job-result` returns the stored `run-ok`/`run-batch-ok` header and payload;
- `job-cancel` cancels queued jobs; a running GPU job may reject cancellation.

The GPU job table is bounded and evicts completed jobs first, never queued or
running jobs. The executor still owns compilation, warm workers, caches, and
batch frames; the controller does not compile or run listings.

### Path-bound inputs

A `run` body can bind inputs to files instead of embedding their values:

```json
{"listing": "...",
 "payload": {"streams": {"L0_W": {"kind": "F", "shape": [1536, 2048]}, ...}},
 "inputs": {"L0_W": "/models/L0_W.f16", ...}}
```

With `shape_only: true` on the header the request compiles from kinds and
shapes. Each input with a path is passed to the compiled program directly,
after its on-disk size is checked against the declared stream; inputs without a
path must carry values. This composes with `residency`: the pager's `pg_add`
receives the same paths. Path binding needs `warm: false`; the warm-frame
worker feeds every input as frame data. In a shapes-only payload a missing path
is an error, not a zero fill.

### Runner-side priority (D1b)

`submit` accepts an optional `class`:

```json
{"type": "submit", "class": "interactive", ...}
{"type": "submit", "class": "batch", ...}
```

The runner executes one job at a time. Interactive jobs are served first; batch
jobs run in the idle window between interactive frames. `--batch-quantum N`
(default 8) forces one batch turn after that many interactive jobs if the stream
never idles, so an export cannot starve. `--queue-limit N` (default 64) bounds
the queue; a full submit returns error code `queue-full`. `health` reports
`workers: 1`, `limits.queue`, `queued_interactive`, `queued_batch`,
`served_interactive`, `batch_quantum`, and each job's `class`/`priority`.

This is execution enforcement only. The controller still owns admission and
placement; the runner does not learn about streams, leases, or tiles.

### Bounded requests (D1c)

`JobClient` can set per-request deadlines for `submit`, `job-status`, and
`job-result`. Interactive streams use a short bound (`--request-timeout-ms`,
default 1000; the blackhole gate uses 500) so a target that accepts and never
responds fails over instead of holding a frame for the 60 s default. A request
timeout is not retried; a reset session still gets the one submit retry.

`jotnar-gpu-net` remains the GPU-specific batch controller and benchmark
driver. The async endpoint is the stable executor face for `jotnar-net` and the
future workload controller.

### HIP residency plan

A HIP `run`, `run-batch`, or `submit` header may carry a residency plan:

```json
{"type": "run", "target": "hip", "residency": {"slots": 2, "resident": 22}}
```

`resident` is the number of leading weight groups loaded into VRAM up front;
the remaining groups are streamed through `slots` reusable buffers. A weight
group is an `IN` stream named `<prefix><n>_<suffix>` (for example `L0_W`); the
prefix is the group and consecutive numbers are paged in order.

The compiler emits the staging prelude and a `pg_wait` before every kernel
that reads a paged group. A group that already occupies its slot costs one
compare, so a repeat pass over the layers does not reload it; a group whose
slot was reused must be read back from the weight file. Slot memory is
`max(group bytes) + 4 KiB` per slot.

Paging requires `CONFIG graph 0`; a listing that emits `hipGraphLaunch` is
refused at compile time. A paged artifact is keyed separately from the
resident artifact (`page-<slots>-<resident>` in the cache key), so both
artifacts can coexist and be compared. The plan changes placement, not the
program: paged and resident runs produce the same outputs for the same
inputs, including across `run-batch` frames where slots are reused.

`slots` is a planning input, not a measured VRAM promise. Declare the lease
`arena_bytes` to match what the plan needs.

`warm-prepare` accepts `shape_only: true`: the body may carry stream kinds and
shapes without data, the runner compiles and caches the artifact, and the reply
names the `executable` path. This lets a controller pin a page plan without
moving weights; the caller stages the files when it runs the artifact.

Measured shape of the trade (Qwen2.5-1.5B, RX 580 4 GB, 22 of 28 layer groups
resident): when the six streamed groups fit the slots (6), decode matches the
resident artifact at ~21 ms/token. With fewer slots each token reloads the
groups that lost their slot, and decode lands at ~109-113 ms/token for 4-6
reloads and ~59 ms for 2. The cost is the streamed bytes per token, not the
slot count as such.

### Serve sessions

A listing with `CONFIG serve_inputs` and `serve_outputs` can stay alive across
requests. This is the execution path for checkpoints that must not travel in a
payload:

```text
session-open  -> session-open-ok { session_id, inputs[], outputs[],
                                   frame_bytes, out_bytes, arena_bytes,
                                   executable, cache_hit }
session-frame -> session-frame-ok { session_id, frame_ms } + raw output bytes
session-close -> session-closed  { session_id, closed_ms }
```

`session-open` body:

```json
{"listing": "...",
 "payload": {"streams": {"X": {"kind": "F", "shape": [1, 1536]}, ...}},
 "inputs": {"L0_WQKV": "/models/qwen/L0_WQKV.f16", ...}}
```

The header may carry `residency` and `lease_id`. With `lease_id`, the session is
refused if its weight arena exceeds the lease's declared `arena_bytes`; without
one, it is still counted against the node ceiling (`capacity.arena_bytes`).

- `payload` carries kinds and shapes only. It compiles the same artifact key as
  a shape-only `warm-prepare`; weight bytes never enter the request.
- `inputs` binds declared inputs to files on the runner host. Serve inputs may
  be omitted; they get a zero filler that the first frame overwrites. Every
  other input needs a path, and its size must match the declared stream.
- The runner starts the compiled host with `--serve` and those paths, and keeps
  it running. Weights are read once at startup.

`session-frame` body is the raw concatenation of the serve inputs in listing
order, little-endian; the reply payload is the raw serve outputs. The sizes come
from `frame_bytes`/`out_bytes` in the open reply. One frame is one request, so a
controller can feed a sampled token into the next frame and keep the model's KV
state in the live process.

Sessions are synchronous and single-user; they are outside the async job queue.
A node keeps up to four, and idle sessions are closed after ten minutes.
`health.activity.sessions` reports the live count. The runner does not interpret
the frame: it is the listing's declared serve I/O. Binding a path trusts the
authenticated controller with the runner's filesystem, the same trust that
already applies to listings and leases.

## Leases

A runner is the capacity authority for its node and can hand out capacity
before work arrives:

```text
lease-request -> lease-granted { lease_id, owner, reservation,
                                 gpu_contexts, cpu_slots, arena_bytes,
                                 expires_ms, capacity }
lease-renew   -> lease-renewed { lease_id, expires_ms, capacity }
lease-release -> lease-released { lease_id, capacity }
lease-list    -> lease-list-ok  { leases[], capacity, summary }
```

`gpu_contexts` is the execution-slot admission unit. `arena_bytes` is the
weight-arena budget the holder intends to use, declared per lease and echoed
in every grant, list, and release reply. The node ceiling is advertised as
`capacity.arena_bytes`, set by `--arena-bytes N` or `JOTNAR_ARENA_BYTES`
(0 means undeclared); a request above the ceiling is refused with
`bad-request` and does not consume a context.

`arena_bytes` is enforced for serve sessions. A session's weight arena is
computed from the artifact and the built pager layout: every non-serve input,
with paged groups replaced by `slots` buffers sized at the largest paged group.
The sum over live sessions is checked against `capacity.arena_bytes`, and a
session opened with a `lease_id` is checked against that lease's `arena_bytes`.
The open reply reports the estimate. One-shot `run` allocations are not
accounted yet.

## Native/process runner

`jotnar-native-runner` is the third executor. It is model-blind and generic:

- `submit` takes `command[]`, `inputs[]`, `outputs[]`, and an optional
  `timeout_ms`;
- the body is the concatenated input files named by the descriptors;
- the runner writes inputs into a private work directory, runs an
  allow-listed program with a relative argv, then stores the requested output
  files;
- `job-result` uses `output_format: "files"`, one `U8` descriptor per output
  with an offset, byte count, and SHA-256, plus the concatenated body;
- `job-status` and `job-cancel` match the other executors; a running process is
  killed on cancel.

The runner refuses programs that were not passed with `--allow`, and it
refuses absolute paths or `..` in input/output names. It advertises
`_jotnar-native._tcp.local.` when `--mdns` is enabled. It contains no DOOM,
model, or stage-graph logic.

## Controller route

`jotnar-net` can route one GPU stage through the contract:

```sh
jotnar-net --token T gpu listing.asm \
  --target cuda \
  --payload payload.json --outputs OUT \
  --frames 1 --count 1
```

If `--addr` is omitted it selects a matching `kind:gpu` capability from
discovery. `--addr` pins one runner. The command submits, polls status, fetches
the result, validates binary descriptors, and prints a summary. It does not
compile, schedule batches, or interpret the model.

## Boundaries

- Discovery is inventory; execution is a separate call.
- Tokens still gate every executor request.
- CPU node stays model-blind.
- GPU runner stays target-aware.
- `jotnar-net` owns routing, not target-specific compile/run logic.
- Workload/model semantics belong to the next layer.

## Known limits

- GPU async results are inline; there is no chunked result store yet.
- GPU cancellation is best-effort for running jobs.
- The GPU executor supports one frame or a run-batch frame count per job.
- Residency paging is HIP-only and needs `CONFIG graph 0`; CUDA has no pager
  in this slice.
- The pager pages only `IN` streams whose names carry a numeric prefix and an
  underscore (`L12_W`); unnamed or unnumbered weights stay resident.
- Session weight arenas are enforced against the node ceiling and a bound
  lease; one-shot `run` allocations are not accounted.
- Session frames are not scheduled by the priority gate, and a session does not
  consume a lease's `gpu_contexts`; the arena budget is the session admission
  unit.
- Path-bound inputs are supported by `run` and serve sessions. The warm-frame
  worker still needs values for every input.
- Serve sessions carry F/I frames; T streams are rejected.
- The native executor stages whole files in memory; the 64 MB RV32IM
  checkpoint fits, but there is no range-fetch or streaming transport yet.
- CPU stored-result chunk fetching remains in the CPU scheduler path.

## Next

The workload controller uses the capability list and the `Executor` trait to
place stages, move checkpoints, and write a ledger/receipt. See
[`docs/WORKLOAD_CONTROLLER.md`](WORKLOAD_CONTROLLER.md). DOOM across two
nodes is the first acceptance test.

The cooperative per-frame demo uses the same contract from a streaming
coordinator: node A runs the RV32IM core, and the CUDA and HIP runners execute
the same Jotnar upscale listing on half a frame each. See
[`docs/DOOM_TWO_NODE.md`](DOOM_TWO_NODE.md).
