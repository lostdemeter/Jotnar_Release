# Showcase

Each exhibit is a separate claim. The one-line rule is:

> A demo shows what it proves **and** what it does not prove.

The full certificate/schema story is in the trust-spine appendix
([`../docs/LOOP.md`](../docs/LOOP.md)).

## First look

| | |
|---|---|
| **DOOM** | <img src="doom/title.png" width="420" alt="DOOM title screen running on the Rust RV32IM core"> |
| **Analog filter** | <img src="analog_filter/edge_panel.png" width="520" alt="Target / Laplace / RC / best Perona-Malik panel"> |

## The ten exhibits

### 1. Language tour

Four tiny listings: elementwise arithmetic, reduction, a shared operand
graph, and an exact predicate/select.

```sh
cargo run --release --bin jotnar-demo-tour
```

Proves: streams, shapes, exact integer arithmetic, and composition.
Does not prove: backend parity or performance.

### 2. Image pipeline on three targets

One 43-op listing, the same text on C, integer-only C, and CUDA.

```sh
cargo run --release --bin jotnar-demo-img -- \
  --input samples/input_example.png --gallery gallery
```

Images: [`image/input.png`](image/input.png),
[`image/c_strip.png`](image/c_strip.png),
[`image/cu_us.png`](image/cu_us.png),
[`image/nf_us.png`](image/nf_us.png).

Proves: the same listing produces matching images across targets.
Does not prove: hardware speed or every opcode on every backend.

### 3. Verilog + CPU8

The integer subset emitted as structural Verilog, then simulated against the
independent CPU8 ISA model.

```sh
cargo run --release --bin jotnar-verilog -- \
  tests/fixtures/cpu8.asm --config showcase/verilog/cpu8.json --module cpu8
```

Proves: the language can describe a sequential machine and the emitted
structure matches the ISA model.
Does not prove: a full RTL toolchain or all opcodes.

### 4. Jotnar-SIM analog field

DAC → 2D RC field → ADC, with a tolerance gate and a baked-map profile.

```sh
cargo run --release --bin jotnar-demo-analog -- --out showcase/analog/out
```

Image: [`analog/panel.png`](analog/panel.png).

Proves: the field solve matches digital Laplace in the ideal limit; the
DAC/ADC/tolerance story is observable.
Does not prove: physical analog hardware or geometry completion.

### 5. Futhark as one inference unit

One word is one request to one Jotnar listing: lexicon fingerprint lookup,
compiled spelling rules, phoneme → rune table.

```sh
python3 scripts/build_futhark_payload.py --no-contractions --out showcase/futhark/payload
cargo run --release --bin jotnar-demo-futhark -- \
  --payload showcase/futhark/payload --corpus showcase/futhark/corpus.txt
```

Proves: a trained lexicon and rule table run as one deterministic Jotnar
unit, 118/118 against the original JavaScript rule engine.
Does not prove: the browser extension, DOM, or arbitrary contractions.

### 6. Ordering / determinism without sockets

Model-blind lattice nodes run independent jobs in changing orders and
placements; completion order changes; output bytes do not.

```sh
cargo run --release --bin jotnar-demo-protocol
```

Proves: same program + same input bytes = same output bytes regardless of
placement or completion order.
Does not prove: multi-stage pipelines or the `served` backend.
TCP transport for this protocol is exhibit 10, in `showcase/runtime/`.

### 7. DOOM on RV32IM

A real compiled DOOM image on a 32-bit RISC-V machine model. Playable by
default; frame-count headless mode for a repeatable run.

```sh
./run_doom_demo.sh
./run_doom_demo.sh --frames 100
```

Image: [`doom/title.png`](doom/title.png).

Proves: frame 1 matches the C native core; the Rust frame-1 checkpoint
resumed to frame 2 matches the GPU Jotnar checkpoint and framebuffer.
Does not prove: the GPU fleet kernel for all programs, plan completeness, or
memory beyond the modeled 64 MB.

### 8. Analog filter: quality, cost, limits

Laplace/RC vs Perona–Malik, with a synthetic edge and the real-hole negative
kept explicit.

```sh
cargo run --release --bin jotnar-demo-analog-filter
```

Image: [`analog_filter/edge_panel.png`](analog_filter/edge_panel.png).

Proves: the best synthetic PM gain is about 4% relative for about 10× the
Laplace cost; on the real hole it is worse.
Does not prove: analog hardware speed or that a local PDE replaces geometry.

### 9. Certified harness tuning (`jotnar-agent`)

A bounded proposer edits a harness of composable families and steps; the exact
interpreter gate is the only judge. The demo composes two independent fixes,
retains the incumbent, checks a held-out split, and audits a separate hard set.
The backend showcase applies the same loop to a real integer-IR optimizer
pipeline and verifies C and non-FPU parity.

```sh
cargo run -q -p jotnar-agent -- demo --out runs/demo
cargo run -q -p jotnar-agent -- backend-showcase --out runs/backend-showcase
```

Proves: composition under an exact gate; retention and held-out
non-regression; per-case certificates; a bit-exact backend pipeline with C and
non-FPU parity (train ops 27 -> 20, weighted 58 -> 35; held-out ops 13 -> 11,
weighted 33 -> 23; 0 regressions).
Does not prove: open-ended self-improvement, universal equivalence, or hardware
performance. Read the full claim in
[`agent/README.md`](agent/README.md).

### 10. Interpreter + model-blind node

Warm execution without compiling: `jotnar-repl` assembles once locally,
`jotnar-node` serves the same deterministic boundary over TCP, and
`jotnar-bench` measures framed vs JSON transport head-to-head. The
deterministic job-server research extends this boundary with per-job thread
budgets, output-partitioned T2 kernels, exact-output receipts, and
`jotnar-det`.

```sh
cargo run --release --bin jotnar-repl -- showcase/language/saxpy.asm --outputs OUT
cargo run --release --bin jotnar-det  -- <listing.asm> <payload.ndjson> \
  --outputs OUT --threads 1,4,16 --repeat 2
cargo run --release --bin jotnar-node -- --bind 127.0.0.1:9999 &
cargo run --release --bin jotnar-ctl  -- --addr 127.0.0.1:9999 ping
cargo run --release --bin jotnar-bench -- --jobs 2000
```

Proves: warm local and remote execution share one deterministic
boundary with no per-command compile step; the certified T2 kernels are
hash-identical across the tested thread counts, repeats, and in-process
concurrent jobs, and receipts name the build and partition.
Does not prove: cross-backend float identity, TLS beyond loopback +
token, host-side placement (that lives in the controller), or live serve.
Async jobs, cancellation, chunked results, and the distributed scheduler are
application evidence in [`node-os/`](node-os/), not language-exhibit claims.
See [`runtime/CLAIM_BOUNDARY.md`](runtime/CLAIM_BOUNDARY.md).

## Applications built on the stack

These are not numbered language exhibits. They use the runtime and report their
own evidence and limits.

### JotnarOS node OS

A bootable x86-64 node: model-blind job server, payload supervisor, emitted
system modules (including a `job` capability), node identity, mDNS discovery,
and a multi-node scheduler. The boot control plane is emitted Rust; Linux
remains the substrate, so this is Claim A, not a Jotnar-native kernel.

```sh
./crates/jotnar-node/image/build-node-image.sh
./crates/jotnar-node/test/qemu_smoke.py --ssh-key ~/.ssh/id_ed25519 --m8
./crates/jotnar-node/test/qemu_smoke.py --m11
./crates/jotnar-node/test/sched_two_nodes.sh
```

Proves: async job lifecycle over an immutable `Node` snapshot, store-backed
chunked results, capability-mediated job submission with interpreted/emitted
parity, and multi-node placement/retry/ledger behavior.
Does not prove: TLS/fingerprint trust, node-side durability, a production
scheduler, or a two-physical-node benchmark.
Read [`node-os/README.md`](node-os/README.md) and
[`node-os/CLAIM_BOUNDARY.md`](node-os/CLAIM_BOUNDARY.md).

### Longboat

An OpenAI-compatible endpoint (`/v1/chat/completions`) in front of a chat model
and the Jotnar MCP gate. The model plans; the gate decides; every response
carries a `jotnar` object whose verdict is computed from the gate's `ok` fields
and never from the model's prose. Three lanes: `@passthrough` (always
`unverified`), `@agent` (model calls gate tools), and `@exact` (caller supplies
the listing and payload; gate failure is HTTP 422). Includes a canary doctor
with measured model profiles, and gate packs that verify external payload
hashes and install only signed packs.

```sh
cd showcase/longboat
./scripts/check.sh
python -m longboat.server --backend ollama --ollama-model qwen4:35b-a3b \
  --mcp ~/longboat/bin/jotnar-mcp-v2 --root ~/longboat/jotnar-root --port 8099
```

Shows: numerical claims can be routed to a gate through an ordinary OpenAI
client; the verdict is derived from tool results; 50 unit tests pass and the
concurrency loadtest observed 8/8 exact requests (12.5 s at 2 workers, 6.5 s
at 4 workers) and 4/4 agent requests at 4 workers.
Does not show: weight conversion, streaming deltas, native token-lane serving,
or competence beyond the three protocol canaries. See
[`longboat/README.md`](longboat/README.md) and
[`longboat/docs/ARCHITECTURE.md`](longboat/docs/ARCHITECTURE.md).

## Companion showcases

These are application-level showcases from companion repositories. They are
**not counted among the ten language exhibits**; the language-repo gates for
their support are the tests in this repository, and the full-depth/performance
numbers are external, application-reported, and not reproducible from this
repository alone. The language repository does not certify them.

### T2 non-FPU DAV2 depth

The T2 image ops, the backbone→neck seam, and exact OpenMP support are gated
here. The composed DAV2 depth model, fidelity cards, and SBS/webcam demo live
in the companion depth-conversion application. Production default is
**fast-float** (75.4 fps at 518 px, `non-FPU: NO`, explicitly **WAIVED**);
exact T2 is an **offline canary** (166 s/frame at 518 px), not the live path.

Image: [`t2-depth/panel.jpg`](t2-depth/panel.jpg). Claim and boundary:
[`t2-depth/README.md`](t2-depth/README.md). Formal accepted boundary:
[`t2-depth/CLAIM_BOUNDARY.md`](t2-depth/CLAIM_BOUNDARY.md).

## Trust spine

The certificate harness lives in [`../crates/jotnar-lab`](../crates/jotnar-lab).
The self-contained schema example verifies with no external assets:

```sh
cargo run -p jotnar-lab -- verify certificates/example/certificate.json
```

The DOOM certificate is real but references local `/tmp` artifacts; if they
are absent, `verify` says `BLOCKED`, not `PASS`. That is the point.
