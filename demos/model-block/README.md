# Model block demo — pipeline-parallel transformer

The first model-flagship slice: a stack of single-head pre-norm transformer
blocks, split across the live CUDA/HIP fleet.

```text
CUDA  attention:  X -> RMSNorm -> QKV -> Q K^T -> softmax -> A V
                     -> out proj -> residual -> RMSNorm    outputs N2, RES
HIP   MLP:        N2 -> gate/up -> SiLU(gate)*up -> down -> +RES   output OUT
```

Block 0 consumes the input `X`; block i>0 consumes block i-1's `OUT` as `X`.
The workload controller holds the manifest, weights, and input as bundle
artifacts; each executor receives one listing plus payloads. No model semantics
or weights live in the executor.

Listings:

```text
demos/model-block/attn.asm    CUDA attention half
demos/model-block/mlp.asm     HIP MLP half
```

The block is `D=64`, `N=8` tokens, `inter=128`, single head, F32. The gate uses
a deterministic seed and a numpy reference.

## Gate

```sh
python3 scripts/model_block_gate.py --no-build --blocks 2 \
  --out /tmp/opencode/model-block-gate
```

Checked on the live fleet:

```text
placement   attn-0/attn-1 -> CUDA, mlp-0/mlp-1 -> HIP
exactness   block0 3.0e-8, block1 3.0e-8 max abs vs numpy
repeat      byte-identical block outputs
control     perturbed WQ matches the perturbed reference and differs from
            the original by 1.57e-2
receipt     all stages done, outputs and hashes recorded
```

`--blocks 1` is the minimal slice. A real checkpoint, multi-head attention,
and a full embedding->blocks->logits sentence are the next steps.

## Slice 2 — checkpoint, multi-head, full sentence

`attn4.asm` slices Q/K/V into four 16-wide heads, runs per-head attention, and
concatenates with `CONCAT`; `head.asm` is the final RMSNorm + logits matmul.
`scripts/model_sentence_gate.py` writes a `jotnar.model.checkpoint/1` fixture
(manifest + F32 tensor blobs), loads it back with hash checks, materializes the
token embedding, and runs:

```text
tokens -> embedding -> attn-0 (CUDA) -> mlp-0 (HIP) -> attn-1 (CUDA)
       -> mlp-1 (HIP) -> final RMSNorm + head (CUDA) -> logits [8,32]
```

```sh
python3 scripts/model_sentence_gate.py --no-build --blocks 2 \
  --out /tmp/opencode/model-sentence-gate
```

```text
logits/block outputs  2.4e-7 / 3.0e-8 max abs vs numpy
repeat                byte-identical
control               head + 0.5 differs from the original by 6.65
receipt               5 stages done, attn/head CUDA, mlp HIP
```

The slice-2 gate used a deterministic fixture; slice 3 replaces it with a
trained F32 checkpoint without changing the graph.

## Slice 3 — trained checkpoint, tokenizer, decode, measurement

`trained/` is a real trained F32 checkpoint (22 tensors, 464,128 bytes) for the
same graph. It is a tiny byte-level next-byte model: D=64, 2 blocks, 4 heads,
context 16, vocab 256, learned position embedding. It was trained from scratch
on the eight documentation files shipped as `trained/corpus.tar.gz` — the
pre-slice-3, pre-Vulkan corpus (110,491 bytes; `corpus_sha256 eb51498b…`) — at
2,500 steps and 8 threads. The snapshot is checked in, so extracting it and
passing `--corpus-root` reproduces the checked-in manifest exactly; training
on the current docs yields a different checkpoint. `trained/README.md` records
the exact flags. Losses are 3.22 train / 3.36 val bits per byte (uniform is
8.00). It is not a chat model; the generated sample is reported honestly.

`scripts/model_decode_gate.py` owns the checkpoint, byte tokenizer, prompt, and
greedy policy in the controller, materializes `tok_embed + pos_embed`, and runs
eight decode steps through the graph. It checks per-step logits against numpy
and the torch training model, the exact sequence, every stage done, repeat
determinism, and a `block0.WQ + 0.5` control. It runs the pipeline and an
all-HIP placement; both match numpy, so the HIP attention path is parity-clean.

```sh
python3 scripts/model_decode_gate.py --no-build \
  --checkpoint demos/model-block/trained --decode 8 \
  --out /tmp/opencode/model-decode-gate
python3 scripts/model_perf_gate.py --no-build \
  --checkpoint demos/model-block/trained --repeats 10 --warmup 2 \
  --decode 8 --clients 1,2,4 --requests 4 \
  --out /tmp/opencode/model-perf-gate
```

Measured warm on the live fleet, resident: single-CUDA p50 167.4 ms, pipeline
161.7 ms, single-HIP 151.9 ms. The same runs process-per-job are 1987 / 1524 /
733 ms, so residency removes the per-stage launch (4.8–11.9x). The split still
loses to single-HIP because the serial controller/runner round trip dominates
the tiny graph. Data-parallel is 0.76x the pipeline at four clients. The honest
verdict is in `docs/WORKLOAD_CONTROLLER.md`; resident execution is the default
and the split is a correctness/failover/serving substrate, not a compute win.

## Slice 4 — causal checkpoint, KV cache, serving lease

`trained-causal/` is the same-size checkpoint retrained with a causal mask. The
non-causal checkpoint cannot use a prefix KV cache: appending a token changes
every earlier row's activations, so the prefix K/V change too. The proof is in
`artifacts/jotnar-wall/KV_BLOCKER.md`. The causal checkpoint keeps earlier rows
stable, so the controller can own a 15-row K/V history plus the new row.

New listings:

```text
attn4-causal.asm  full-window attention with an additive causal mask
kv-project.asm    K/V projection for a block
block-kv.asm      one cached decode step: attention + MLP + residual,
                  returns KNEW/VNEW for the controller cache
```

The prefill is a 7-stage graph (full window + two K/V projections). Each decode
step is a 3-stage graph (`block-0 -> block-1 -> head`) in one controller run.
The cache is append-only up to the 16-token context; a sliding window would
change the learned absolute positions and require a recompute, so the gate stops
at max context and says so.

```sh
python3 scripts/model_decode_gate.py --no-build \
  --checkpoint demos/model-block/trained-causal --decode 8 \
  --kv --kv-placements single-hip,pipeline \
  --out /tmp/opencode/model-kv-gate
python3 scripts/model_lease_gate.py --no-build \
  --out /tmp/opencode/model-lease-gate
```

Measured: cache-on matches numpy and torch within 4.8e-6 and the sequence is
exact; it uses 28 stages vs 40 for the same 8 tokens. Per-step latency is about
equal (~147 vs ~152 ms single-HIP) because the controller round trip dominates;
this is an exactness/execution result, not a latency win. The serving lease gate
runs the live DOOM stream, an interactive model serving batch, and a batch
export on one fleet directory: the export defers for ~0.4 s, its receipt names
the model lease, and DOOM stays p99 56–61 ms with zero over budget.


## Slice 5 — Rust serving loop

`jotnar-model-serve` is a long-lived controller-side server. It loads the causal
checkpoint, owns per-session K/V histories and masks, holds an interactive lease,
and answers JSONL requests on stdin/stdout:

```json
{"op":"generate","session":"s1","prompt_hex":"726974792e2047","decode":2}
{"op":"generate","session":"s1","decode":2}
{"op":"health"}
{"op":"shutdown"}
```

The first generate starts or resets a session; a generate without `prompt_hex`
continues it. The cache is append-only to the 16-token context. At the boundary
the server evicts by re-prefilling the last 14 tokens and marks the response
`evicted`; that is a recompute, not a sliding cache. Responses carry the
sequence, generated suffix, history length, cache bytes, lease ids, and
per-step argmax/logits.

```sh
./target/release/jotnar-model-serve \
  --checkpoint demos/model-block/trained-causal \
  --listing-dir demos/model-block --placement single-hip \
  --fleet-dir /tmp/opencode/fleet
python3 scripts/model_serve_gate.py --no-build \
  --out /tmp/opencode/model-serve-gate
```

The serving gate uses a reserved slot: the model runs on HIP and DOOM runs its
split with the HIP endpoint dead, failing over to CUDA. Sharing one GPU does
not hold the DOOM SLO; the model and DOOM warm workers alternate contexts and
the DOOM status wait grows to 100-450 ms while the tile worker is 0-1 ms. With
the reserved slot: new/continuation/eviction match numpy, the eviction
post-logits are 3.8e-6, DOOM is p99 59-62 with zero over budget, and the batch
export defers ~2.1 s and names the server lease.
