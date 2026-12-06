# v12 KV-cache decode

Status: 2026-12-06. Correct KV-cache decode at parity with HF fp16.

## Runtime shape

- `QWEN_ATTN_KV` — one-token Qwen2 GQA attention over a host-managed K/V cache.
- Multi-stream serve — `serve_inputs` / `serve_outputs` read and write several
  raw frames per iteration.
- Prefill chunks export per-layer rotated K (`KROT`) and V.
- Decode is one resident 28-layer Jotnar process with the LM head and `ARGMAX`
  fused into the same graph, so a token costs one frame and returns one token id.

## Correctness

```text
prefill token: 12095
decode:        13 1084 374 279 1429 94451 3283
reference:     12095 13 1084 374 279 1429 94451 3283
match:         8/8
```

The fused head path was checked against the same greedy reference. The parallel
`ARGMAX` kernel was also checked against the interpreter and numpy on random
4×1000 input with equal maxima (first-index tie break).

## Timing

Same-session A/B, two alternating rounds. HF is fp16 `transformers` with a
cached prefill; both sides time the full per-token step (transformer forward +
LM head + argmax).

| round | HF ms/token | Jotnar ms/token | Jotnar / HF |
|---:|---:|---:|---:|
| 0 | 19.860 | 19.524 | 0.983 |
| 1 | 19.852 | 19.686 | 0.992 |

An earlier build without the conversion optimization measured 0.980 and 1.000
against the same reference; the optimization moves the result consistently
below HF rather than into the noise band.

The earlier `7.2 ms/token` figure was wrong: that benchmark timed only the
`lm_head` matmul, not the decode forward. The corrected HF number is ~19.9
ms/token, consistent with the ~14 GB F16 weight-bandwidth floor.

Isolated Jotnar frame times (steady, one process):

| piece | ms/frame |
|---|---:|
| 28 layers only | 18.35 |
| head only (separate process) | 1.46 |
| 28 layers + fused head + GPU argmax | 19.34 |
| end-to-end per token incl. host | 19.48–19.69 |

The first token costs ~5.6 s because the single process loads ~14 GB of weights.
A two-process 14+14 split reaches the same steady state and loads weights in
parallel (~3.3 s first token); it is the better shape if startup latency matters.
The seven 4-layer chunk layout also lands in the same band: one warm chunk was
2.71 ms/frame (~19 ms for seven) plus the head, so chunk count changes startup
and context count, not steady-state cost.

## Build-memory fix

`--shape-only` used to materialise dense F64 zeros for every payload stream.
The 28-layer decode graph declares ~6.5B weight elements, so the builder needed
~52 GB and died at 47.6 GB RSS with 395 inputs.

Shape-only payloads now use `Value::Shape(kind, dims)`: the shape is carried,
no elements are allocated. The same build now peaks at **383 MB RSS** and takes
7.8 s instead of 29 s. This is what makes the single 28-layer process possible.

## What changed

- `Value::Shape` variant and shape-only payload decoding; `infer_shapes`,
  `lane::has_float`, `flat`, `capability`, `SLICE`, and the fit loader handle it.
- `QWEN_ATTN_KV` op, interpreter reference, CUDA kernel, shape inference, and
  capability witness.
- Multi-stream serve: `CONFIG serve_inputs` / `serve_outputs` accept comma lists;
  manifest exposes `serve.inputs` / `serve.outputs`.
- Parallel `k_argmax`: one block per row, block-stride scan and shared-memory
  reduction. The old kernel scanned the 152k-logit row with one thread and cost
  ~3.5 ms; the fused path now costs ~1.1 ms including the head GEMM.
- `MATMUL_F16` converts each activation once at its producer instead of once
  per GEMM. The 28-layer token drops from 196 `k_f32_to_half` launches to 113.
- Fused head graph: `demos/qwen2-7b/decode-model-head-f16.asm`.

## Long-context verification

Same prompt, 128 decode steps (`KV_TMAX=133`, `KV_GEN=128`). The output is not a
repetition loop: 56 unique tokens across 129 positions.

```text
tokens: 129
prefix match: 129/129
full match: true
```

Throughput, however, degrades with the context length because the host still
ships the whole KV cache every frame:

| context | Jotnar ms/token | Jotnar tok/s | HF ms/token |
|---|---:|---:|---:|
| 7 steps, TMAX=12 | 19.5 | 51.3 | 19.9 |
| TMAX=133, LEN=5 | 23.8 | 42.1 | — |
| 128 steps, LEN=128 | 25.6 | 39.1 | 20.1 |

The fixed cost is the frame: 56 planes of `TMAX×512` floats is 15.25 MB at
TMAX=133 vs 1.37 MB at TMAX=12, and that alone adds ~4.4 ms even before the
context grows. The remaining ~1.8 ms is the serial-per-key KV attention at
L=128. HF is nearly flat (19.85 → 20.06 ms) because its cache stays on device.

## Long-context next step

Persistent device KV removes the frame cost entirely: keep `KC`/`VC` resident,
append the new K/V row inside the process, and have the host send only
`X`, `POS`, and `LEN` (14 KB) and read only `TOK` (8 B). Combined with a
warp-parallel KV attention kernel, the 128-step path should return to the
~20–21 ms band.

## Next levers

1. **Persistent device KV** — the host still ships the full 12×512 cache for all
   28 layers (1.37 MB) every token. Keeping K/V resident and sending only the
   new rows would cut host traffic to ~112 KB.
2. **QKV / gate-up fusion** — one GEMM per group instead of three and two.
3. **T2 storage** — 9.4 GB instead of 14 GB, and the block-aligned
   `MATMULB`/`MATMULAA` seam.
4. **Option 2 exact lane** — exact T2 GPU kernels remain the separate lane.
