# Jotnar LLM lane (Qwen2-7B)

This tree is the Jotnar-native Qwen2-7B runtime and harness merged onto the
Jotnar release (upstream `7dcd48f`). It is the second LLM lane; the first is
the Rust llama.cpp agent in `crates/jotnar-agent-rs` (v11).

## What runs

- A Jotnar graph for the model: `MATMUL_F16`, `QWEN_ATTN` (flash prefill),
  `QWEN_ATTN_KV` (GQA decode), `KV_STORE/KV_APPEND`, `ADD_BIAS`,
  `QWEN_LAYER` (cooperative fused decode), `RMSNORM`, `ROPE`, `SLICE`,
  `GATHER`, `SWIGLU`, `ARGMAX`.
- CUDA and HIP backends, with f16 weights, f16 KV, f32 activations.
- A resident service + Python agent harness (tokenizer, prompt loop, tools,
  task suite).

## Current release numbers

| lane | GPU | suite | wall | tok/s |
|---|---|---|---:|---:|
| CUDA v3.2 | RTX 3090 Ti | 16/16 | 481.7 s | 23.15 |
| HIP v2.6 | RX 7900 XTX | 16/16 | 430.4 s | 25.91 |

HIP v2.6 is 0.894× the CUDA wall and 0.970× per generated token. Prefill is
at parity (403/1088 vs 378/1077 ms). The long-context decode is faster than
the CUDA lane (38.2 vs 47.8 ms at L=2000).

## Data policy

No model weights, KV caches, or generated artifacts are in git. The work
directory (default `~/.cache/jotnar/llm`) holds:

```text
model_f16_io/     legacy per-layer cache (only with --per-layer)
decode_io/        merged WQKV/WGU/BQKV, KC/VC, X/POS/LEN, R, HEAD
embed_f32.npy     token embedding table [vocab, hidden]
runs/             built Jotnar artifacts
```

## Conversion

`llm/tools/convert_model.py` reads sharded HF safetensors or a GGUF file and
writes the runtime layout. The transform is not a plain transpose:

- `WQ = permute_out(q_proj * head_dim^-0.5).T` (interleaved RoPE + the
  attention scale; the decode kernel does not apply the scale). The permute
  is source- and arch-dependent (see below), not unconditional.
- `WK = permute_out(k_proj).T`; `WV/WO/WUP/WGATE/WDOWN/HEAD = W.T`.
- `BQ = permute_1d(q_bias * scale)`; `BK = permute_1d(k_bias)`; `BV = v_bias`,
  following the same source/arch rule as the weights.
- `embedding = embed_tokens [vocab, hidden]`.

**GGUF layout is architecture-dependent.** The kernel here pairs adjacent
channels (ggml NORM). Llama/Mistral GGUF files are exported permuted into that
order, so they must *not* be permuted again. Qwen2 uses ggml NEOX
(half-split) and its GGUF keeps the HF order, so it *does* need the permute.
Safetensors always needs it. `qk_permute_for(source, arch)` is the single
rule; applying it to every GGUF (the original code) broke Qwen2, and skipping
it for every GGUF (the first fix) would break Qwen2 too. The failure is
invisible at position 0 (RoPE is the identity there) and corrupts every later
position — fluent text with lost recall. Q/K biases follow the same rule as
their weight.

Safetensors is exact f16 (bf16→f16). GGUF is dequantized, so a quantized GGUF
carries quantization error; use it for the v11 lane or when f16 safetensors is
not available.

Validation against the existing 14 GB runtime cache (`model_f16_io`):

| file | max abs | note |
|---|---:|---|
| `WQ` | 0 | exact |
| `WK/WV/WO/WUP/WGATE/WDOWN` | 5.96e-08 | 1 f16 ULP (old T2 round-trip) |
| `LN1/LN2` | 3–6e-08 | 1 ULP |
| `BQ/BK/BV` | 4.8e-07 / 1.5e-05 / 1.2e-07 | 1 ULP / T2 round-trip |

The GGUF Q5_K_M path is structurally correct; its per-layer max is the
quantization error (e.g. `WDOWN` 0.024), not a layout error. Q/K are the
exception: they must match the interleaved order exactly, and skipping the
safetensors permute for GGUF is what makes them match (see above).

## Model lanes verified

| model | source | geometry (H/nh/nkv/dh/I/vocab/L) | rope | notes |
|---|---|---|---|---|
| Qwen2.5-7B-Instruct | safetensors | 3584/28/4/128/18944/152064/28 | 1e6 | fused; **Longboat default**; suite 2/2 |
| Qwen2.5-3B-Instruct | safetensors | 2048/16/2/128/11008/151936/36 | 1e6 | tied; suite 2/2; warmup 4.4 s |
| Qwen2.5-1.5B-Instruct | safetensors | 1536/12/2/128/8960/151936/28 | 1e6 | tied; suite 2/2; warmup 2.0 s |
| Qwen2-7B | safetensors | 3584/28/4/128/18944/152064/28 | 1e6 | previous default; work dir removed |
| Qwen2-1.5B | safetensors, GGUF | 1536/12/2/128/8960/151936/28 | 1e6 | ties lm_head to embed; GGUF is NEOX, so the Q/K permute applies |
| Mistral-7B-Instruct-v0.2 | safetensors | 4096/32/8/128/14336/32000/32 | 1e6 | eps 1e-5 |
| Llama-2-7b-chat | safetensors | 4096/32/32/128/11008/32000/32 | 1e4 | MHA; config rope_theta is null |
| Llama-3.1-8B-Instruct | GGUF | 4096/32/8/128/14336/128256/32 | 5e5 + llama3 | `--config` supplies rope.scaling |

`Geom` carries `rms_norm_eps` (Qwen2 1e-6, Llama/Mistral 1e-5), `rope_theta`,
and the llama3 rope scaling (`CONFIG rope_scaling 1` plus
`rope_factor/rope_low/rope_high/rope_orig`). `setup_model --config FILE` lets a
GGUF build take geometry and scaling from the HF `config.json`, since GGUF
metadata often omits `rope.scaling`.

## Probe (read-only)

`llm/tools/model_probe.py` answers "can this model be built, and with what
policy?" without downloading, converting, or writing:

```sh
python llm/tools/model_probe.py MODEL [--config config.json] [--json]
```

It reads only `config.json` and the GGUF header. Output: geometry with the key
each value came from, values that were defaulted, `unresolved` facts, and hard
`refusals`, plus a geometry signature:

```
qwen2:3584/28/4/128:i18944:v152064:l28:rope1e6:bias:untied
```

The signature is the compact name for the shape; `convert` writes it into the
work manifest. `plan` (same module, `--plan` or the `plan()` call) adds the
layout rule (`qk_permute`), the rope CONFIG lines, head tie, bias state, KV
dtype, the manifest it would write, the exact `setup_model` argv, and the
position-sensitive smoke prompts.

Exit status 2 means the plan is blocked. That is a result: an unknown
architecture, a `linear`/`yarn` rope, a sliding window, a missing GGUF
`rope.scaling` block, or a `head_dim` the f16 KV kernel cannot take is
reported, not guessed. A GGUF probe therefore refuses until it is given the
authoritative `config.json`.

## Convert (driven by the plan)

```sh
python llm/tools/model_convert.py MODEL --out DIR [--config config.json] [--dry-run]
```

`model_convert.py` refuses before writing anything when the plan is blocked,
then writes `manifest.plan.json` (the geometry) and `plan.json` (probe + plan
provenance), and runs `convert_model.py` with the plan's explicit
`--qk-permute` and `--manifest`. It writes the lean layout (`decode_io` only)
by default; `--per-layer` adds the legacy `model_f16_io` cache, which the
decode/prefill lane does not read. The Q/K layout decision therefore exists once,
in `model_probe.qk_permute_for()`; `convert_model.py --qk-permute auto` and
`setup_model.py` call the same function.

After conversion it checks every expected stream: presence, shape/size, and
finiteness of the first values. Exit 2 blocked, 1 failed, 0 ok.

## Build and smoke

```sh
python llm/tools/model_build.py WORK --snap SNAP [--target hip] [--no-verify]
python llm/tools/model_smoke.py WORK --snap SNAP [--n 24] [--paths] \
    [--expect '{"The capital of Japan is": "Tokyo"}']
```

`model_build.py` regenerates the decode/prefill listings from the work
manifest, runs `jotnar build --shape-only` for the three artifacts, and then a
local `jotnar verify` preflight on each listing (the MCP gate still decides).

`model_smoke.py` warms the backend and reports: warmup time; determinism for
each prompt; optional expected **substrings**; and, with `--paths`, whether
the first prompt's next token agrees between the batched-prefill path and a
fresh token-by-token path. Prompts come from `<work>/plan.json` (written by
`model_convert`) when present. Nothing here certifies; the listing is still
gated by `jotnar-mcp-v2`.

### Grading

Without expectations, smoke only reports. `--grade` adds a profile of prompts
with expected substrings. The default is `auto`: smoke picks the unique
profile whose `match` block fits the work manifest (architecture family,
hidden, vocab). `--grade FILE` overrides, `--grade none` disables; with no
match (or several) it reports `grade_reason` and runs ungraded.

```json
{"name": "qwen2-1.5b-instruct", "arch": "qwen2", "n": 24,
 "match": {"arch": "qwen2", "hidden": 1536, "vocab": 151936},
 "prompts": [
   {"prompt": "The capital of Japan is", "expect": "Tokyo"},
   {"kind": "arithmetic", "chat": true,
    "prompt": "What is 17 + 25? Answer with the number only.",
    "expect": "42", "soft": true}
 ]}
```

**Hard** expectations gate `ok` and the exit status (1 on a failed hard check;
probe/convert use 2 for a blocked plan). **Soft** expectations are reported in
`soft_failures` but do not fail the run, so a known capability limit can be
recorded honestly.
Profiles live in `llm/grading/`; the manifest `arch` is normalized to a
family, so `LlamaForCausalLM` matches `llama`. The 1.5B profile marks
arithmetic soft
because it answers `32` — as does HF on the same weights — while its Japan,
alphabet, and Paris checks are hard and pass.

The MCP tool accepts `grade`; a hard miss comes back as `isError: true`, so
an agent cannot report "all correct" when a graded check failed.

## longboat-model MCP

`llm/runtime/longboat_model_mcp.py` exposes the same pipeline over newline-
delimited JSON-RPC 2.0 on stdio:

| tool | kind |
|---|---|
| `model_probe` | read-only probe + plan |
| `model_plan` | read-only plan |
| `model_convert` | writes; `dry_run` supported |
| `model_build` | writes; local verify preflight |
| `model_smoke` | runs the GPU; objective checks only |
| `model_graph` | read-only; canonical DAG, hash, diff |
| `model_conformance` | runs the GPU + HF; token agreement |
| `model_logits` | runs the GPU + HF; f32 logits, top-k/KL |
| `model_sensitivity` | perturbs weights, restores, reports KL/top-k |

A blocked plan is data, not an error: `blocked: true` / `refused: true` with
`isError: false`, so an agent can read the refusal and stop. Only exceptions
become tool errors. This server is **not** the Jotnar gate — the generated
listing still goes to `jotnar-mcp-v2` for `check`/`verify`.

fd 1 is duplicated for the JSON-RPC channel and the original stdout is pointed
at stderr at startup, so tool prints (and the gen/build/HIP subprocesses)
cannot corrupt the protocol. Set `LONGBOAT_MODEL_RECEIPTS=path.jsonl` to append
one receipt per call.

Install next to the staged core binary:

```sh
install -m 755 llm/runtime/longboat-model ~/longboat/bin/longboat-model
```

`longboat.py --model-mcp ~/longboat/bin/longboat-model` starts it as a second
client and routes `CALL {"name":"model",...}` there; `jotnar` is unchanged.
Do not run `model_smoke` while another resident backend holds most of the
VRAM, and keep the rule explicit: model tools prepare, Jotnar tools decide.

Meta tasks accept two harness options:

- `--bind KEY=VALUE` pins a path-like argument (`path`, `model`, `config`,
  `out`, `work`, `snapshot`). A differing value is corrected and logged as
  `BIND_FIX`. Bindings are also listed verbatim in the system message.
- `--require TOOL` nudges until `TOOL` has been called (e.g.
  `--require model_convert`), the same way `check`/`verify` are enforced in
  the suite.

The tool layer accepts aliases: `probe` takes `path|model`; `convert` takes
`model|path` and `out|output`; `build`/`smoke` take `work|out` and
`snapshot|tokenizer`. Keep paths short for small models (a symlink such as
`/tmp/m/c.json` is copied; an 80-character cache path is not). `plan.command`
is informational — `model_convert` is what acts.

## Study tools

`model_graph.py` emits the architecture a listing instantiates: one canonical,
unfused layer template (sequence length 1), the stream shapes, the constants
(rope, eps, bias, tied, head source, KV dtype), a hash over all of it, and a
`--diff` mode. Two checkpoints of the same architecture have the same hash —
the model is the weights. The diff reports layer count, shape deltas,
constant deltas, and op-argument deltas, so a family comparison is a table,
not an eyeball of 300- vs 748-line listings.

`model_conformance.py` is the fidelity instrument: it runs our backend on a
fixed prompt set, closes it, loads transformers on the same weights, and
compares greedy continuations. The gate is structural — first-token agreement
must be 1.0, no divergence in the first `--early-window` (4) tokens, and
overall agreement at least `--min-agreement` (0.75). That catches layout/rope/
bias/BOS bugs (which diverge at token 0–2) while tolerating the near-tie flips
that f16-argmax vs bf16-fp32 produces at token 4–8.

Limitation: the decode artifact exposes the argmax token, not the logits, so
`model_conformance` is token agreement, not a logit-difference test.

`model_logits.py` is the numerical instrument that closes that gap. It derives
a prefill artifact serving the `LOGITS` stream as f32 (drop
`CONFIG gemm_f16_out 1`), starts the decode artifact so the IPC weights are
exported, warms it, sends the prompt frame, and reads the distribution. It
then loads transformers on the same weights and reports top-1 agreement,
top-k overlap, max/mean absolute difference, and KL(HF || ours). Gate: all
top-1 match, worst max-abs <= `--max-abs` (0.02), mean KL <= `--max-kl` (0.01).

Qwen2.5-1.5B against an fp32 reference: top-1 1.0, top-5 overlap 1.0, worst
max-abs 1.6e-2, mean abs ~1e-3, KL 0. That is the fidelity floor of the
conversion (f16 weights vs fp32 HF), not a model property.
`llm/docs/FIDELITY.md` holds the family table and the resolution floor that a
weight experiment must clear. `llm/docs/SENSITIVITY.md` holds the perturbation
sweep: KL/top-k vs eps for the head, one layer, and all weights. The short
version: top-1 is a plateau, KL is the detector, and the floor is one layer at
~0.1 % RMS.

`model_threads.py` decomposes `ΔW = W_instruct − W_base` for one stream, runs
the exact contract (k=0 byte-exact, full recompose, f16 round-trip, spectrum),
and sweeps k through the model. `llm/docs/DELTAW.md` has the first result:
ΔW at L14 WQKV is high-rank (518 threads for 99 %), full-rank f16 does not
reproduce the instruct bytes, and the single-layer effect is 2.4e-5 KL.

`model_hidden.py` serves internal streams from a derived prefill artifact: a
last-row gather for one state per prompt, or the first N rows for all-token
visited subspaces. It is validated against transformers (cos 0.9999997 on the
clean streams `N1/A/O/RES/GU/D`; `QKV` is not reliable because in-place `ROPE`
rewrites the Q/K slices). `model_visits.py` builds the visited factor
`C = U_inᵀ ΔW U_out` from those activations and compares it with a global SVD
of ΔW at matched rank on held-out prompts. `llm/docs/VISITS.md` has both the
last-token and all-token results.

`model_chain.py` treats each layer interface as `(input state, output write,
transport)`. On the state frame the transport does not beat the identity (the
residual is a gauge, `‖D‖/‖OUT‖ ≈ 0.5 %`), but a frame built from the write is
shared across prompts and partially across depth. `llm/docs/CHAIN.md`.

`model_store.py` fits the state->write store `D ~ (RES-mu) K diag(G) V^T + mu`
with `(key, value, gain)` entries, an exact add/remove/remove-all contract, and
a held-out faithfulness/null/retrieve table. `llm/docs/STORE.md`: the exact
algebra holds; the write frame is preserved base<->instruct (88-94 % at r=128),
while the linear addressing is only ~30-50 % faithful.

`model_write_replace.py` replaces a layer's write in the graph (via `MATMUL_F16`
+ `ADD_BIAS` constants) with a `zero`, frame-projection, or store-prediction
variant, builds a LOGITS artifact, and compares to the unmodified model on
held-out prompts. `llm/docs/WRITE_REPLACE.md`: the top-256 write frame preserves
top-1 (1.00, KL 8e-3) while the linear store does not (0.93, KL 4e-2).

`model_write_replace.py --frame-acts` fits the frame from a different
checkpoint. `llm/docs/CROSS_CHECKPOINT.md`: base frame on instruct preserves
top-1 (1.00, KL 1.6e-2); instruct frame on base gives 0.88 (KL 1.4e-2). The
all-layer profile (`llm/docs/PROFILE_2X2.md`) shows this asymmetry is
layer-local and reverses with depth; the frame is an approximate contract, not a
containment order.

`llm/docs/CROSS_STORE.md` transfers the linear store between checkpoints: it is
0.93 within and 0.93/0.91 across, so the ceiling is the nonlinearity, not the
checkpoint. `llm/docs/SYNTHESIS.md` states the qualified lane contract: the
shared write frame is the invariant; the coefficients are the nonlinear active
part.

`llm/docs/GLOBAL_INVARIANT_BRIEF.md` is a self-contained brief for an exact
(hardware/certified) lane: what the transformer lane measured, the precise
global-invariant question, why an exact lane can distinguish the four failure
modes, and the joint experiments.

`llm/tools/seedless_projection.py` builds a seedless Rademacher JL/feature map
from the Riemann-zero phases `γₙ·K mod 2π` (no RNG, no seed). On d=1536→64 its
pairwise-distance distortion matches random Gaussian/Rademacher (std 0.177 vs
0.183/0.184). `llm/docs/QWEN_PROTOCOL.md` is an independent, torch-based
reproduction of the brief's protocol on Qwen2.5-1.5B base+instruct (depth
~25 %, checkpoint ~91 %, readout top-1 0.93 at L14–L19, layer-local) plus the
decision-frame control and the Whisper contrast; it complements the Jotnar-lane
study above rather than replacing it.

`model_merge.py` interpolates two same-shape work dirs
(`θ(α) = (1-α)·a + α·b`), builds once, and measures KL/top-k against each
parent. `llm/docs/MERGE.md` is the first task vector (Qwen2.5-1.5B base →
Instruct): at α=0.25 the decision is instruct-like but the second tool task
still fails; at α=0.5 the gate suite is 2/2. Distribution and behavior move at
different rates.

## Layout

```text
llm/runtime/   backend, service, prompt loop, agent tasks, protocol, paths
llm/gen/       decode/prefill/merged generators, kv_common
llm/bench/     frame + GEMV benches, model check, build script
llm/tools/     convert_model.py, setup_model.py, model_probe.py, model_convert.py,
               model_build.py, model_smoke.py, model_graph.py,
               model_conformance.py, model_logits.py, model_sensitivity.py,
               model_merge.py, model_threads.py, model_hidden.py,
               model_visits.py, model_chain.py, model_store.py,
               model_write_replace.py, seedless_projection.py
llm/grading/   per-model smoke profiles (prompts + hard/soft expects)
llm/listings/  canonical v2.6 decode/prefill/H1 listings
llm/freezes/   HIP v1.0-v2.6, CUDA v1-v3.2, v11 agent records
llm/docs/      AUDIT, GEMM16, GEMV, ATTN, PROFILE, JOTNAR_BACKEND
```

## Quickstart

```sh
python -m venv .venv
.venv/bin/pip install -r llm/requirements.txt
cargo build --release -p jotnar

# CUDA (or --target hip on ROCm):
.venv/bin/python llm/tools/setup_model.py \
  --work ~/.cache/jotnar/llm --target cuda

# HIP, downloading the f16 safetensors if the cache is empty:
.venv/bin/python llm/tools/setup_model.py \
  --work ~/.cache/jotnar/llm --target hip --download
```

`setup_model.py` detects the HF snapshot (or a GGUF), converts it, generates
the decode/prefill listings, builds the artifacts, and runs `calc_explain`
through the resident service. Use `--no-convert`, `--no-build`, or `--no-test`
to stop after a step. `--verify-ref <cache>` compares the converted per-layer
files against an existing runtime cache.

## Requirements

`llm/requirements.txt` covers the converter and the Jotnar client
(`numpy`, `safetensors`, `ml_dtypes`, `huggingface_hub`, `gguf`,
`transformers`, `tokenizers`). The HF reference lane additionally needs
`torch`.

## Pipeline test

From a fresh work dir on the local HF snapshot (2026-12-07):

- 28 layers converted; `WQ` exact, the rest within 1 f16 ULP of the old T2
  cache.
- Three CUDA artifacts built from the release `jotnar`.
- `calc_explain`: **PASS** (484 tokens, 14.5 s).
- Full suite: **16/16, 441.5 s, 25.11 tok/s** (11,088 tokens). Generate
  437.6 s; prefill 51.6 s; decode 381.6 s at 34.6 ms/token (avg context
  1,158). Wall is **0.917×** the frozen CUDA v3.2 (481.7 s); model generation
  is the same (437.6 vs 436.7).

The **release HIP** lane from a fresh `--no-per-layer` work dir on
mintsession2: **16/16 in 430.5 s / 25.76 tok/s** (2.5% faster than the CUDA
lane on the same suite). `calc_explain` 484 tokens in 16.5 s.

The **clean download** path (fresh `HOME`/`HF_HOME`) downloaded the 15 GB
snapshot, converted 28 layers, built three CUDA artifacts, and passed
`calc_explain` (484 tokens, 18.3 s).

See `validation/README.md`.

## Next

- The release page for `v3.0.0` (the tag is pushed; `gh` needs a one-time
  auth).
- A full-suite run from a GGUF source (the converter path is structurally
  validated; safetensors is the exact source).
- The HF reference lane is not usable on this ROCm host (NaN).
