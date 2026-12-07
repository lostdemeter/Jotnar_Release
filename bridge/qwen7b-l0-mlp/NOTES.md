# Qwen2-7B layer-0 MLP → Jotnar T2 — bridge notes

Status: **smoke gate passed** (small synthetic dims). Real frozen weights not yet run.

## Source artifacts

- Weights (bf16, real): `~/.cache/huggingface/hub/models--Qwen--Qwen2-7B-Instruct/snapshots/f2826a00ceef68f0f2b946d945ecc0477ce4450c/`
- Frozen phi-triple layer-0 MLP: `~/Documents/OpenCode/holographic_enhancement_backup/holographic_enhancement/data/qwen7b_l0_mlp.npz`
  + `qwen7b_l0_mlp_manifest.json` — 12 refs: `wupT_s/e/z`, `wgateT_s/e/z`, `wdownT_s/e/z`, `ln_s/e/z`
- Original geometric builder: `~/Documents/OpenCode/jotnar-main/chain/{builder,qwen7b,emit_nonfpu,serve,asm}.py`

## The block (post-RMSNorm SwiGLU MLP)

Qwen2-7B layer 0 MLP after `post_attention_layernorm`:

```
Y = X + ( SILU(X · Wgate) ⊙ (X · Wup) ) · Wdown
```

`wupT`, `wgateT` are `(3584, 18944)`; `wdownT` is `(18944, 3584)` — the manifest's
"T" transposes are already MATMUL-conforming `(m,k)x(k,n)`.

## Jotnar listing (validated)

```
CONFIG t2 24
IN X     AS T2:[2,8]
IN WUP   AS T2:[8,16]
IN WGATE AS T2:[8,16]
IN WDOWN AS T2:[16,8]
UP   = MATMUL(X, WUP)
GATE = MATMUL(X, WGATE)
GS   = SILU(GATE)
MID  = MUL(GS, UP)
OUT  = MATMUL(MID, WDOWN)
Y    = ADD(X, OUT)
```

## Gate results (jotnar-mcp-v2, local)

- `check`: ok, 6 instructions
- `verify target=nonfpu`: ok, `representation=T2`, `errors=[]`
- `run`: ok, OUT/Y `T:[2,8]`
- `certify targets=[nonfpu] parity=true`: **verdict=pass**, `evaluation.parity_exact=true`,
  lane `exact`, width `T2(m_bits=24)`, `rounding=bridge_quantized`, bridge ops `ADD/MATMUL/SILU`
- Emitted artifact: `qwen7b_l0_mlp_t2_smoke-nonfpu` + `.c`, manifest `argv=24`, dtype `t2`
- Certificate: `run-smoke/certificate.json`

Certificate `does_not_prove` (derived): bridge_quantization, canonicalization,
nan_policy, shape_limits. It proves **emission parity**, not float agreement.

`verify_claims` refuses this certificate: `claims[]` is empty. A claim-bearing
certificate (agreement lane vs a float64 reference) is the next gate.

## Gaps found (real, actionable)

1. **RMSNORM is not available for T2 on nonfpu.** The MCP lists no T2 nonfpu
   pattern for RMSNORM (LAYERNORM is supported, but it subtracts the mean, so it
   is not RMSNorm). The certified block therefore starts **after** the norm; the
   norm is a host boundary, declared in `does_not_prove`.
   → Finding class `gap`; core request: add T2 RMSNORM (or a `RMSNORM` lowering
   to LAYERNORM-with-zero-mean if the engine supports a mean-free axis).
2. **Frozen weights are T, not T2.** The npz stores `(s,e,z)` with `z≡0`; there is
   no `m` plane. T2 evaluation is fine with `m=0` at the input, but the artifact
   is "T-encoded weights, T2 evaluation" — say so, don't call the weights T2.
3. **Full scale cannot go through JSON payloads.** 204M weight elements × 4
   planes is not a viable MCP argument. Use `emit` with a shape-only payload,
   then run the emitted binary on binary plane files, then `certify_artifact`
   against an independent float64 reference.

## Real-weight slice (done)

Full `K=3584`, first `N=128` intermediate neurons, `X` = real Qwen2-7B embedding
row (token 100). Weights come straight from the frozen planes (`m=0`, `z=0`).

- `check` ok, `verify target=nonfpu` ok (`representation=T2`, `errors=[]`), `run` ok
- **Parity certificate**: `verdict=pass`, `evaluation.parity_exact=true`
- **Claim certificate**: `CHECK = SUB(Y, REF)`, `assert_max_abs` bound `1.0e-4`
  - claim `eval_agreement`: **pass**, `max_abs=3.923e-07`, `over_count=0`, `total=3584`
  - `assertions.passed=1`, `failed=0`
  - `verify_claims` re-evaluates from the **artifact**: `verdict=pass`
- Structural bound from the payload (MCP policy): `K=2 × 5 × rung_rel(9.403e-4) ×
  output_scale_sum(0.157) = 1.477e-4`; declared `1.0e-4` before the run.

`REF` is the float64 evaluation of the *same lattice-decoded* inputs encoded back
to T2, so `CHECK` gates **evaluation rounding**, not weight quantization. The
weight-quantization gap (lattice vs bf16) is still an open measurement.

Artifacts: `run-real-slice-parity/`, `run-real-slice-claim/`; scripts
`real_slice.py`, `real_claim.py`.

## Observability consequence

The emitted artifact is a pure function and `run` returns an `exact_hash` per
stream. That is the primitive for a cron-free loop:

- state = (weights hash, input planes, output `exact_hash`)
- "is it running" = heartbeat/state freshness, not a scheduler guess
- "what is it doing" = the current stream + hash, reproducible exactly
- restart = reload the hash-pinned state; no ambient ordering
- stop condition = a certified claim (like `eval_agreement`) becoming true or
  provably false, not a wall-clock budget

So the update loop can be a plain program that advances a hash-identified state
and checks a predicate each step, instead of fire-and-forget cron cycles.

## Next

1. Scale to the full `3584×18944` via the binary artifact path (`emit` with a
   shape-only payload → run the binary on binary planes → `certify_artifact`).
2. Measure lattice-vs-bf16 weight error and add it as a separate, declared claim.
3. Wrap the emitted binary in an OpenAI-compatible `/v1` shim (`serve.py`
   protocol: argv plane files, `step` on stdin, `READY` on stdout).
4. Register it as a Hermes `custom` provider; route per-session via `pre_llm_call`
   (default opt-in, global swap behind a config flag).

## Full width (measured, not certified)

`jotnar build l0_mlp_full.asm --payload l0_shapes.json --outputs OUT,Y \
  --workdir build_full --name qwen7b_l0_mlp_full --shape-only --target nonfpu`

- 24-argv binary, `Y` plane sha256 prefix `180aa01798baad3c`, run **3.69 s**, ~2.0 GB RSS
- eval agreement vs float64 on the same lattice inputs: `max_abs 6.79e-06` (`ref_max 0.0542`)
- lattice-vs-bf16 weight rel: `wup 2.686e-04`, `wgate 2.733e-04`, `wdown 2.684e-04`
- block output, lattice vs bf16 weights: `max_abs 3.65e-07`
- artifact vs bf16: `max_abs 6.79e-06`

Not certified: the MCP cannot ingest a 204M-element T2 payload, and
`certify_artifact` has no T2 multi-plane dtype (FINDINGS B-005). The certified
claim remains the 128-neuron slice; the full width is measured and hash-pinned.

Toolchain change: `src/payload.rs::feeds_from_json_shapes` now accepts `T`
streams (zero triple) so `jotnar build --shape-only --target nonfpu` works for
T2. Rebuilt `target/release/jotnar`.

## Interface (done)

`serve_shim.py` serves the emitted artifact as an OpenAI-compatible endpoint:

```
GET  /health              -> status, artifact_sha256, runs, last_step, last_ms
GET  /v1/models
GET  /v1/jotnar/state
POST /v1/chat/completions  (JSON or SSE)
```

- bound `0.0.0.0:8765` on the workstation (`192.168.1.103`), reachable from
  `mintsession2` (192.168.1.195)
- same prompt -> identical `step_hash` (`8940e7678eb2512a` twice); different
  prompt -> different hash
- per request: hash-expand prompt -> 3584-vector -> T2 encode -> run emitted
  binary -> decode Y -> sha256 of the four plane files = `step_hash`

Hermes routing, without touching the live gateway, via an isolated data root:

```
cp ~/.hermes/config.yaml /tmp/hermes-shim/config.yaml
# patch: provider custom, base_url http://192.168.1.103:8765/v1,
#        default jotnar-qwen2-7b-l0mlp-t2
CUSTOM_API_KEY=dummy HERMES_HOME=/tmp/hermes-shim \
  hermes -z "ping the jotnar t2 block" \
  --provider custom -m jotnar-qwen2-7b-l0mlp-t2
```

Returned:
```
[jotnar-t2] artifact=93b7d4ac30c1 step=feba19b7e4f6dc03 ms=3525 Y[0:4]=[...]
```
This is a deterministic transform, not a language model. A useful chat session
still needs B-002 (ROTARY) and B-004 (ARGMAX); RMSNORM and BATCH_MATMUL are done.

## T2 opcodes implemented (this session)

| op | reference | emitter | witness | gate |
|---|---|---|---|---|
| `RMSNORM` | `phi_core::t2::rmsnorm` | `nf_t2_rmsnorm_row` | `t2_nonfpu_rmsnorm` | certify pass, `parity_exact` |
| `BATCH_MATMUL` | `phi_core::t2::batch_matmul` | `nf_t2_matmul2` | `t2_nonfpu_bmm` | certify pass, `parity_exact` |
| `ROTARY` | `phi_core::t2::rotary` | T2 pair rotation on baked rope tables | `t2_nonfpu_rotary` | certify pass, `parity_exact` |
| `ARGMAX` | `phi_core::t2::argmax` | `nf_t2_cmp` | `t2_nonfpu_argmax` | certify pass, `parity_exact` |

- `RMSNORM` uses the row-local max exponent and the same bridge as `LAYERNORM`,
  mean-free, eps from `CONFIG eps_ln` (default 1e-6) — the Qwen2 RMSNorm value.
- `BATCH_MATMUL` loops batches through the same block-floating dot as `MATMUL`;
  a single batch in `B` broadcasts.
- Gates: `cargo test -p jotnar --release --lib` → **101 passed**;
  witness suite → **6 passed**; `explain` reports both available for
  `kind=T2, target=nonfpu`.

Still open for a full forward: `ROTARY` (B-002) and `ARGMAX` (B-004).

## Block composition (certified)

All four opcodes compose in one listing: `RMSNORM -> QKV -> ROTARY -> BATCH_MATMUL
(QKᵀ) -> SOFTMAX -> MATMUL (PV) -> O -> residual -> RMSNORM -> SwiGLU MLP ->
residual -> ARGMAX`.

- toy width 4, 1 head, seq 3, no causal mask; 23 instructions
- `verify` → `representation=T2`, `errors=[]`
- `certify targets=[nonfpu] parity=true` → **verdict=pass**, `parity_exact=true`,
  `rounding=bridge_quantized`; certificate `runs/t2_block_compose/certificate.json`
- `ARGMAX` on the block output: `[2,0,0]`

This is the composition gate: the primitives are not certified in isolation only;
they survive in a full attention+MLP block.

## GQA + causal block (certified)

Full block with **4 query heads / 2 KV heads** (GQA), RoPE, a causal mask, and the
SwiGLU MLP, all with 2-D T2 primitives (`TRANSPOSE` is 2-D only in T2, so heads
are sliced and concatenated column-wise):

- 65 listing lines, 49 instructions; hidden 16, head_dim 4, seq 3
- per head: `SLICE -> ROTARY -> TRANSPOSE(K) -> MATMUL(QKᵀ) -> SELECT(causal
  mask, -30) -> SOFTMAX -> MATMUL(PV)`; heads 0,1 share KV 0; heads 2,3 share KV 1
- `CONCAT(..., 1)` merges heads, `MATMUL(., WO)`, residual, second RMSNorm, MLP
- `verify` → `representation=T2`, `errors=[]`
- `certify targets=[nonfpu] parity=true` → **verdict=pass**, `parity_exact=true`,
  bridge ops `ADD, MATMUL, RMSNORM, ROTARY, SILU, SOFTMAX`
- `ARGMAX` → `[2,3,4]`; certificate `run-gqa-block/certificate.json`

Two friction points surfaced and are filed as B-007 (T2 `CONCAT` ignores its axis
argument) and B-008 (`SELECT` layout wants an `I` mask, not `Bool`). Both are now
fixed: T2 `CONCAT` refuses any axis other than 1, and the layout engine accepts
kind unions so `SELECT` takes `I|Bool:*`.

## HF agreement — layer-0 norm+MLP (measured)

First real comparison against Qwen2-7B-Instruct (bf16, CPU, transformers 5.18).
Prompt `"The capital of France is"` (seq 5), last token. HF hooks capture the
post-attention-layernorm input (residual), its output (`xnorm`), and the MLP
output; the T2 binary computes `H = RMSNORM(X, LN)`, `OUT = MLP(H)`, `Y = X + OUT`.

| comparison | max_abs | rel_max |
|---|---|---|
| `X` lattice round-trip vs residual | `5.78e-08` | `2.53e-08` |
| `H` vs HF `xnorm` | `5.13e-03` | `6.08e-04` |
| `OUT` vs HF `mlp_out` | `2.98e-03` | `2.14e-03` |
| `Y` vs `residual + mlp_out` | `2.98e-03` | `8.15e-04` |

Binary time 4.7 s. Artifacts: `run-hf-agreement/` (`hf_agreement.py`,
`metrics.json`, captured HF activations).

Measured, not certified (B-005). The weights are frozen **T** (`m=0`), so the
dominant gap is lattice weight quantization (~2.7e-4 per tensor). Re-encoding the
weights as T2 (`m_bits=24`) should cut that substantially.

Note for the harness: a T2 zero is `z=1`; a decoder that ignores `z` reports
zero as `1.0` (`s=1,e=BIAS,m=0`). The first run hit exactly that and was a
harness bug, not a binary bug.

## Trained checkpoint end to end (certified)

`demos/model-block/trained` (real trained F32 checkpoint, D=64, 4 heads,
head_dim 16, context 16) through `demos/model-block/attn4-causal-t2.asm`:

| comparison | max_abs | rel_max |
|---|---|---|
| `N2` vs numpy reference | `9.62e-06` | `4.14e-06` |
| `RES` vs numpy reference | `1.20e-05` | `3.51e-06` |

- `check` 42 instructions, `verify` `representation=T2`, `errors=[]`
- `certify targets=[nonfpu] parity=true` → **verdict=pass**, `parity_exact=true`
- reference: `scripts/model_common.py::reference_block` (numpy F32, causal)
- artifacts: `run-ckpt-block0/` (certificate + `metrics.json`)

This is the first **real trained checkpoint** running through the new T2
opcodes, end to end, with a certified artifact. It compares the *causal* T2
block against a *causal* numpy reference on the trained weights; the
checkpoint's own graph is non-causal (next section).

**T2 mask constraint (B-009):** the additive mask sentinel must be
bridge-representable. `-1e9` exceeds `FRAC_CAP=13312` and `to_fixed` silently
zeroes it, which inverts the mask (N2 off by 36%). Use `-60`; then the block
agrees at `4.1e-6`.

## Full sentence (T2, certified)

The complete trained graph, all stages in T2:

```
tokens -> embedding -> attn0 -> mlp0 -> attn1 -> mlp1 -> final_norm -> head -> logits
```

The checkpoint has no `causal` flag, so its graph is **non-causal**
(`attn4-t2.asm`); the causal listing is a separate graph.

| stage | max_abs | rel_max |
|---|---|---|
| block0 N2 | — | `9.14e-06` |
| block0 OUT | — | `4.50e-05` |
| block1 N2 | — | `6.37e-05` |
| block1 OUT | — | `1.29e-04` |
| **final LOGITS** | `5.18e-04` | `6.02e-05` |

- **argmax match 16/16** vs the numpy reference
- head `certify targets=[nonfpu] parity=true` → **verdict=pass**, `parity_exact=true`
- artifacts: `run-sentence-t2/` (certificate + `metrics.json`)
- scripts: `t2_sentence_run.py`; listings `attn4-t2.asm`, `mlp-t2.asm`, `head-t2.asm`

Drift is monotone through the stack (4e-5 → 1.3e-4 at block1 OUT), then the
head keeps logits at `6e-5` relative. The argmax prediction is unchanged on
every token.

## Serving the T2 sentence (verified with Hermes)

The whole sentence is one compiled artifact:
`jotnar build demos/model-block/sentence-t2.asm --shape-only --target nonfpu`
→ `sentence_t2` (114-line listing, 88 argv).

`serve_t2_sentence.py` exposes it as OpenAI-compatible `/v1`:

- local `192.168.1.103:8767`; 16 greedy steps in ~230 ms
- `/v1/chat/completions` returns the decoded bytes plus per-step hashes and the
  artifact sha256
- Hermes reached it from `mintsession2` via an isolated `HERMES_HOME`
  (`/tmp/hermes-t2`, provider `custom`, base_url `http://192.168.1.103:8767/v1`).
  5 calls landed; the reply is the tiny model's bytes (` the the the ...`).
- the live gateway was untouched; `rc=2` from Hermes is its continuation/answer
  loop, not a transport failure.

This is transport-correct end to end. The output is degenerate because the
model is a 464 KB next-byte checkpoint, not because the T2 path is wrong.
Port `8766` is an unrelated depth demo; use `8767`.

## Full 28-layer Qwen2-7B forward (T2 m=30 / bridge_f=30, vs float32)

All 28 layers chained (`OUT → X`), one layer binary reused, **12.0 min** total.

- per-layer `rel` vs **float32**: `6.5e-5` at layer 0, then flat at
  `~2.3e-4` through layer 26 (one `1.4e-3` at layer 2).
- **final pre-norm** vs float32 `2.72` max_abs, **`1.76e-3` relative**.
- **logits vs float32**: `max_abs 4.52e-2`, `mean_abs 5.96e-3`,
  **`2.36e-3` relative**; **argmax 5/5**, top1 `[2701,315,279,11,12095]`.
- artifacts: `run-qwen-28/` (`metrics_f32.json`)

Two corrections from the earlier bf16 run:

1. HF's `hidden_states[-1]` is the **post-norm** state; the layer-27 output is
   pre-norm. Comparing them produced the bogus `8.97e+0`. Against the captured
   pre-norm input of `model.norm`, the final error is `1.76e-3`.
2. The bf16 reference, not T2 precision, was the limiter: layer 0 is `3.1e-3`
   vs bf16 at both f=24 and f=30, but `6.5e-5` vs float32. Against float32 the
   chain stays flat at `2.3e-4`, so the earlier drift was bf16 reference noise.
   The bf16 model's top1 at position 0 is `220`; float32 (and T2) say `2701`.

Raising f to 30 exposed an `int64` overflow in the C RMSNorm on
wide-dynamic-range rows (`norm * wq ≈ 2^66`); fixed by widening the product to
`__int128` (Rust already used i128).

## Speed (32 threads)

| step | before | after |
|---|---|---|
| one layer binary | 17.0 s | **2.4 s** |
| final norm + head | 57.4 s | **7.9 s** |
| 28-layer chain | 12.0 min | **5.8 min** |

- `MATMUL` now parallelizes over the flattened `m*n` outputs, so 32 threads help
  even at seq=1; `CONFIG threads 32`. `-O3` gave no gain, kept `-O2`.
- fidelity unchanged: final pre-norm `1.76e-3`, logits `2.36e-3`, argmax 5/5.
- the chain is now ~1.7 min compute + ~4.1 min Python weight encoding, so the
  next win is an **encode-once weight cache**, then a cache-friendly GEMM loop
  order, then KV-cache decode.
- artifacts: `run-qwen-28/metrics_speed.json`

