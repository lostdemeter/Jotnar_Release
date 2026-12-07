# Findings — Qwen2-7B / Jotnar T2 bridge

Ledger for the layer-0 MLP bridge work. Each entry has a reproduction.
Classes follow the research charter: `friction`, `missing-shape`,
`unhelpful-refusal`, `wrong-shape`, `gap`.

Toolchain: `jotnar-mcp-v2 0.1.0`, local `jotnar_staging` build.

---

### B-001 — T2 RMSNORM has no nonfpu pattern
- date: 2026-12-01
- class: gap
- evidence: `explain {mnemonic:"RMSNORM", kind:"T2", target:"nonfpu"}`
  ```
  RMSNORM is not available for kind T2 on target nonfpu: nonfpu T2: no pattern for RMSNORM.
  supported: ADD, CONCAT, CONV2D, DECONV2D, DIV, GATHER, GELU, GT, LAYERNORM, MATMUL,
  MUL, RELU, RESHAPE2, RESHAPE3, RESIZE2D, SELECT, SILU, SLICE, SOFTMAX, SOFTMAX_WIDE,
  SQUARE, SUB, T2CONST, T2IDX, TRANSPOSE
  ```
- what the agent expected: RMSNorm in T2, since it is the norm Qwen2 uses.
- what happened: refused. `LAYERNORM` is supported but subtracts the mean, so it is a
  different function; there is no mean-free normalization op.
- cost: the certified block must start *after* the norm; RMSNorm has to be a host
  boundary, which weakens the "whole sublayer is in Jotnar" claim.
- proposed fix: add a T2/nonfpu RMSNORM lowering (sum of squares, DIV, and a fixed
  sqrt path), or a `NORM` flag that selects mean-free behavior.
- status: fixed — `phi_core::t2::rmsnorm` + `nf_t2_rmsnorm_row` (row-local max
  exponent, same bridge as LAYERNORM), witness `t2_nonfpu_rmsnorm`, `certify`
  verdict pass with `parity_exact`. `cargo test -p jotnar --lib` 101/101.

### B-002 — T2 ROTARY has no nonfpu pattern
- date: 2026-12-01
- class: gap
- evidence: `explain {mnemonic:"ROTARY", kind:"T2", target:"nonfpu"}`
  ```
  ROTARY is not available for kind T2 on target nonfpu: nonfpu T2: no pattern for ROTARY.
  ```
- what the agent expected: RoPE in T2 so attention can be expressed.
- what happened: refused. This blocks every attention layer.
- cost: no full transformer forward pass in T2; the model stays a set of certified
  blocks, not a language model.
- proposed fix: a T2 ROTARY lowering (lattice-closed sin/cos via a baked table, or a
  rotation recurrence that never needs libm).
- status: fixed — `phi_core::t2::rotary` + T2 emitter pair rotation using the
  baked `NF_RC*`/`NF_RS*` tables (T-encoded, m=0), witness `t2_nonfpu_rotary`,
  `certify` verdict pass with `parity_exact`.

### B-003 — T2 BATCH_MATMUL has no nonfpu pattern
- date: 2026-12-01
- class: gap
- evidence: `explain {mnemonic:"BATCH_MATMUL", kind:"T2", target:"nonfpu"}`
  ```
  BATCH_MATMUL is not available for kind T2 on target nonfpu: nonfpu T2: no pattern for BATCH_MATMUL.
  ```
- what the agent expected: batched QKᵀ and PV matmuls in T2.
- what happened: refused. Plain `MATMUL` is supported; the batched form is not.
- cost: attention cannot be lowered; a workaround is to loop heads as separate
  MATMUL streams, but that changes the listing shape and was not attempted here.
- proposed fix: lower BATCH_MATMUL to a per-batch loop of the existing T2 MATMUL
  pattern.
- status: fixed — `phi_core::t2::batch_matmul` + `nf_t2_matmul2` (per-batch
  block-floating dot, batch-broadcast supported), witness `t2_nonfpu_bmm`,
  `certify` verdict pass with `parity_exact`.

### B-004 — T2 ARGMAX has no nonfpu pattern
- date: 2026-12-01
- class: gap
- evidence: `explain {mnemonic:"ARGMAX", kind:"T2", target:"nonfpu"}`
  ```
  ARGMAX is not available for kind T2 on target nonfpu: nonfpu T2: no pattern for ARGMAX.
  ```
- what the agent expected: greedy token selection in T2.
- what happened: refused. Sampling cannot be expressed in the exact lane.
- cost: the decode loop must hand the logits back to a host sampler; the generation
  step is outside Jotnar.
- proposed fix: an exact ARGMAX over T2 planes (compare decoded lattice values with
  integer ordering), or an explicit "sampling is a host boundary" statement.
- status: fixed — `phi_core::t2::argmax` + `nf_t2_cmp` (sign class, then
  exponent/mantissa; ties first), witness `t2_nonfpu_argmax`, `certify` verdict
  pass with `parity_exact`.

### B-005 — full-scale T2 cannot be certified through the MCP
- date: 2026-12-01
- class: gap
- evidence:
  - `emit` requires a data-bearing payload (`parse_payload` -> `feeds_from_json`),
    so a 18944-neuron weight set (204M elements x 4 planes) cannot be passed.
  - `jotnar build --shape-only` rejected `T` streams until patched:
    `stream 'WDOWN': shape-only T payload is not supported`
    (patched in `src/payload.rs` to emit a zero triple; rebuild required).
  - `certify_artifact` has no T2 dtype: `dtype_width` accepts only
    `f32/f64/i64/u8/bool`, and each input is one file, not four planes.
- what the agent expected: `build --shape-only` -> run the binary on binary plane
  files -> `certify_artifact` against a float64 reference.
- what happened: build+run works; the gate cannot ingest the result. Full width is
  therefore **measured, not certified** (see NOTES).
- cost: the full 18944-neuron MLP has no sealed certificate; only the 128-neuron
  slice does.
- proposed fix: add a binary T2 payload path (`feeds_from_binary` with `kind:"T"` and
  four plane spans) and a T2 mode to `certify_artifact` (four plane files per input,
  decode for the reference comparison).
- status: open (shape-only T patch applied locally)

### B-006 — parity-only certificates cannot be re-evaluated- date: 2026-12-01
- class: friction
- evidence: `verify_claims {certificate: ".../qwen7b_l0_mlp_t2_smoke/certificate.json"}`
  ```
  certificate has an empty claims[]; nothing to re-evaluate
  ```
- what the agent expected: a `verdict: pass` parity certificate to re-verify.
- what happened: `verify_claims` refuses a claim-less certificate, even though
  `parity_exact: true` is recorded. The observable gate (`assert_*`) must be present.
- cost: the smoke certificate is sealed but not re-evaluable; the real-weight slice
  was re-run with an `assert_max_abs` claim to get a re-evaluable certificate.
- proposed fix: allow a built-in `parity_exact` claim to be declared and re-checked.
- status: open

---

## Measured (not certified) — full width

- Artifact: `jotnar build l0_mlp_full.asm --shape-only --target nonfpu` -> 24-argv
  binary, `Y` planes sha256 prefix `180aa01798baad3c`.
- evaluation agreement vs float64 on the same lattice inputs: `max_abs 6.79e-06`
  (`ref_max 0.0542`)
- lattice-vs-bf16 weight rel: `wup 2.686e-04`, `wgate 2.733e-04`, `wdown 2.684e-04`
- block output, lattice vs bf16 weights: `max_abs 3.65e-07`

### B-007 — T2 CONCAT ignores the axis argument
- date: 2026-12-01
- class: wrong-shape
- evidence: assembler arity needs 3 args (`CONCAT(A, B, axis)`), but the T2
  interpreter arm is `one(concat(triple(args,0)?, triple(args,1)?)?)` and
  `concat` is hard-coded to axis 1 (`[rows, da] + [rows, db]`). So
  `CONCAT(A, B, 0)` and `CONCAT(A, B, 1)` are the same operation, and a 2-arg
  call is a check error.
- what the agent expected: the axis literal to select the concatenation axis.
- what happened: axis is ignored; only column concat exists.
- cost: the GQA block had to be laid out so every concat is column-wise.
- proposed fix: read `args[2]`; refuse any axis other than 1 (or implement 0).
- status: fixed — the T2 arm now reads the axis and refuses non-1:
  `T2 CONCAT supports axis 1 only (got 0); the emitter is column-wise`.

### B-008 — SELECT layout wants an `I` mask, but the reference accepts Bool
- date: 2026-12-01
- class: friction
- evidence: `verify` on `IN MASK AS Bool:[3,3]` + `SELECT(MASK, A, B)`:
  ```
  layout kind mismatch: want I:*, got Bool:[3,3]
  ```
  while `select_t2` itself accepts `Value::Bool`, `Value::I64`, `Value::U8`.
- what the agent expected: a Bool mask to be the natural causal-mask type.
- what happened: the layout signature is `I:*`, so the payload/declaration must
  use an integer mask.
- cost: one verify round-trip; the error names the fix, so low.
- proposed fix: widen the SELECT mask signature to `Bool|I|U8`, or document the
  `I` requirement.
- status: fixed — `layout::resolve` now accepts kind unions (`I|Bool:*`), and the
  `SELECT` signature is `I|Bool:*`; a `Bool` mask now passes `verify`.

### B-009 — T2 additive masks underflow to zero past FRAC_CAP
- date: 2026-12-01
- class: wrong-shape (silent numeric)
- evidence: trained checkpoint block 0, causal attention, `MASK = -1e9` above the
  diagonal. `M1` (masked scores) matched the reference, but `P1` came out
  uniform over the **masked** columns and `N2` was off by `3.6e-1` relative.
  Re-running with `MASK = -60` gives `N2` rel `4.1e-6`.
  Cause: `lattice::to_fixed` returns `0` when `d = m0 - e > FRAC_CAP` (13312);
  a `-1e9` sentinel has a larger exponent gap than the row's real scores, so it
  converts to `0` and becomes the row maximum.
- what the agent expected: `-1e9` acts as `-infinity` in the softmax.
- what happened: it became `0`, inverting the mask for rows whose real maximum
  was negative.
- cost: 30%+ block error, invisible to emission parity (interpreter == emitter).
- proposed fix: document the T2 mask constraint (use a bridge-representable
  sentinel such as `-60`), and make `to_fixed` refuse or clamp out-of-range
  rather than returning `0`.
- status: documented; the T2 listing and driver use `-60`.

### B-010 — T2 softmax saturates logits above φ^16
- date: 2026-12-01
- class: gap
- evidence: Qwen2-7B layer 0, head 0. `SC0` matched (`max_abs 7.5e-04`,
  scores up to 2542) but `P0` was off by `0.8`. A direct `SOFTMAX` test on
  `[2542,-60,-60,-60,-60]` matched after the fix; the emitted C still had a
  hardcoded `8192` guard while the Rust side used `WIDE_CAP`.
- cause: `tabs.base` (and the C `nf_t2_base`) return `1.0` when the exponent gap
  exceeds `WIDE_CAP` (8192). Logits above φ^16 ≈ 2204 collapse to `1.0`, so the
  softmax sees a flattened row and loses the peak.
- cost: 80% probability error on a real 7B layer, invisible to emission parity.
- fix: widen `WIDE_CAP` to `32768` and bake `NF_WIDE` / `NF_T2_WIDE` into the
  emitted C instead of the literal `8192`.
- status: fixed.

### B-011 — HF Qwen2 RoPE is half-split; repo ROTARY is adjacent-pair
- date: 2026-12-01
- class: wrong-shape
- evidence: Qwen2-7B layer 0 with raw HF weights: `OUT` off by `5.6e-01`
  relative. `N1/Q/K/V` matched at ~1e-6; `O` was off by 21%.
- cause: HF `rotate_half` pairs `(j, j+d/2)` within a head; the repo `ROTARY`
  pairs adjacent `(2i, 2i+1)`. The attention scale `1/√d` was also missing.
- fix (host weight prep, no language change): interleave the two halves of each
  head's Q/K columns (and biases), and fold `1/√d` into `WQ`/`BQ`. Scores are
  permutation-invariant, so V and O stay untouched. Layer 0 then matches at
  `3.1e-3` relative.
- status: worked around in `run_qwen_l0.py`.

### B-012 — f=30 C RMSNorm overflows int64 on wide-dynamic-range rows
- date: 2026-12-02
- class: gap
- evidence: raising the layer to `CONFIG t2 30` / `bridge_f 30` made layer 0
  worse (`2.2e-1` vs `3.1e-3`). `N1` (RMSNorm) failed first
  (`max_abs 1.36e1`); small MATMUL/SOFTMAX at f=30 were fine.
- cause: the emitted `nf_t2_rmsnorm_row` multiplied `norm * wq` in `int64`;
  at f=30 on rows with a large dynamic range this reaches ~2^66 and wraps.
  The Rust reference already used `i128`.
- fix: widen `d*S`, `q*S`, and `norm*wq` to `__int128` in the C helpers
  (RMSNorm and LayerNorm). Layer 0 returns to `3.1e-3` (bf16) / `6.5e-5` (f32).
- status: fixed.

### B-013 — bf16 reference masks T2 fidelity; compare against float32
- date: 2026-12-02
- class: friction
- evidence: layer 0 is `3.116e-3` vs bf16 at f=24 and `3.113e-3` at f=30
  (precision-independent), but `6.5e-5` vs float32. Full chain vs float32:
  per-layer `~2.3e-4`, final pre-norm `1.76e-3`, logits `2.36e-3`, argmax 5/5.
  vs bf16 it looked like drift (final `1.80e0`, argmax 4/5, first token `220`
  vs `2701`).
- cause: HF's bf16 forward has its own rounding; T2 is more exact, so it tracks
  float32, not the bf16 trajectory. The bf16 top1 at position 0 differs from
  both float32 and T2.
- fix: validate the T2 implementation against a float32 HF reference; record
  bf16 comparisons separately.
- status: documented.

### Qwen2-7B layer 0 (T2, measured)

Real bf16 weights → T2 planes; 28 Q / 4 KV heads, head_dim 128, RoPE θ=1e6,
causal mask `-60`, full attention + MLP + residual.

| comparison | max_abs | rel_max |
|---|---|---|
| `OUT` vs HF `hidden_states[1]` | `4.11e-02` | `3.12e-03` |
| head-0 `P0` / `A0` / `O` | `6.95e-05` / `6.65e-05` / `1.85e-04` | — |

- build: `jotnar build demos/qwen2-7b/layer0-t2.asm --shape-only --target nonfpu`
- run: 17.0 s for the layer
- artifacts: `run-qwen-layer0/`

