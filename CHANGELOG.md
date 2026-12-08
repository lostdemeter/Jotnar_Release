# Changelog

## Unreleased

### Geometric downcast / invariant study

- New `docs/GEOMETRIC_DOWNCAST.md`: the T2→T downcast law (exact on the
  φ-lattice, bounded ≤ φ^(1/1024)−1 ≈ 4.70e-4 off it), a certified φ-block
  downcast/upcast round-trip (exact on a declared subspace, certified negative
  off it), the φ-scale moment homomorphism (`MUL` adds φ exponents exactly), a
  seedless `γₙ·K mod 2π` projection replacing random JL, and the operator-vs-frame
  split (exact operator, input-dependent frame).
- New `demos/geometric-downcast/`: runnable listings for the round-trip, the
  moment, and the seedless projection (`jotnar check` / `jotnar run`).
- `llm/docs/QWEN_PROTOCOL.md`: an independent torch-based reproduction of the
  global-invariant protocol on Qwen2.5-1.5B base+instruct (depth ~25 %, checkpoint
  ~91 %, readout top-1 0.93 at L14–L19, layer-local), plus the decision-frame
  control (a gradient frame does not beat the energy frame) and the Whisper
  energy-is-the-gauge contrast.
- `llm/tools/seedless_projection.py`: deterministic γₙ JL/feature map (no seed),
  an orthogonal `--basis hadamard` variant (exact isometry at `r = next power of
  two ≥ d`), and the **golden key step** (`--key golden`, φ⁻² Hurwitz-optimal).
  The consecutive key made some zeros near-constant (γ₇₀/γ₁₂₄, rank 251/256);
  the golden step removes that resonance. `--check` refuses a rank-deficient
  basis. `zero_select.py` selects the zero subset (deterministic GA; JL or
  weight fitness), and `readout_fit.py` compares the fixed `RᵀW` readout with a
  fitted one. The Qwen case uses the Hadamard + golden diagonal (`r=176`,
  p99 0.107, 1-NN 1.0).
- `crates/jotnar-mcp/acceptance/geometric-downcast/`: acceptance task for the
  φ-block round-trip (scope → declare → certify; pass + certified negative).
- Plan-driven `jotnar downcast` (`src/downcast.rs`): `phi_scale`,
  `roundtrip_elide`, and trusted-plan `precompose` rewrites, with a required lane
  and an optional `--payload` gate (byte parity for exact, a declared bound for
  acceptance). `demos/geometric-downcast/pipeline/` has the runnable slice and a
  `certify_chain` composition demo (two laws pass; a control fails).
- Whole-graph precomposition at `--opt 2` (`src/precompose.rs`): folds
  `OP(OP(X,R),W)` to `OP(X,R·W)` from the payload. `IMATMUL` is exact; `MATMUL`
  and `MATMUL_F16` are acceptance rewrites with a declared `--precompose-bound`,
  gated **against the original listing** so the composition is bounded. Dead
  `R`/`W` are pruned (and scrubbed from `half_inputs`/`ipc_share`); the extended
  payload is written via `--payload-out` / `build`'s sidecar. New `jotnar opt`
  command.
- `demos/geometric-downcast/qwen/`: a real Qwen2.5-1.5B layer-14 activation/weight
  case. The seedless rank is chosen from the measured neighbour margin
  (`r=128` of `d=256`), the fold gates at `1.8e-15` against a declared `2.7e-9`,
  and the emitted C artifact agrees with the interpreter byte-for-byte (`0.0e+00`). The rank
  table keeps the p99/1-NN tail visible.
- `serde_json` now enables `float_roundtrip`, so payload f64 values round-trip
  exactly: the gate's measurement matches the emitted payload (the Qwen artifact
  comparison is byte-identical), and an acceptance bound below four ulps of the
  outputs is refused as not meaningful.
- `asm::parse` validates `CONFIG t2`/`bridge_f` widths at assembly time, and the
  C target defines the packed-plane tables it references.

### MCP release candidate (experimental)

- New `rc` tool: the v2 MCP is aware of the experimental geometric-downcast
  techniques (`t2_t_downcast`, `phi_block_roundtrip`, `phi_scale_moment`,
  `gaussian_amplitude`, `seedless_projection`, `operator_vs_frame`), marks them
  `experimental` / `certified: false`, and asks sessions to improve, refute, or
  modify them with a reproducer and a gate or witness. Covered by
  `crates/jotnar-mcp/tests/rc_registry.rs`.
- Fix `main`'s core/MCP drift so the crate builds and tests: handle
  `Value::Shape` as not-testable in the numeric reports (`certify.rs`,
  `chain.rs`), and move the `RMSNORM`, `BATCH_MATMUL`, `ROTARY`, `ARGMAX` T2
  cells into the supported set and out of `T2_NOT_YET`. `cargo test -p
  jotnar-mcp` is green.

### LLM lane — model lanes

- Llama-2-7b-chat (MHA 32/32/128, rope 1e4, eps 1e-5, vocab 32000) and
  Meta-Llama-3.1-8B-Instruct q5_k_m (GQA 32/8/128, vocab 128256, rope 5e5
  with llama3 scaling) run on the same decode/prefill graph as Qwen2 and
  Mistral. Llama-3.1 answers 42 for 17+25 and Tokyo for Japan; Longboat is
  2/2 host and 2/2 model on Qwen2-7B, Mistral-7B, Llama-2-7B and
  Llama-3.1-8B.
- `Geom` carries `rms_norm_eps` (Qwen2 1e-6, Llama/Mistral 1e-5),
  `rope_theta` (Llama-2's null defaults to 1e4) and the llama3 rope scaling
  through `CONFIG rope_scaling/rope_factor/rope_low/rope_high/rope_orig`.
  `ROPE` applies the low/high-frequency blend in the interpreter, HIP, CUDA
  and C.
- Qwen2.5-7B-Instruct onboarded by the agent from safetensors: 596 streams,
  fused 300-line decode, 750/750 prefill, verify 0 errors. Standalone graded
  smoke passes all hard checks (Tokyo, 42, alphabet, Paris); the gate suite is
  2/2. Signature: `qwen2:3584/28/4/128:i18944:v152064:l28:rope1e6:bias:untied`.
- Longboat drove the full pipeline on the 7900 XTX: model_probe (ready) ->
  model_convert (596 streams checked, 88 s) -> model_build (748/750/750 lines,
  verify 0 errors, 24 s) -> model_smoke (3.7 s warmup, deterministic) on the
  Qwen2-1.5B q5_k_m GGUF. Smoke does not grade quality: the 1.5B answers
  17+25 with "32" (as does HF on the same weights).
- `setup_model --config FILE` supplies geometry from the HF `config.json` for
  a GGUF build; bartowski's Llama-3.1 GGUF has no `llama.rope.scaling.*`.

### Fixes

- **Qwen2.5-3B/1.5B onboarded.** Both safetensors, tied, QKV bias, dh=128;
  signatures `qwen2:2048/16/2/128:i11008:v151936:l36:rope1e6:bias:tied` and
  `qwen2:1536/12/2/128:i8960:v151936:l28:rope1e6:bias:tied`. Graded smoke
  passes all hard checks (42, Tokyo, alphabet, Paris) and the gate suite is
  2/2 for both; warmup 4.4 s / 2.0 s.
- **Longboat defaults to Qwen2.5-7B.** The gate suite is 2/2 on it; the old
  Qwen2-7B work dir was removed. Grading profiles now cover the 3B/1.5B class
  (Qwen2 and Qwen2.5 share the geometry).
- **Lean conversion by default.** model_convert writes only `decode_io`
  (what the lane reads); `--per-layer` opts into the legacy cache. The
  Qwen2.5-7B work dir is 16 GB instead of 29 GB.
- **Global invariant brief for a hardware lane.** `llm/docs/GLOBAL_INVARIANT_BRIEF.md`
  states the problem (find a canonical, preserved, exact invariant of the layer
  chain, or prove none exists), the four failure modes, why an exact FPGA lane
  can distinguish them (minimal carried state, gauge symmetries, seams,
  same-boundary/different-interior witnesses, resource=rank), and concrete
  joint experiments. It is a research brief, not a certificate.
- **Cross-checkpoint store and synthesis.** Transferring the linear state->write
  store between base and instruct is 0.93 within and 0.93/0.91 across (KL
  4.3e-2/7.5e-2), rank 256: cross does not degrade beyond within, so the ceiling
  is the nonlinear SWIGLU, not the checkpoint. `llm/docs/CROSS_STORE.md`.
  `llm/docs/SYNTHESIS.md` states the qualified contract: the shared write frame
  is the invariant (88-94% across checkpoints), approximately behaviorally
  sufficient (0.84-1.00); the coefficients are the active, nonlinear part.
- **All-layer 2x2: the frame contract is layer-local.** Running the cross-checkpoint
  replacement at L14-L19 (rank 256, 43 prompts) gives own-frame top-1 0.95-1.00
  (instruct) and 0.86-0.95 (base); cross-frame means are 0.950 and 0.922, with
  no stable direction (the L14 asymmetry reverses at L19). The frame is an
  approximate contract, not a containment order; differences are 2-5 prompts.
  `llm/docs/PROFILE_2X2.md`.
- **Behavioral cross-checkpoint: the frame transfers base→instruct.** With
  `model_write_replace.py --frame-acts`, the 2x2 at L14 rank 256 (43 held-out
  prompts) is: instruct+base frame top-1 1.00 (KL 1.65e-2); base+instruct frame
  0.88 (KL 1.38e-2); own frames 1.00 (instruct) and 0.93 (base). The base frame
  contains the instruct writes, so base→instruct is preserved; the reverse loses
  low-margin decisions. The instruct model is also more robust to frame
  replacement than base. `llm/docs/CROSS_CHECKPOINT.md`.
- **Write replacement: the frame is the behavioral contract.** `model_write_replace.py`
  replaces L14's write with a zero, frame-projection, or linear-store variant,
  builds a LOGITS artifact (MATMUL_F16/ADD_BIAS constants), and compares to the
  unmodified model on 43 held-out prompts. `zero` is bit-identical to the
  reference. The top-256 frame preserves top-1 (1.00, KL 8.3e-3; r=128 also
  1.00), while the linear store loses it (0.93) and is flat from r=64 to 384 —
  the failure is the nonlinear addressing, not the rank. `llm/docs/WRITE_REPLACE.md`.
- **Store contract: the write frame is the invariant.** `model_store.py` fits
  `D ~ (RES-mu) K diag(G) V^T + mu` with `(key, value, gain)` entries. The exact
  contract passes on L14-L19 (entry==matrix parity, empty==base, add/remove
  exact by recomputation, remove-all==base). The linear state->write store is
  only ~30-50 % faithful (SWIGLU is nonlinear), but the write frame itself is
  preserved base<->instruct: 88-94 % at r=128-256, top-1 |cos| 0.993. The
  contract between the two systems is the frame, not the weight or the task
  vector. `llm/docs/STORE.md`.
- **Chain contract and the shared write frame.** `model_chain.py` tests the
  residual transport between layers. On the state frame the learned transport
  does not beat the identity (`‖D‖/‖OUT‖ ≈ 0.4–0.7 %`; S/id 0.9–5×), but a frame
  built from the write is shared: a common train-prompt subspace captures
  67–80 % of each held-out layer's write at r=128 (random 8 %), and holding out
  a whole layer still gets 24–53 % (random 8 %). In-sample ≈ held-out, so it is
  not memorisation. `llm/docs/CHAIN.md`.
- **Hidden-stream probe and visited-subspace factor.** `model_hidden.py`
  serves internal streams (last row or first N rows) from a derived prefill
  artifact; validated against transformers at cosine 0.9999997 on
  `N1/A/O/RES/GU/D` (QKV unreachable: in-place ROPE rewrites its Q/K slices).
  `model_visits.py` builds `C = U_inᵀ ΔW U_out` and compares it with a global
  SVD at matched rank. Result (`llm/docs/VISITS.md`): ΔW at L14 is high-rank and
  nearly isotropic in the visited input subspace (r=727 captures 0.506 of WGU
  row energy vs 0.473 for a random subspace), and the visited factor loses to
  global SVD out-of-sample. The prior visited-subspace advantage was measured
  on the weight W with a downstream metric; it does not transfer to the task
  vector ΔW.
- **ΔW rank-1 contract.** `model_threads.py` decomposes the base→instruct
  difference at one stream, gates the exact recompose/empty-set/f16 round-trip,
  and sweeps k. L14 WQKV: full f64 recompose 2.9e-15, full f16 ≠ instruct
  bytes (a gap), 518/1536 threads for 99 %, full layer effect KL(base) 2.4e-5
  and KL(instr) 1.1 %, top-1 unchanged. `llm/docs/DELTAW.md`.
- **Checkpoint interpolation.** `model_merge.py` interpolates two same-shape
  work dirs, builds once, and compares KL/top-k to each parent; the graph hash
  is identical at every alpha. Qwen2.5-1.5B base -> Instruct: alpha 0.25 is
  instruct top-1 but 1/2 on the gate suite; alpha 0.5 is 2/2. Distribution and
  behavior move at different rates. The 16-task suite is non-monotone:
  0.25 -> 10/16, 0.5 -> 7/16, 1.0 -> 8/16, with different pass sets; the
  instruct endpoint is not the best and the 2-task suite's ordering does not
  reproduce. `llm/docs/MERGE.md`.
- **Weight sensitivity sweep.** `model_sensitivity.py` perturbs a scope by
  eps*RMS (head, one layer, all weights), restores from a verified backup, and
  compares KL/top-k against the unperturbed model. On Qwen2.5-1.5B: top-1 is a
  plateau, KL ranges 1.3e-6 (one layer, 0.1 %) to 1.3e-1 (all, 10 %); the
  measurement floor is ~1e-6. `llm/docs/SENSITIVITY.md`.
- **Logit fidelity table.** Qwen2.5 1.5B/3B/7B: top-1 and top-5 1.0 for all;
  fp32-reference worst max-abs 1.6e-2 / 1.2e-2, mean ~1.5e-3, KL ~1e-6. bf16
  reference across all three (7B fp32 does not fit). `model_logits` now
  defaults to fp32; the table and the resolution floor are in
  `llm/docs/FIDELITY.md`.
- **Logit probe.** `model_logits.py` builds a f32-LOGITS prefill artifact,
  warms the decode IPC, and compares the distribution against transformers:
  top-1, top-k overlap, max/mean abs, KL. Qwen2.5-1.5B vs fp32: top-1 1.0,
  top-5 1.0, worst max-abs 1.6e-2, KL 0. Exposed as an MCP tool.
- **Study tools.** `model_graph.py` dumps a canonical, fusion-independent
  layer DAG with shapes, constants, a hash, and a diff. `model_conformance.py`
  compares greedy continuations against transformers on the same weights
  (first-token + early-window + overall gate). Both are MCP tools.
- **Geometry signature.** probe/plan emit a compact shape name
  (`qwen2:3584/28/4/128:i18944:v152064:l28:rope1e6:bias:untied`) and convert
  writes it into the work manifest.
- **Smoke grading.** `llm/grading/*.json` profiles give prompts with hard or
  soft expected substrings. Profiles are selected automatically by a `match`
  block against the work manifest (`auto` is the default; `none` disables,
  a path overrides). Hard misses gate `ok`/exit and return `isError: true`
  over MCP; soft misses are reported in `soft_failures`. The
  1.5B profile marks arithmetic soft (it answers 32, as does HF on the same
  weights); a hard arithmetic profile fails as expected.
- **Plan-driven model pipeline.** `model_probe.py` (read-only probe + plan,
  refusing unknowns), `model_convert.py` (refuses before writing when the plan
  is blocked; explicit `--qk-permute` and `--manifest`; stream size/finite
  checks), `model_build.py` (listings + artifacts + local verify preflight),
  and `model_smoke.py` (determinism, expected substrings, prefill-vs-decode
  agreement). The Q/K layout rule lives once, in `qk_permute_for()`.
- **`longboat_model_mcp.py`**: stdio MCP server for probe/plan/convert/build/
  smoke, with `dry_run`, refusals returned as data, protocol-safe stdout, and
  optional `LONGBOAT_MODEL_RECEIPTS` receipts. It is not the Jotnar gate.
- **Q/K layout depends on source and architecture.** The ROPE kernel here
  pairs adjacent channels. Safetensors (HF) is half-split, so it always needs
  the permute. GGUF is not uniform: llama/mistral export interleaved rows
  (ggml NORM, permuted by the converter), while qwen2 exports half-split
  (ggml NEOX, not permuted). The rule now lives in
  `qk_permute_for(source, arch)`: safetensors → permute, GGUF llama/mistral →
  no permute, GGUF qwen2 → permute. Checked against HF on the same
  dequantized GGUF for both cases (Llama-3.1: raw matches; Qwen2-1.5B: raw is
  half-split and the permuted form matches the kernel).
- **GGUF Q/K were permuted twice for Llama.** The first fix (skip the permute
  for every GGUF) was right for Llama-3.1 and wrong for Qwen2, which is
  half-split. Applying the permute to every GGUF had also been wrong for
  Llama-3.1. Only the arch-aware rule is correct for both.
- Chat encoding added a second BOS when the template already began with one
  (doubled `<|begin_of_text|>`). Llama-3.1 collapsed to EOS on that input.
  The backend now tokenizes without added specials when the text already
  starts with the tokenizer's BOS.
- Longboat names the still-missing mandatory gate after each tool result, so
  "check then verify" is not satisfied by calling check repeatedly.
- Mistral and Llama-2 listings regenerated with the true `rms_norm_eps 1e-5`
  (their earlier artifacts carried the stale 1e-6).

## 3.0.0 — 2026-12-07

### LLM lane (Jotnar-native)

- Qwen2-7B-Instruct as a Jotnar graph: `MATMUL_F16`, `QWEN_ATTN` (flash
  prefill), `QWEN_ATTN_KV` (GQA decode), `KV_STORE/KV_APPEND`, `ADD_BIAS`,
  `QWEN_LAYER` (cooperative fused decode), `RMSNORM`, `ROPE`, `SLICE`,
  `GATHER`, `SWIGLU`, `ARGMAX`.
- CUDA and HIP backends. HIP v2.6 on the RX 7900 XTX: 16/16, 430.4 s,
  25.91 tok/s. CUDA v3.2 on the RTX 3090 Ti: 16/16, 481.7 s, 23.15 tok/s.
- f16-output GEMM, f16 KV, per-shape GEMV, tiled/vectorized attention, and a
  resident service + agent harness.
- `llm/tools/convert_model.py`: sharded safetensors or GGUF to the runtime
  stream layout, including the interleaved-RoPE Q/K transform, the attention
  scale, and merged WQKV/WGU/BQKV.
- `llm/tools/setup_model.py`: detect/download, convert, build, and run.
- `llm/voice/voice_repl.py`: push-to-talk voice REPL. `arecord` (PipeWire
  default source) -> faster-whisper -> the resident Jotnar Qwen2-7B chat
  (EOS stop) -> a spoken-style sanitizer -> Piper -> `paplay` to the USB
  sink. The USB PTT gates the mic in hardware; the loop ends on the release
  silence.
- Model data is kept outside the repository (`~/.cache/jotnar/llm`).

### Validation

- Fresh work dir: 28 layers converted, three CUDA artifacts built, full v9
  suite 16/16 in 441.5 s / 25.11 tok/s (CUDA RTX 3090 Ti), 0.917x the frozen
  CUDA v3.2 wall.
- Clean download (fresh HOME/HF_HOME): 15 GB snapshot -> convert -> build ->
  calc_explain PASS.
- Fresh HIP `--no-per-layer` work dir (RX 7900 XTX): 16/16 in 430.5 s /
  25.76 tok/s, 0.975x the release CUDA wall.

### Core

- Merged onto the current release (CONCAT axis 0, fixed-point scale tags,
  the new payload representation).
- 122 library tests pass.

### Lanes

- The v11 llama.cpp Rust agent remains at `crates/jotnar-agent-rs`.
