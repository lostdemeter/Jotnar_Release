# Handoff — Qwen2-7B geometry-first: stability, rank, and the next experiment

Status: 2026-12-03. This is a self-contained handoff for a fresh session.
Read this first, then `SHAPE_ATLAS.md`, `SHAPE_UNTANGLE.md`, and `STABILITY.md`.

## 1. Objective and priority

- Run Qwen2-7B-Instruct deterministically in Jotnar, geometry-first.
- **Stability first**: outputs must match Hugging Face. The exact T2 path is the
  reference. Compression is admitted only if it passes the same generation gate.
- Determinism and completion-driven operation: a job is complete iff its
  `manifest.json` has `state=done` and `verdict=pass`; the next job starts only
  on that seal. No cron, no GPU-heat polling.
- Speed and memory are goals, but never at the cost of the stability gate.

## 2. What is proven

### Exact T2 path (the faithful baseline)

- 28-layer chain, T2 exact, with RMSNorm, RoPE (half-split corrected), GQA,
  mask, MLP, head.
- p1 "The capital of France is": chain hash `e8fd42b6a45a`, pre-norm rel
  `1.762e-3`, logits `96b387252a62`, rel `2.363e-3`, argmax 5/5.
- p2 "The capital of Japan is": chain `6af4ec454a61`, pre-norm `1.751e-3`,
  logits `4c8cb8870c84`, rel `1.699e-3`, argmax 5/5.
- Greedy generation matches HF f32 **token-for-token for 8 tokens** on four
  prompts (see `STABILITY.md`):
  - p1: `Paris. It is the most populous city`
  - p2: `________.\nTokyo\nOsaka`
  - p3: `Rome. It is also the largest city`
  - p4: `cold. The opposite of fast is slow`
- Set manifest: `/tmp/opencode/jobs/stability/set/manifest.json`
  (`state=done`, `verdict=pass`, `all_match=true`).

### Exact cost

- Layer weights ~6.525B params; T2 exact `s:i8,e:i32,m:i32,z:u8` = 10 B/param
  => ~61 GB layer cache (measured). Embeddings/lm_head excluded.
- Decode: ~62 s/token (61 GB re-read per token; warm cache does not help).
- Prefill: ~70–77 s for 5 tokens.
- 8-token p1 horizon: ~504–524 s.

### u16 `e`-plane experiment (currently active in the tree)

- `CONFIG plane_e 16` in `demos/qwen2-7b/{layer0-t2,head-t2,head-s1}.asm` and in
  `make_kv_lists.py`; `src/codegen/mod.rs` has the dormant `e_u16` loader branch.
- Exact: chain hash still `e8fd42b6a45a`; cache ~53 GB.
- But **slower** on the decode: 64–94 s/token vs 62 s, because 53 GB still
  exceeds the ~49 GB page cache and the u16→int32 widening costs.
- Revert to int32 if you want the fastest exact baseline: remove
  `CONFIG plane_e 16`, set the encoders back to int32, rebuild, re-encode the
  cache (the cache key changes). The hash must remain `e8fd42b6a45a`.

## 3. Shape-first findings (the explanation)

These are real descriptions of the observed data; none of them is a
compression certificate.

- **Common strand**: the top hidden direction carries ~99% of raw energy; the
  idea lives in a quotient of soft rank ~100, ~500–800 directions for 90% energy.
- **Section**: layer edits are ~97% orthogonal to the stream.
- **Funnel**: layers 26–27 collapse the edit rank and the concept discriminant;
  layer 26 MLP intermediate is nearly rank-1 (`r90=1`), layer 27 `r90=56`.
- **Topology**: monodromy probe found 16/84 loop cases with a π Berry phase;
  isolated degeneracies (diabolic points) with `g23` minima; a Z2 signed cover
  certificate (`certificates/qwen-sign-cover-l22/`).
- **Dose type**: ball dose is a bounded readout gauge (≤3.5% relative logit
  change), funnel dose is readout-active (≥15%);
  `certificates/qwen-dose-regime/`.
- **Exact section law**: `certificates/qwen-shape-decompose-l10/`.

## 4. What failed, and why

### Compression attempts

- **Section factorization at r=2048 (B+, ~10 GB bf16)**: 28-layer logits rel
  ~0.45%, argmax correct on p1/p2, but the **8-token generation gate failed**
  (first divergence at tokens 1–5). Manifest
  `/tmp/opencode/jobs/bplus/manifest.json` = fail.
- **Near-full rank r=2500 (~13.8 GB bf16) on a larger held-out corpus**
  (7087 tokens, p1–p4 excluded; 3000-token subspace): **fails at token 0** for
  all four prompts. Manifest `/tmp/opencode/jobs/nearfull/manifest.json` = fail.
- **Layer ablation at r=2048**: every one of the 28 layers, factorized alone,
  flips at least one prompt. Sensitivity is distributed; an "exact a few
  layers" hybrid will not rescue it.
- **u16 exact**: exact but slower; 53 GB still over the page cache.

### The rank system — the lesson

- The activation/section rank is an **energy/variance** count on a corpus. It is
  a statistical description, not a function guarantee.
- The SVD truncation is optimal for average Frobenius energy, not for the top-1
  decision margin. Held-out inputs leave the estimated subspace; the decision
  flips.
- Per-layer ranks do not compose; nonlinearities and residual connections create
  new directions and errors amplify.
- **Do not promote an energy rank to a format decision.** Use exactness or a
  certified function-level error bound (`assert_max_abs` with a source) that is
  provably below the decision margin.
- The exact T2 lane is the faithful model. The conventional bf16 lane (~15 GB)
  is the PyTorch-size stable fallback (a different numeric encoding).

### Ordered vs average — first data point

- `ordered_compare.py`: layer 12, r=1024, SVD (variance-ordered) vs pivoted QR
  (residual-ordered), held-out p1–p4.
- The pivoted QR is **worse** on every Frobenius/logits measure; only p2's
  generation matched. Residual order does not beat the average.
- This tested **residual** order, not **decision/render** order. The fair
  analog of ordered splats is **decision-ordered selection** (below).

## 5. The open experiment (the next session's job)

**Decision-ordered SVD vs variance-ordered SVD at the same rank**, one layer,
held-out p1–p4.

Design:

1. Calibration set: a held-out subset of `/tmp/opencode/bigsec` (p1–p4 already
   excluded). Start with ~512–2048 tokens.
2. Freeze model parameters; keep an input-grad path (e.g. embed weight
   `requires_grad=True`). Register hooks on the layer-12 matrix outputs
   (`q_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`); `retain_grad`.
3. Forward the calibration, take the exact argmax logit at each position, and
   backprop their sum. Collect `g_out` for each matrix.
4. For each matrix, take the SVD `U,S,V` (full or `svd_lowrank`). Score each term
   by its **decision effect**:
   `score_i = S_i * mean_n( |g_out[n]·U_i| * |X[n]·V_i| )`,
   with `X` the matrix input from
   `/tmp/opencode/bigsec/l12_{n1,attn_in,n2,act}.npy` (same rows).
5. Keep the top-r terms by score; reconstruct
   `W_r = (U[:,sel]*S[sel]) @ V[:,sel].T`; install; run p1–p4 (logits + 8-token
   generation vs `/tmp/opencode/hf_greedy_{p}.json`).
6. Compare with the variance-ordered SVD (top-r by S) at the same r; exact
   reference is the unmodified fp16 model (matches HF).
7. Seal a manifest with `verdict=pass/fail`.

If decision-ordering preserves the tokens at a lower rank than variance, the
user's "ordered, not averaged" hypothesis is supported. If it also fails, the
information is genuinely in the discarded directions and exactness is the
answer.

The user explicitly approved this experiment but wants a fresh session to run
it. Do not substitute a different compression without gating it.

## 6. Environment and commands

- Model snapshot:
  `~/.cache/huggingface/hub/models--Qwen--Qwen2-7B-Instruct/snapshots/f2826a00ceef68f0f2b946d945ecc0477ce4450c`
- GPU: RTX 3090 Ti 24 GB; model fp16 ~15 GB. CPU 61 GB RAM.
- **Triton fix** (transformers forward): export
  `CPATH=/home/balrog/.local/pydev/include/python3.12:/home/balrog/.local/pydev/include`,
  `CPLUS_INCLUDE_PATH` same, `TRITON_CACHE_DIR=/tmp/opencode/triton_cache`.
- Exact chain: `python3 bridge/qwen7b-l0-mlp/prompt_queue.py p1 p2`.
- Stability set:
  `python3 bridge/qwen7b-l0-mlp/prepare_stability_prompts.py`,
  `python3 bridge/qwen7b-l0-mlp/hf_greedy_set.py`,
  `python3 bridge/qwen7b-l0-mlp/stability_set.py`.
- 8-token exact generation:
  `python3 bridge/qwen7b-l0-mlp/kv_generate_n.py --prompt p1 --n 8 --hf /tmp/opencode/hf_greedy_p1.json --out /tmp/opencode/kv_horizon_p1.json`.
- Ordered comparison: `python3 bridge/qwen7b-l0-mlp/ordered_compare.py --layer 12 --rank 1024`.
- Near-full artifacts: `/tmp/opencode/bigsec` (internals), `/tmp/opencode/bigfactors` (r=2500).
- B+ artifacts: `/tmp/opencode/factors`.
- Cache: `/tmp/opencode/qwen_cache` (currently ~53 GB, u16; int32 was ~65 GB).
- Certificates: `certificates/qwen-shape-decompose-l10/`,
  `certificates/qwen-sign-cover-l22/`, `certificates/qwen-dose-regime/`.
- Reports: `SHAPE_ATLAS.md`, `SHAPE_UNTANGLE.md`, `STABILITY.md`,
  `NOTES.md`, `FINDINGS.md`.

## 7. Constraints and cautions

- All work is uncommitted in the working tree; nothing pushed.
- Do not change the T2 contract (format, payload, interpreter, emitter, parity)
  without a certified gate and the user's explicit approval.
- Exact lane (`I/U8/Bool/T2`) claims must be parity-gated; acceptance claims need
  a pre-registered bound and a source (`assert_max_abs`).
- The u16 branch in `src/codegen/mod.rs` is exact; the `plane_e 16` config is
  active in the tree. Revert or keep deliberately; document the choice.
- Keep the exact stability set as the reference. Do not delete the manifests or
  certificates.
- The user values data over theory. Run the experiment, report the numbers, and
  let the gate decide.
