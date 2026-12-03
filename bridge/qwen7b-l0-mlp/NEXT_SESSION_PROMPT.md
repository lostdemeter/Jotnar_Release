# Next-session prompt

You are continuing a geometry-first Qwen2-7B project in
`/home/balrog/Documents/OpenCode/jotnar_staging`.

Read first, in this order:

1. `bridge/qwen7b-l0-mlp/HANDOFF.md`
2. `bridge/qwen7b-l0-mlp/STABILITY.md`
3. `bridge/qwen7b-l0-mlp/SHAPE_UNTANGLE.md` (especially sections 8–17)
4. `bridge/qwen7b-l0-mlp/SHAPE_ATLAS.md`

## Standing goal

Stability and fidelity to Hugging Face, deterministic and geometry-first.
Completion is a sealed manifest: `state=done` and `verdict=pass`; the next job
starts only on that seal. No cron, no GPU-heat polling.

The exact T2 path is the faithful baseline and matches HF f32 token-for-token
over 8 tokens on four prompts. Every compression attempt so far has failed the
generation gate. The activation/section rank is a **description** of the visited
data, not a certificate for the function.

## The user's hypothesis to test

The rank truncation is an **average** (variance/Frobenius, corpus-wide), but the
model's computation is **ordered** (causal positions, layer composition,
decision margin). The splatting analogy: order by depth/occlusion, not by
average mass.

The first ordered test (pivoted QR vs SVD) was negative, but it tested
**residual** order, not **decision** order.

## Your job

Run the **decision-ordered SVD** experiment on layer 12 at r=1024 first
(design in `HANDOFF.md` §5):

1. Calibration from `/tmp/opencode/bigsec` (p1–p4 are already excluded),
   ~512–2048 tokens.
2. Freeze the model; keep an input-grad path; hook the layer-12 matrix outputs
   (`q/o/gate/up/down`), `retain_grad`.
3. Forward the calibration, take the exact argmax logit at each position,
   backprop their sum; collect `g_out` per matrix.
4. For each matrix, score SVD terms by
   `S_i * mean_n( |g_out[n]·U_i| * |X[n]·V_i| )`,
   with `X` from `/tmp/opencode/bigsec/l12_{n1,attn_in,n2,act}.npy`.
5. Keep top-r terms, reconstruct `W_r`, install, and run p1–p4: logits and
   8-token generation vs `/tmp/opencode/hf_greedy_{p}.json`.
6. Compare with the variance-ordered SVD at the same rank; the exact reference
   is the unmodified fp16 model (it matches HF).
7. Seal a `verdict=pass/fail` manifest.

## Constraints

- Do not change the T2 contract or the exact baseline without the user's
  explicit approval and a certified gate.
- Do not claim a compression from an energy rank. Only the generation gate
  decides.
- The `CONFIG plane_e 16` u16 path is currently active and exact but slower on
  decode; note it. Revert to int32 for the fastest exact baseline if needed
  (see `HANDOFF.md` §2).
- Environment: export
  `CPATH=/home/balrog/.local/pydev/include/python3.12:/home/balrog/.local/pydev/include`,
  `CPLUS_INCLUDE_PATH` the same, and
  `TRITON_CACHE_DIR=/tmp/opencode/triton_cache` before transformers forwards.
- All work is uncommitted; keep the manifests and certificates.
- Report the data, not a theory. If decision-ordering also fails, say so and
  recommend the conventional bf16 lane (~15 GB, PyTorch size) or exact batching
  (lower time, not lower memory).

Start by reading the handoff and confirming the current state, then run the
experiment.
