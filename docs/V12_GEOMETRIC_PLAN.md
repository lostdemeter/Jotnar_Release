# v12 — Geometric-first Qwen2 model plan

Status: 2026-12-05. Baseline for the agent is `qwen7b-agent-v11.5.1`. The
canonical runtime is this `jotnar-bridge` checkout; it already contains the T2
interpreter/non-FPU lowerings for `ROTARY`, `RMSNORM`, `ARGMAX`, and the
compiled geometric chain. See `docs/V12_CORRECTNESS_BASELINE.md` for the 7B
p1 baseline.
The storage/transport work is in
`/home/balrog/Documents/OpenCode/jotnar_staging` on `surface/v3-preview`
(`c043698`, `docs/T2_HANDOFF.md`, `docs/T2_COMPACT_FORMAT.md`).

This is a plan, not a certificate. No model-level claim is being made yet.

## 1. Goal

One command converts a GGUF or safetensors model into a geometric model, and
one runtime executes it without Python:

```
jotnar-model convert <model.gguf|model.safetensors> \
  --profile qwen2 --out model.t2z --emit-listing model.asm

jotnar-run model.t2z --prompt ... --max-tokens ...
```

- **Storage is geometric**: T2Z1 is the model source of truth, not a
  materialized 45 GB cache.
- **The forward graph is a Jotnar listing**: the listing is the inference
  definition, not host glue.
- **Numeric lane is declared**: T2-native where the op has a T2 lowering; F
  is an agreement lane. Tokenizer and sampling are host/runtime tools.
- **Acceptance is measured**: token parity and logit bounds against
  llama.cpp, with the bounds chosen before the run.

## 2. What already exists

| piece | status |
|---|---|
| T2Z1 container | T 9.39 GB (L2), S 10.11 GB (source-exact), GGUF repack 5.445 GB; includes graph blobs/profile/listings |
| GGUF→T2 | 45 GB cache; max round-trip error 2.135e-7; Qwen2 profile |
| Token parity | 4/4 prompts, 32/32 tokens vs llama.cpp f32-KV |
| MCP tooling | `numeric_model` separates opcode presence from lowering gaps; `opcode_audit` |
| T2 interpreter | `ROPE`, `ROTARY`, `RMSNORM`, `ARGMAX` lowered and tested |
| F codegen | ROPE/ROTARY/RMSNORM/ARGMAX exist in C/CUDA/HIP codegen; GPU capability is unwitnessed |
| Runtime integration | **missing**: the chain uses a materialized cache directory |
| Performance | **~100 s/token** in the current chain; not optimized |

## 3. The two speed paths

The 7B weights decide this:

| representation | 7B footprint | fits 24 GB |
|---|---:|---|
| F32 | ~28 GB | no |
| F16 | ~14 GB | tight |
| T2 (M=30) | 9.39 GB | yes |
| Q5_K_M | 5.4 GB | yes |

**Path A — T2-native compute.**
Add T2 lowerings for the remaining model ops in the non-FPU emitter and GPU
backend (Vulkan first; CUDA/HIP T2 is a larger port). The model stays T2 end
to end. Strongest geometric claim, most core work.

**Path B — T2 storage + F compute.**
Read T2Z1, decode weights per layer/tile to F16/F32 at the boundary, and use
the existing F C/CUDA/HIP kernels. Storage stays geometric; the compute lane
is F/agreement. Fastest integration and likely the fastest first result, but
the 7B must stream weights or use F16.

Recommendation: build the runtime and listing against a **small Qwen2 model**
first, benchmark A and B on one block, then choose the 7B lane. Do not commit
to a T2 GPU kernel before that measurement.

## 4. Remaining lowerings

### T2 non-FPU emitter

`nf_t2_*` helpers already include fixed-point conversion, `isqrt`, mul/add/div,
LayerNorm, softmax, GELU, and SILU. Add:

- `nf_t2_rmsnorm_row` — same reduction as LayerNorm without mean subtraction.
- `nf_t2_rotary_row` — use the baked `NF_RCS/NF_RSS` tables (cos/sin T triples)
  with the T2 mantissa; no new trig in the runtime.
- `nf_t2_argmax` — compare `(class, e, m)`; ties first.
- `nf_t2_rope` — only if the runtime uses ROPE rather than ROTARY; Qwen2 uses
  ROTARY.

Then widen `T2_NONFPU` and add op-level C tests.

### GPU

- **F CUDA/HIP**: the codegen already has ROPE/ROTARY/RMSNORM/ARGMAX/TSHIFT;
  witness them in the capability table and add target tests.
- **T2 Vulkan**: currently only ADD/SUB/MUL/SQUARE/MATMUL. Either add T2
  RMSNORM/Rotary/Argmax kernels, or use Path B (decode to F16/F32 and use the
  F kernels).

### Capability gate

Every added lowering must flip the MCP card to `t2=true` (and the target
witness) only when the lowering test passes. The `opcode_audit` output is the
source of truth for the plan.

## 5. Runtime integration

The handoff’s main gap is a reader, not a container:

1. **T2Z1 reader** — parse header/footer, graph blobs, per-tensor dictionaries
   and index streams; verify hashes.
2. **Layer materialization** — decode one tensor or block on demand; mmap the
   container; never require the 45 GB cache.
3. **Listing binding** — load the embedded `model.jotnar`/profile/listing;
   bind weight streams, token IDs, positions, and KV state.
4. **KV cache** — fixed context first; f32 KV for parity. The handoff shows
   f16 KV flips near-ties on p2/p3; declare f32 KV in the acceptance lane.
5. **Tokenizer/chat template** — host/runtime tool. Prefer a Rust tokenizer or
   the llama.cpp tokenizer over Python; keep it out of the geometric claim.
6. **Sampling** — outside the listing initially (greedy argmax in the runtime
   or a host tool).

## 6. Generic converter

The container work is Qwen2-specific; v12 should keep it data-driven:

- **Inputs:** GGUF metadata + Q2–Q8 dequant; safetensors F16/BF16/F32.
- **Profile:** tensor-name map, transforms (Qwen2: q/k/v/o, gate/up/down,
  norms, embeddings, head; RoPE base), all in a manifest.
- **Outputs:** T2Z1 + manifest + listing + tokenizer/chat metadata.
- **Checks:** source exactness (S), T2 round-trip, per-tensor hashes, listing
  assembly, resolved layouts.
- **Architecture order:** Qwen2 first; Llama/Mistral only after the runtime
  path is stable.

Keep the converter as offline host tooling. Rust is preferred for the final
tool; the Python codec can remain a validation oracle until the T2Z1 reader is
independent.

## 7. Milestones and gates

| milestone | work | gate |
|---|---|---|
| **M0 — tooling** | DONE: MCP presence/lowering split; `opcode_audit`; T2 interpreter lowerings | `numeric_model` cannot call present opcodes absent; T2 end-to-end tests pass |
| **M1 — lowerings** | T2 non-FPU RMSNorm/Rotary/Argmax; F GPU witnesses; benchmark Path A vs B on one block | op-level agreement bounds; capability card flips only on passing tests |
| **M2 — reader** | DONE: T2Z1 reader + hash check + layer decode; all 28 layers + head materialized from the container | `info`/`verify` pass; 1,357 weight/static files byte-exact; direct p1 8/8 |
| **M3 — tiny model** | Qwen2-0.5B T2Z1 + listing + KV + tokenizer; run 4 prompts | logits agreement; token parity vs llama.cpp on f32 KV |
| **M4 — 7B** | Qwen2-7B T2Z1; choose A/B; run the same prompts | **direct 4/4 prompts, 32/32 tokens vs HF f32**; walls 795.63/741.94/754.80/751.92 s; llama.cpp is a separate model lane |
| **M5 — speed** | fuse norm/RoPE/attention; KV; profile per op | target set after M3: candidate ≥40 tok/s on 3090 Ti, ≥30 on 7900 XTX, or within 2× llama.cpp Q5 |
| **M6 — generic** | converter profile + GGUF/safetensors adapters; freeze v12 | convert a second Qwen2 variant; sealed acceptance certificate |

## 8. Acceptance contract

- **Weight lane:** T2 planes and S source decode byte/bit-exact per the handoff;
  T2Z1 hashes verify.
- **Op lane:** T2 interpreter/non-FPU/GPU tests; agreement bounds for
  RMSNorm/Rotary because sin/cos and rsqrt are table/approximation paths.
- **Model lane:** greedy-token parity vs HF f32 full-forward for the
  HF-derived T2Z1 container; llama.cpp parity only when the container is
  built from the same GGUF model. The HF and Q5_K_M materializations are not
  numerically equivalent (p4 is a high-confidence divergence). Logits
  corr/max/mean and near-tie analysis are reported separately.
- **T2 lane:** exact only for integer planes and data movement; never claim
  end-to-end exactness for the transcendentals or the GGUF→T2 dequant.
- **No inherited verdicts:** certify the composition, not the child ops.

## 9. Artifact durability

The handoff artifacts are under `/tmp` and volatile:

- Copy the three `.t2z` files (9.39/10.11/5.445 GB).
- Copy the 42 GiB T2 cache and 45 GB GGUF→T2 cache **only if** the converter
  verification lane needs them; the runtime should not.
- Copy `gguf_embed_f32.npy`, `prompts_gguf/`, llama.cpp references, and the
  chain binaries.
- Decide whether the untracked `bridge/`, `certificates/qwen-*`, and
  `demos/qwen2-7b/` belong in the handoff repo.

## 10. Open decisions

1. **GPU lane:** T2-native Vulkan first, or Path B (T2 storage + F16/F32
   compute) for the first 7B run? Recommendation: benchmark both on 0.5B.
2. **Speed target:** 40 tok/s is the llama.cpp gate; is v12 required to match
   it, or is “correct first, then optimize” acceptable? Set the M5 gate now.
3. **Tokenizer:** Rust tokenizer vs llama.cpp tokenizer vs pre-exported vocab.
4. **KV precision:** f32 KV for parity; f16 is faster but near-tie flips.
5. **Durable store:** where the T2Z1 files and optional caches live.
