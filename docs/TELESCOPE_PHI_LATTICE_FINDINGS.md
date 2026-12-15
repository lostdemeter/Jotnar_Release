# Telescope / φ-Lattice / T2 Model Conversion — Discovery Report

**Date:** 2026-12-04
**Scope:** Read-only filesystem search of `/home/balrog` ("Balrog").
**Changes made:** None. This document is the only artifact written.

---

## 1. TL;DR

The project you remembered as "telescope / kaleidoscope" is the **Telescope model**: a
**Qwen2-0.5B** transformer whose weights were quantized onto the **φ-ladder** ("φ-rungs") with a
full-Hessian φ-GPTQ pass. It is real and still on disk, along with the converter scripts and a
longer lineage of Qwen2→φ work.

The name **"Kaleidoscope" does not appear anywhere** as a project. The only matches are ordinary
dictionary/literature text. "Telescope" is the correct name.

The **GGUF detail appears to be a misrecollection for the φ/T2 converters.** No GGUF-ingesting
φ or T2 converter was found. Every φ/T2 converter in the tree loads HuggingFace `safetensors`
checkpoints and writes a custom `.phi` / `.phifile` / T2-plane format. The GGUF work in the
`jotnar-bridge` repo is a separate llama.cpp serving backend. See §6.2.

The most recent line is **Qwen2-7B-Instruct converted into Jotnar's T2 ("φ-float")
representation** and executed as Jotnar listings. Its weight cache is
**`/tmp/opencode/qwen_cache` — 42 GB on disk** — which is the "40 gigabytes or something" you
remembered. See §5.

---

## 2. Name resolution

| Remembered | Actual |
|---|---|
| "telescope model" | ✅ **Telescope model** — Qwen2-0.5B, φ-rung GPTQ |
| "kaleidoscope or something" | ❌ No such project found |
| "converted gguf files to phi lattice" | ⚠️ φ/T2 conversion exists, but from HF checkpoints — no GGUF input path found |
| "converted Qwen 2 to a Phi lattice" | ✅ Confirmed, multiple generations (0.5B and 7B) |
| "converting models to a T2 model" | ✅ **T2 / Jotnar bridge** — Qwen2-7B weights as T2 planes, run as Jotnar asm |
| "converting a model to Jotnar" | ✅ Same project; T2 is the numeric lane, Jotnar the execution format |
| "40 gigabytes or something" | ✅ `/tmp/opencode/qwen_cache` = 42 GB (41.2 GiB) |

---

## 3. Lineage / timeline

Timestamps are file mtimes. Treat them as approximate: several trees look like restored backups,
and a script's mtime is not necessarily the date the work was done. Conceptually, the φ-rung /
Telescope work is the ancestor that the later Riemann-zero work cites.

| Approx. date | Project | Model | Representation | Entry point |
|---|---|---|---|---|
| Dec 2025 | Qwen2 Clock Compression | Qwen2-7B | φ-structured holographic compression | `clock_compress.py` |
| Jan 2026 | TruthSpace LCM | Qwen2-7B-Instruct | `.phi` (φ-encoded, 1.33× compression) | `convert_qwen2_to_phi.py` |
| May–Jun 2026 | **Telescope / φ-FPU** | **Qwen2-0.5B** | **φ-rung GPTQ weights** | `phi_gptq_full.py`, `phi_convert.py` |
| Jun–Jul 2026 | Riemann-zero φ-AI | Qwen2-7B-Instruct (and 0.5B, GPT-2) | `.phifile` (Riemann-zero multi-lattice) | `step42c_qwen2_7b_final.py` |
| **Dec 2026** | **T2 / Jotnar bridge** | **Qwen2-7B-Instruct** | **T2 φ-float planes + Jotnar asm** | **`chain_layers.py`, `layer0-t2.asm`; cache `/tmp/opencode/qwen_cache` (42 GB)** |

Note: the Telescope work is described in the later Riemann-zero docs as the *earlier* reference
model, so the dependency order is Telescope → Riemann-zero, even though the backup mtimes overlap.
The T2/Jotnar bridge (§5) is the newest effort and is a different target: Jotnar's numeric lane and
asm listings rather than a checkpoint/file format.

---

## 4. Project details

### 4.1 Telescope model (the main find)

**What it is:** Qwen2-0.5B quantized to φ-rungs using φ-GPTQ with a full Hessian and error
compensation. Described as producing coherent language.

**Config** (`phi_config.json`):

```json
{
  "base_model": "Qwen/Qwen2-0.5B",
  "quantization": "φ-rung GPTQ (full Hessian)",
  "baseline_loss": 2.939724922180176,
  "final_loss": 2.962932586669922,
  "layers_quantized": 168,
  "training_time_s": 2086.4084367752075
}
```

**Architecture:** `Qwen2ForCausalLM`, 24 layers, hidden 896, intermediate 4864,
14 attention heads / 2 KV heads, vocab 151936, bf16.

**Locations:**

- `/home/balrog/Documents/BACKUP_misc/termly_test4/phi_replacement/telescope_model/`
- `/home/balrog/Documents/BACKUP_misc/termly_test4/phi_compiler/telescope_model/`
- Plan/context: `/home/balrog/Documents/BACKUP_misc/termly_test4/phi_replacement/PLAN.md`
  (“Replace the telescope model (Qwen2-0.5B, φ-rung quantized from training)”)
- Training corpus artifact:
  `/home/balrog/Documents/BACKUP_misc/termly_test4/riemann_constructive_v2/corpus_data.backup/Telescope.json`

> ⚠️ The two `telescope_model/` directories contain only `config.json`, `phi_config.json`,
> tokenizer files, and generation config. **The weight blobs are not in the backup.**

**Supporting machinery in `.../termly_test4/phi_fpu/`:**

| File | Purpose |
|---|---|
| `phi_gptq.py` | Layer-by-layer φ-rung quantization (`N_RUNGS = 32`, rung value = φ^(−r)) |
| `phi_gptq_full.py` | Full-Hessian φ-GPTQ run |
| `phi_qat_proper.py`, `phi_qat_full.py`, `phi_qat_demo.py` | Quantization-aware-training variants |
| `phi_convert.py` | "φ-spoof" an HF model into φ-encoded IEEE-754 weights |
| `phi_fpu_emulator.py` | 8-bit φ-lane emulator |
| `ARCHITECTURE.md` | φ-FPU spec: 32 lanes × 8-bit φ-values |
| `phi_gptq_full_log.txt`, `phi_gptq_log.txt`, `phi_qat_log.txt` | Run logs |

### 4.2 φ-FPU converter (`phi_convert.py`)

Header: *“φ-spoof any HuggingFace model to IEEE 754 φ-encoded weights.”*

- CLI examples in the docstring: `Qwen/Qwen2-0.5B`, `Qwen/Qwen2-7B`
- Encodes each weight as `sign × φ^(−r) × mantissa_correction`, then packs back into IEEE-754
  bits so the model loads and runs without code changes.
- Input is a HuggingFace model ID/path — **not GGUF**.

### 4.3 TruthSpace LCM — the direct Qwen2 → φ converter

**Path:** `/home/balrog/Documents/BACKUP_misc/truthspace-lcm/`
**Converter:** `experiments/model_reverse_engineering/convert_qwen2_to_phi.py`

Header: *“Convert Qwen2-7B to φ-encoded format … to our φ-encoded .phi format for 1.33x
compression and 1.37x faster loading.”*

- Default model: `Qwen/Qwen2-7B-Instruct`
- Output: `models/qwen2-7b-phi`
- Uses `phi_model_storage.py` (`phi_encode`, `save_phi_tensor`, `SCALE`, `PHI`, `LOG_PHI`)
- Includes discriminant MLP pruning (`keep_ratio=0.8`, importance =
  `‖gate‖ · ‖up‖ · ‖down‖`)
- Sibling files: `phi_lattice_weights.py`, `phi_lattice_aig.py`, `phi_lattice_api_server.py`,
  `phi_quantize_model.py`, `phi_model_storage.py`
- Project overview: `/home/balrog/Documents/BACKUP_misc/truthspace-lcm/README.md`
  (“A geometric theory of neural computation — proven by reverse engineering Qwen2-7B.”)

A duplicate/backup of the tree exists at
`/home/balrog/Documents/OpenCode/.../rlm_springboard` (see next section) and
`/home/balrog/Documents/BACKUP_misc/truthspace-lcm-backup`.

### 4.4 Riemann-zero φ-AI (`.phifile`) — later φ generation

**Path:** `/home/balrog/Documents/OpenCode/rlm_springboard/gpt2_reverse_engineering/`
**Docs:** `RIEMANN_ZERO_CONVERSION.md`, `PHI_AI_CONVERSION.md`, `GPT2_PHI_RUNG_PLAN.md`,
`METHODOLOGY.md`

This line generalizes the Telescope result into a “multi-lattice” representation indexed by the
non-trivial Riemann zeros.

- `analysis/step41_riemann_conversion.py`, `step41b_riemann_conversion_v2.py` — Qwen2-0.5B
  (the Telescope model as reference)
- `analysis/step42_qwen2_7b_convert.py`, `step42b_qwen2_7b_convert_v2.py`,
  `step42c_qwen2_7b_final.py` — Qwen2-7B layer-by-layer to avoid OOM
- `analysis/step43_phi_ai_test.py`, `step44_fixed_point.py` — generation / fixed-point tests
- `phi_rung_pipeline.py` — unified “convert any transformer to φ-rung space”, validated on
  GPT-2 and Qwen2-0.5B
- Output metadata: `/home/balrog/Documents/OpenCode/rlm_springboard/phi_qwen2_7b_riemann/metadata.json`

**Recorded conversion result** (from `metadata.json`):

```json
{
  "model": "Qwen/Qwen2-7B-Instruct",
  "n_zeros": 10,
  "radix": 8,
  "total_params": 7615616512,
  "avg_error": 0.0054224355433960345,
  "file_size": 99003033644,
  "bits_per_param": 104.00001994638251
}
```

- The `.phifile` itself (~93 GB / 99,003,033,644 bytes) is **not present**; only `metadata.json`
  survives.
- `phi_qwen2_7b/` likewise contains tokenizer/config only.
- The 10 zeros used: `14.134725, 21.022040, 25.010858, 30.424876, 32.935062, 37.586178,
  40.918719, 43.327073, 48.005151, 49.773832`.
- Encoding: sign bit + 16-bit log magnitude + 10 radix-8 digits (one per zero).

### 4.5 Qwen2 Clock Compression (adjacent, earlier)

**Path:** `/home/balrog/Documents/BACKUP_misc/update_workbench/holographersworkbench/practical_applications/qwen2_clock_compression/`
**Date:** Dec 2025

φ-structured holographic compression of Qwen2-7B:
`weight = scale × sign × φ^(−k) × (1 + residual)` — “MEDIUM” + “INTERFERENCE”.

Reported: VRAM 14.6 GB → 10.4 GB (−28.7%), quality ~99% (error 4.4×10⁻⁵),
10.67 bits/weight. README lists **“GGUF export for llama.cpp” as an unchecked TODO**.

### 4.6 `llama.cpp-dory` (GGUF tooling — not a φ converter)

**Path:** `/home/balrog/Documents/OpenCode/llama.cpp-dory/`
**HEAD:** detached at `98a74c9`; branch `master`.

A llama.cpp fork with GGUF read/write/split/hash tooling and a Dory model architecture.
I searched it explicitly: **no `phifile`, `phi_lattice`, `phi-rung`, or φ-conversion code.**
This is almost certainly the source of the “GGUF” association, not the φ pipeline.

---

## 5. T2 / Jotnar model conversion (most recent)

**What it is:** Qwen2-7B-Instruct converted into Jotnar's **T2** numeric representation and
executed as Jotnar listings. T2 is the "φ-float": sign + φ-exponent rung + binary mantissa +
zero flag. It is not a separate file format — it is the numeric lane the Jotnar runtime executes.
This is the "convert a model to Jotnar" effort.

**Where it lives:**

- Active tree: `/home/balrog/Documents/OpenCode/jotnar-bridge/`, branch **`qwen7b-bridge`**
  (all work uncommitted; nothing pushed)
- Bridge work: `/home/balrog/Documents/OpenCode/jotnar-bridge/bridge/qwen7b-l0-mlp/`
- Generated listings: `/home/balrog/Documents/OpenCode/jotnar-bridge/demos/qwen2-7b/`
  (`layer0-t2.asm`, `head-t2.asm`, `head-s1.asm`, `kv-decode-t*.asm`,
  `attn-layer-t*.asm`, `prefill-attn-t*.asm`, batched variants)
- Format doc: `.../jotnar-bridge/docs/T2_PHI_FLOAT.md` (also `jotnar_staging/docs/T2_PHI_FLOAT.md`)
- Older working copy: `/home/balrog/Documents/OpenCode/jotnar_staging/bridge/qwen7b-l0-mlp/`
  (snapshot dated Dec 3)
- Certificates: `/home/balrog/Documents/OpenCode/jotnar_staging/certificates/qwen-{shape-decompose-l10,sign-cover-l22,dose-regime}/`

### 5.1 T2 format

```text
v = z ? 0 : s · φ^((e − 32768)/512) · (1 + m / 2^M)
```

Four planes per tensor: `s` int8 (sign), `e` int32 (φ exponent 0..65535), `m` int32 (signed
binary residual), `z` uint8 (zero flag). `M = CONFIG t2 <M>`; the Qwen2 layer-0 listing uses
`CONFIG t2 30` / `bridge_f 30`, the early MLP block used `CONFIG t2 24`.

Runtime arithmetic is integer-only: `MUL` adds φ exponents and multiplies mantissas; `ADD`
aligns and uses a fixed-point bridge. The doc explicitly warns that `bridge_f` is not a precision
knob and is inert for T2.

### 5.2 The "40 gigabytes" artifact

**`/tmp/opencode/qwen_cache` — 42 GB (41.2 GiB, 1,394 `.bin` files).** This is almost certainly
what you remembered.

- Layout: `layer0/` … `layer27/`, plus `head/` and `static/`
- Per tensor: `NAME.{s,e,m,z}.bin` (e.g. `WDOWN.e.bin`, `BQ.m.bin`)
- `head/` alone is ~3.4 GB (`HEAD.e.bin` 1.09 GB, `HEAD.m.bin` 2.18 GB)
- Size history from `PACKED_CACHE.md`:

| form | bytes/param | cache |
|---|---:|---:|
| T2 int32 (reference) | 10 | ~61 GB |
| T2 u16 | 8 | 53 GB |
| T2 u16 + packed `s`/`z` | 6.25 | **42 GB** |

> ⚠️ **The cache is under `/tmp`.** It is ephemeral: a reboot or tmp cleanup deletes the whole
> conversion. Copy it somewhere durable before doing anything else.

Related artifacts also in `/tmp/opencode` (also ephemeral): `bigsec` 29G, `bigfactors` 11G,
`factors` 8.8G, `allsec` 9.3G, `mlp_act` 2.3G, `shape_atlas` + `shape_atlas_fp16` ~1.8G.

### 5.3 Pipeline — HF weights → T2 planes → Jotnar listing

1. **Source:** HF snapshot
   `~/.cache/huggingface/hub/models--Qwen--Qwen2-7B-Instruct/snapshots/f2826a00ceef68f0f2b946d945ecc0477ce4450c`
   (safetensors, fp16). Read via `safetensors.safe_open`.
2. **Encode:** `bridge/qwen7b-l0-mlp/chain_layers.py` (and `all_layer_capture.py`) convert each
   tensor into the four T2 planes and write them under `/tmp/opencode/qwen_cache/layerN/`.
   The encoder is `enc_to()` in `chain_layers.py`; `chain_layers.py` also holds the exact chain
   driver.
3. **Listing:** `make_qwen_layer_listing.py` emits `demos/qwen2-7b/layer0-t2.asm` — 28-head GQA,
   RoPE, causal mask, SwiGLU MLP, `CONFIG t2 30`. `make_kv_lists.py` emits the KV/prefill
   variants; `make_sentence_listing.py` the full-sentence graph.
4. **Execute:** the Jotnar runtime reads the listing plus plane files and writes
   `out_*.{s,e,m,z}.bin` (batch variants also generate per-batch bias caches).
5. **Gate:** `chain_job.py`, `kv_generate_n.py`, `stability_set.py`, `prompt_queue.py` compare
   against HF f32 and seal `manifest.json` files (`state=done`, `verdict=pass`).
6. **Pack:** `pack_cache_sz.py` bit-packs `s`/`z` in place (lossless) to reach 42 GB.

### 5.4 Proven results (exact T2 lane)

The 28-layer exact T2 chain matches Hugging Face f32 **token-for-token** on four prompts
(8 greedy tokens each):

| Prompt | Exact T2 = HF f32 |
|---|---|
| "The capital of France is" | `Paris. It is the most populous city` |
| "The capital of Japan is" | `________.\nTokyo\nOsaka` |
| "The capital of Italy is" | `Rome. It is also the largest city` |
| "The opposite of hot is" | `cold. The opposite of fast is slow` |

- p1 chain hash `e8fd42b6a45a`, logits `96b387252a62`, pre-norm rel `1.762e-3`, logits rel
  `2.363e-3`, argmax 5/5
- p2 chain hash `6af4ec454a61`, logits `4c8cb8870c84`, rel `1.699e-3`, argmax 5/5
- Sealed set: `/tmp/opencode/jobs/stability/set/manifest.json`
  (`state=done`, `verdict=pass`, `all_match=true`)
- Cost: ~6.525B layer params × 10 B/param ≈ 61 GB (int32), ~62 s/token decode,
  prefill 5 tokens ~70–77 s, 8-token horizon ~504–524 s
- The packed 42 GB cache is exact but **slower** (70–168 s/token); it is a memory win, not a
  latency win

### 5.5 What failed (so the next session does not repeat it)

Every lossy attempt fails the same generation gate; the exact variants are shown for comparison:

| Attempt | Size | Result |
|---|---|---|
| Section factorization, all layers, r=2048 (B+) | ~10 GB bf16 | fail; first divergence tokens 1–5 |
| Near-full r=2500 on larger corpus | ~13.8 GB bf16 | fail at token 0, all four |
| Every layer factorized alone, r=2048 | one layer | each flips ≥1 prompt |
| u16 exact `e`-plane | ~53 GB | exact but slower |
| Residual-ordered pivoted QR, l12 r=1024 | one layer | worse than SVD |
| Decision-ordered (abs / signed), l12 r=1024 | one layer | 0/4 and 1/4; not better than variance |

Lesson recorded in the project: an energy/activation rank is not a function guarantee; only
exactness or a certified bound below the decision margin is admissible. The exact T2 lane is the
faithful model; the ~15 GB bf16 lane is a different numeric encoding, not a T2 compression.

### 5.6 Relationship to the earlier φ work and to GGUF

- This is the **same basic idea** as Telescope/`.phi`/`.phifile` — rewrite a model's weights into
  a φ-based representation — but the target is now Jotnar's T2 lane and Jotnar asm listings, not
  a HuggingFace-loadable checkpoint or a standalone file format.
- The same `jotnar-bridge` repo also has a **llama.cpp GGUF backend**: commit
  `ad14eef agent-rs: llama.cpp GGUF backend (CUDA 7B Q5 on 3090 Ti)`, and the agent bundle ships
  `qwen2-7b-instruct-q5_k_m.gguf`. That is a serving/bench path, separate from the T2 conversion,
  which reads HF safetensors. This is the most likely origin of the "GGUF" memory.

### 5.7 Cautions

- Branch `qwen7b-bridge`, **all work uncommitted**; `git status` shows modified
  `agent/deploy_ssh.sh` and untracked `bridge/`, `demos/qwen2-7b/`, `dist/`, etc.
- The 42 GB cache and the manifests are in `/tmp` — copy them if they matter.
- Do not change the T2 contract (format, payload, interpreter, emitter, parity) without a
  certified gate and explicit approval (stated in `HANDOFF.md`).

---

## 6. Corrections and caveats

### 6.1 "Kaleidoscope"

No project, directory, repo, or document by that name exists under `/home/balrog`. All hits were
literature/dictionary data (`reslm/gutenberg_cache`, `futhark_language/ga_rules.json`,
`phase_coherence/tokens/logic_patterns.json`). The name to use is **Telescope**.

### 6.2 GGUF

No GGUF→φ/T2 converter was found. Evidence:

- `phi_convert.py`, `convert_qwen2_to_phi.py`, and `step42c_qwen2_7b_final.py` all call
  `transformers.AutoModelForCausalLM.from_pretrained(...)` on HF checkpoints.
- The T2 encoder (`chain_layers.py`) reads the HF snapshot with `safetensors.safe_open`; it never
  opens a GGUF.
- A case-insensitive search for `gguf` across `termly_test4`, `truthspace-lcm`, and
  `rlm_springboard` Python sources returned **zero** conversion-path hits.

**Where the GGUF memory most likely comes from:** the `jotnar-bridge` repo carries a *separate*
llama.cpp GGUF backend.

- Git log: `ad14eef agent-rs: llama.cpp GGUF backend (CUDA 7B Q5 on 3090 Ti)`
- `agent/DEPENDENCY_AUDIT.md` proposes llama.cpp-rs + GGUF for the Rust agent
- `agent/install_rust.sh`, `agent/make_bundle.sh`, and `REQUIREMENTS_V11.md` use
  `qwen2-7b-instruct-q5_k_m.gguf` as the default inference model
- The file is present at
  `/home/balrog/models/qwen2-7b-instruct-q5_k_m.gguf` (5,444,828,960 bytes)

So **GGUF = the serving/bench lane; T2/φ = the weight-conversion research lane.** They coexist in
`jotnar-bridge` but do not share a converter. `llama.cpp-dory` is unrelated stock GGUF tooling.

### 6.3 Missing weight blobs

The surviving directories are config/tokenizer/metadata only:

- `telescope_model/` — no weights
- `phi_qwen2_7b/` — no weights
- `phi_qwen2_7b_riemann/` — no `.phifile` (93 GB)

**Exception:** the T2 cache *does* exist, but only at `/tmp/opencode/qwen_cache` (42 GB) and is
therefore volatile. Copy it out if it matters.

If the missing artifacts are needed, look for external drives / `todisk/` / `aibackup/` or the
original `/home/thorin` machine (see next point).

### 6.4 Hard-coded `/home/thorin` paths

The scripts were written on a machine/user named **`thorin`** and later moved to `balrog`.
They will not run as-is. Examples:

- `phi_genesis.py`: `/home/thorin/termly_test4/phi_compiler/telescope_model`
- `step42c_qwen2_7b_final.py`: `OUT = "/home/thorin/Documents/OpenCode/rlm_springboard/phi_qwen2_7b_riemann"`
- `analysis/step6_rung_comparison.py`, `step27_qwen2_component.py`:
  `/home/thorin/termly_test4/phi_replacement/telescope_model`

A developer re-running anything must rewrite these to `/home/balrog/...` (and note that
`termly_test4` now lives under `Documents/BACKUP_misc/`).

---

## 7. Suggested next steps for the next session

1. **Confirm the target artifact.** The three candidates are the Telescope *model* (0.5B φ-rung),
   the φ *converters* (Qwen2-7B → `.phi` / `.phifile`), or the T2/Jotnar bridge (Qwen2-7B →
   Jotnar asm + T2 planes, §5).
2. **Locate weights.** Search `todisk/`, `aibackup/`, external media, and any `/home/thorin`
   backups for `.safetensors`, `.phi`, and `.phifile` blobs.
3. **Pick the canonical converter.** Likely candidates, in increasing modernity:
   `phi_fpu/phi_convert.py` → `truthspace-lcm/.../convert_qwen2_to_phi.py` →
   `rlm_springboard/.../step42c_qwen2_7b_final.py`.
4. **Retarget paths** from `/home/thorin` to `/home/balrog` before running anything.
5. **Re-check the GGUF claim** against non-backed-up history: shell history, Git remotes,
   `/home/balrog/.bash_history`, and any archived repos under
   `/home/balrog/Documents/OpenCode/rote_backup/github-backup/lostdemeter/`.
6. If relevant, note the repo trail:
   `lostdemeter/phi_lattice`, `lostdemeter/phi_core`, `lostdemeter/riemann_structures`,
   `lostdemeter/phi_geist`, `lostdemeter/phi_bbp` under
   `/home/balrog/Documents/OpenCode/rote_backup/github-backup/`.

### If the target is the T2 / Jotnar work

1. **Preserve the cache first.** Copy `/tmp/opencode/qwen_cache` (42 GB) and
   `/tmp/opencode/jobs/` somewhere durable.
2. **Read, in order:** `bridge/qwen7b-l0-mlp/HANDOFF.md`, `STABILITY.md`, `PACKED_CACHE.md`,
   `PROJECT_REVIEW_AND_PLAN.md`, `FINDINGS.md`, `docs/T2_PHI_FLOAT.md`.
3. **Use the active tree** `jotnar-bridge` on branch `qwen7b-bridge`, not the older
   `jotnar_staging/bridge` snapshot.
4. **Do not treat T2 as a compression.** The exact lane matches HF; the compressed lane fails
   the generation gate. Re-run the gate before claiming any smaller representation.
5. **Expect the repo to be dirty.** All T2 work is uncommitted; check `git status` before
   building on it.

---

## 8. Appendix — searches used

```bash
# names
find /home/balrog -maxdepth 6 -type d \
  \( -iname '*telescope*' -o -iname '*kaleido*' -o -iname '*gguf*' \
     -o -iname '*lattice*' -o -iname '*phi*' \) \
  -not -path '*/.cache/*' -not -path '*/.rustup/*' -not -path '*/node_modules/*'

# φ conversion entry points
find /home/balrog/Documents -type f \
  \( -iname '*phi*convert*' -o -iname '*convert*phi*' -o -iname '*phi*lattice*' \)

# content
rg -i 'telescope|gguf|phifile|phi_lattice|phi-rung' <project dirs>

# T2 / Jotnar conversion + the 40 GB cache
find /home/balrog -xdev -type f -size +15G -not -path '*/.cache/*' \
  -not -path '*/.rustup/*' -not -path '*/site-packages/*'
du -sh /tmp/opencode/* 2>/dev/null | sort -h
rg -n 'qwen_cache' /home/balrog/Documents/OpenCode/jotnar-bridge --include='*.py'
find /home/balrog/Documents/OpenCode/jotnar-bridge -maxdepth 4 -iname '*t2*'
```

### Key files to open first

| Purpose | File |
|---|---|
| Telescope provenance | `.../termly_test4/phi_replacement/PLAN.md` |
| Telescope config | `.../termly_test4/phi_replacement/telescope_model/phi_config.json` |
| φ-rung quantization | `.../termly_test4/phi_fpu/phi_gptq.py` |
| HF → φ-encoded IEEE-754 | `.../termly_test4/phi_fpu/phi_convert.py` |
| Qwen2-7B → `.phi` | `.../truthspace-lcm/experiments/model_reverse_engineering/convert_qwen2_to_phi.py` |
| Qwen2-7B → `.phifile` | `.../rlm_springboard/gpt2_reverse_engineering/analysis/step42c_qwen2_7b_final.py` |
| Riemann-zero write-up | `.../rlm_springboard/gpt2_reverse_engineering/RIEMANN_ZERO_CONVERSION.md` |
| Conversion metadata | `.../rlm_springboard/phi_qwen2_7b_riemann/metadata.json` |
| T2 format spec | `.../jotnar-bridge/docs/T2_PHI_FLOAT.md` |
| T2 project handoff | `.../jotnar-bridge/bridge/qwen7b-l0-mlp/HANDOFF.md` |
| T2 encode/driver | `.../jotnar-bridge/bridge/qwen7b-l0-mlp/chain_layers.py` |
| T2 listing generator | `.../jotnar-bridge/bridge/qwen7b-l0-mlp/make_qwen_layer_listing.py` |
| T2 listing | `.../jotnar-bridge/demos/qwen2-7b/layer0-t2.asm` |
| T2 cache (42 GB, volatile) | `/tmp/opencode/qwen_cache/` |
| T2 stability evidence | `.../jotnar-bridge/bridge/qwen7b-l0-mlp/STABILITY.md`, `PACKED_CACHE.md` |
