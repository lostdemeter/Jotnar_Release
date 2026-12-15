# T2 / GGUF Model Container — Handoff

**Date:** 2026-12-05
**Repo:** `/home/balrog/Documents/OpenCode/jotnar_staging`
**Branch:** `surface/v3-preview`
**Status:** feature-complete for the storage/transport goal; all artifacts currently live under `/tmp` and need to be copied somewhere durable.

> **Scope note:** this is project documentation. It is not a Jotnar listing,
> numeric claim, or certificate. Results below are measured or byte-checked,
> not certified.

---

## 1. What was built

A lossless, compact, Jotnar-native storage format for model weights, plus the
input adapters and inspection tooling:

1. **T codec** — the exact T2 planes from the existing gated cache, compressed
   losslessly with a per-tensor `(s,e,m,z)` dictionary and an optional rANS
   index stream.
2. **S codec** — the exact HF safetensors weights, compressed losslessly the
   same way, with the Qwen2 transform profile embedded so the T2 streams can
   be regenerated.
3. **GGUF repack** — a structured lossless repack of a GGUF file: prefix, each
   tensor block, and tail, plus a parsed manifest and dequant profile.
4. **GGUF→T2 dequant** — Q5_K/Q6_K/F32 blocks expanded to T2 planes using the
   llama.cpp `gguf` reference dequantizer, with the Qwen2 profile applied.
5. **Inspection tool** — headers, tensor tables, entropies, φ-rung histograms,
   residuals, GGUF quant/stream maps, and JSON reports.

The main design result: the 42 GiB T2 cache holds about **10.9 bits/param** of
information but was stored at **50 bits/param**. Recoding the joint symbol
`(s,e,m,z)` per tensor, then entropy-coding the index stream, removes that
overhead without changing the arithmetic.

---

## 2. Where everything lives

### Repo files

| Path | Purpose |
|---|---|
| `docs/T2_COMPACT_FORMAT.md` | full encoding spec, measurements, CLI, checks |
| `docs/T2_HANDOFF.md` | this handoff |
| `docs/TELESCOPE_PHI_LATTICE_FINDINGS.md` | earlier discovery report (Telescope/φ/T2 lineage) |
| `scripts/t2z/t2z.py` | pack / verify / derive / dequant / inspect / census |
| `scripts/t2z/rans.c` | static rANS helper for L2 index streams |
| `scripts/t2z/ref/llama_greedy.c` | llama.cpp greedy reference harness (f32 KV) |
| `scripts/t2z/ref/README.md` | harness build/run notes |

### Commits

```
0a721a5  t2z: record GGUF->T2 token parity and add llama.cpp reference harness
e1e0dbe  docs: correct GGUF container size after n_bytes metadata
0dae0d4  t2z: add GGUF->T2 dequant path and inspect tool
9945050  t2z: add lossless GGUF repack codec
b2db2a3  t2z: add rANS entropy codec for L2 index streams
741e40a  t2z: lossless T2 model container with source codec
4254003  docs: record telescope/phi lineage and T2/Jotnar findings
```

### External inputs and artifacts

| Path | What it is |
|---|---|
| `~/.cache/huggingface/hub/models--Qwen--Qwen2-7B-Instruct/snapshots/f2826a00ceef68f0f2b946d945ecc0477ce4450c` | HF bf16 safetensors source |
| `/home/balrog/models/qwen2-7b-instruct-q5_k_m.gguf` | GGUF Q5_K_M source |
| `/tmp/opencode/qwen_cache` | existing HF T2 cache, 42 GiB / 44.2 GB, 7,071,913,497 params |
| `/tmp/opencode/qwen_cache_gguf` | GGUF→T2 cache, 45 GB, 339 streams |
| `/tmp/opencode/t2z/qwen2-7b.l2.t2z` | T codec L2, 9.39 GB |
| `/tmp/opencode/t2z/qwen2-7b.source.l2.t2z` | S codec L2, 10.11 GB |
| `/tmp/opencode/t2z/qwen2-7b.q5km.t2z` | GGUF repack, 5.445 GB |
| `/tmp/opencode/gguf_embed_f32.npy` | GGUF token embeddings as f32 (2.18 GB) |
| `/tmp/opencode/prompts_gguf/` | GGUF prompt embeddings for p1–p4 |
| `/tmp/opencode/llama_greedy_*.json/.txt` | llama.cpp greedy references |
| `/tmp/opencode/kv_generate_n_gguf.py` | modified Jotnar chain for GGUF parity |
| `/home/balrog/Documents/OpenCode/jotnar-bridge/bridge/qwen7b-l0-mlp/` | original chain scripts and binaries |
| `/home/balrog/Documents/OpenCode/llama.cpp-dory/` | llama.cpp headers, libs, `gguf-py` |

> `/tmp` is volatile. Copy the artifacts you care about before a reboot.

---

## 3. Results

### 3.1 Codec sizes

| Artifact | Params | Size | Bits/param | What is verified |
|---|---:|---:|---:|---|
| `qwen2-7b.l1.t2z` (T L1) | 7.07B | 11.49 GB | 13.004 | decoded T2 planes byte-identical |
| `qwen2-7b.l2.t2z` (T L2) | 7.07B | **9.39 GB** | **10.627** | decoded T2 planes byte-identical |
| `qwen2-7b.source.t2z` (S L1) | 7.62B | 12.37 GB | 12.997 | HF bf16 source exact |
| `qwen2-7b.source.l2.t2z` (S L2) | 7.62B | **10.11 GB** | **10.620** | HF bf16 source exact; T2 derivation ALL EXACT |
| `qwen2-7b.q5km.t2z` (GGUF) | 7.62B | **5.445 GB** | **5.720** | exact GGUF reconstruction |
| `/tmp/opencode/qwen_cache_gguf` (GGUF→T2) | 7.62B | 45 GB | ~47.3 | max T2 round-trip error 2.135e-7 |

The T codec excludes `embed_tokens`; the S and GGUF artifacts include it.

### 3.2 Exactness chain

- **T codec:** `verify --model /tmp/opencode/qwen_cache` passes; 338/338
  tensors decode byte-identically to the gated cache.
- **S codec:** `verify --hf <snapshot>` passes; 339/339 tensors match the HF
  bf16 bits.
- **S→T derivation:** `derive --layer all` reads the S container, applies the
  Qwen2 profile, encodes T2, and compares all four planes to the gated cache.
  Result: `ALL EXACT` (338/338 streams).
- **GGUF repack:** `verify --gguf <file>` reconstructs the byte stream and
  matches the original sha256.
- **GGUF→T2:** max absolute T2 round-trip error **2.135e-7**. GGUF-vs-HF
  relative L2 is 2–4% (Q5_K/Q6_K quantization noise), norms exact.

### 3.3 Token parity (GGUF→T2 vs llama.cpp)

Four 5-token prompts, 8 greedy tokens, exact token IDs. Reference:
`scripts/t2z/ref/llama_greedy.c`, CPU-only, greedy, no flash attention,
**f32 KV cache**.

| Prompt | T2 / llama.cpp f32-KV tokens | Match |
|---|---|---|
| p1 "The capital of France is" | `12095 13 1084 374 279 1429 94451 3283` | 8/8 |
| p2 "The capital of Japan is" | `32671 624 32 13 26194 198 33 13` | 8/8 |
| p3 "The capital of Italy is" | `21718 13 1084 374 279 7772 3283 304` | 8/8 |
| p4 "The opposite of hot is" | `9255 13 220 50404 57218 54623 43268 99659` | 8/8 |

**4/4 prompts, 32/32 tokens exact.**

The default llama.cpp reference uses f16 KV. Against it, p1 and p4 still match,
but p2 and p3 flip at near-ties:

```
p2 step 1:  T2 624:20.389 vs 563:20.371   (Δ0.017)
            f16 563:20.453 vs 624:20.279  (Δ0.174)
            f32 624 (T2)

p3 step 4:  T2 279:17.806 vs 1083:17.787  (Δ0.019)
            f16 1083:17.810 vs 279:17.757 (Δ0.053)
            f32 279 (T2)
```

Both sides rank the same two candidates; the flip is a KV-precision boundary,
not a dequant or layout error. With f32 KV the reference agrees with T2 exactly.

---

## 4. Encoding in one page

T2 value:

```
v = z ? 0 : s · φ^((e − 32768)/512) · (1 + m / 2^M)
```

- `s` int8 sign, `e` u16 φ-rung, `m` i32 residual, `z` u8 zero flag.
- Qwen2 gate uses `M = 30`, `K = 512`, `BIAS = 32768`.

T2 is not a bit-identical real number; it is lossless at **bf16 granularity**
(decode → round to bf16 → exact source bits). At `M=30` the relative error is
~1e-9, which also rounds to the same f32 for most weights.

Container (`T2Z1`):

```
magic "T2Z1" | u32 header_len | JSON header | data | sha256 footer

data:
  graphs (model.jotnar, profile JSON, listings)
  per tensor:
     dictionary  (T: s[K] i8, e[K] u16, m[K] i32, z[K] u8 = 8K bytes)
                 (S: bits[K] u16 = 2K bytes)
     index stream (16-bit, ceil(log2 K) bit-packed, or rANS)
```

- Dictionary order is deterministic (sorted by symbol).
- Index stream is LSB-first per element; chunk boundaries are byte-aligned.
- rANS: per-tensor frequencies normalized to `2^16`, 32-bit state, byte
  renormalization. Encoded stream carries `K`, `N`, `freq[K]`.
- Per-tensor hashes: `plane_sha256` (T) or `source_sha256` (S); `data_sha256`
  for GGUF blocks; graph blobs each have a hash; footer hashes the file.

Codec names in the header:

| Header | Meaning |
|---|---|
| `dict16` | T, 16-bit dictionary index (L0) |
| `dict-auto` | T, `ceil(log2 K)` bit-packed index (L1) |
| `rans` | T, rANS index stream (L2) |
| `s16` | S, exact source patterns (per-tensor `entropy` is `fixed`/`rans`) |
| `gguf-raw` | GGUF structured repack |

Per-tensor `codec` is `t2`, `s16`, or `gguf`.

---

## 5. Commands

All commands run from the repo root.

### Inspect

```sh
python3 scripts/t2z/t2z.py info   --packed /tmp/opencode/t2z/qwen2-7b.l2.t2z
python3 scripts/t2z/t2z.py inspect --packed /tmp/opencode/t2z/qwen2-7b.l2.t2z --limit 20
python3 scripts/t2z/t2z.py inspect --packed /tmp/opencode/t2z/qwen2-7b.l2.t2z \
  --tensor layer0/WQ
python3 scripts/t2z/t2z.py inspect --packed /tmp/opencode/t2z/qwen2-7b.source.l2.t2z \
  --tensor model.layers.0.self_attn.q_proj.weight --json /tmp/report.json
python3 scripts/t2z/t2z.py inspect --packed /tmp/opencode/t2z/qwen2-7b.q5km.t2z --limit 20
```

### Verify

```sh
# T codec against the gated cache
python3 scripts/t2z/t2z.py verify \
  --packed /tmp/opencode/t2z/qwen2-7b.l2.t2z \
  --model /tmp/opencode/qwen_cache

# S codec against the HF snapshot
SNAP=$(ls -d ~/.cache/huggingface/hub/models--Qwen--Qwen2-7B-Instruct/snapshots/* | head -1)
python3 scripts/t2z/t2z.py verify \
  --packed /tmp/opencode/t2z/qwen2-7b.source.l2.t2z --hf "$SNAP"

# S -> T derivation against the gated cache
python3 scripts/t2z/t2z.py derive \
  --packed /tmp/opencode/t2z/qwen2-7b.source.l2.t2z \
  --cache /tmp/opencode/qwen_cache --layer all

# GGUF exact reconstruction
python3 scripts/t2z/t2z.py verify \
  --packed /tmp/opencode/t2z/qwen2-7b.q5km.t2z \
  --gguf ~/models/qwen2-7b-instruct-q5_k_m.gguf
```

### Build artifacts (rerun)

```sh
# T codec (L2)
python3 scripts/t2z/t2z.py pack --model /tmp/opencode/qwen_cache \
  --layer-listing demos/qwen2-7b/layer0-t2.asm \
  --head-listing demos/qwen2-7b/head-t2.asm \
  --out /tmp/opencode/t2z/qwen2-7b.l2.t2z --bits rans

# S codec (L2)
python3 scripts/t2z/t2z.py pack-hf --snapshot "$SNAP" \
  --layer-listing demos/qwen2-7b/layer0-t2.asm \
  --head-listing demos/qwen2-7b/head-t2.asm \
  --out /tmp/opencode/t2z/qwen2-7b.source.l2.t2z --bits rans

# GGUF repack
python3 scripts/t2z/t2z.py pack-gguf \
  --input ~/models/qwen2-7b-instruct-q5_k_m.gguf \
  --layer-listing demos/qwen2-7b/layer0-t2.asm \
  --head-listing demos/qwen2-7b/head-t2.asm \
  --out /tmp/opencode/t2z/qwen2-7b.q5km.t2z

# GGUF -> T2 runtime cache
python3 scripts/t2z/t2z.py dequant-gguf \
  --packed /tmp/opencode/t2z/qwen2-7b.q5km.t2z \
  --out /tmp/opencode/qwen_cache_gguf --layers all
```

`--bits` choices: `16` (L0), `auto` (L1), `rans` (L2).

### GGUF parity harness

```sh
cd /home/balrog/Documents/OpenCode/llama.cpp-dory
cc -O2 -I include -I ggml/include -L build/bin -Wl,-rpath,$PWD/build/bin \
   -o /tmp/opencode/llama_greedy \
   /home/balrog/Documents/OpenCode/jotnar_staging/scripts/t2z/ref/llama_greedy.c \
   -lllama -lggml

LD_LIBRARY_PATH=$PWD/build/bin /tmp/opencode/llama_greedy \
  ~/models/qwen2-7b-instruct-q5_k_m.gguf "The capital of France is" 8
```

The T2 side is the modified chain at `/tmp/opencode/kv_generate_n_gguf.py`.
Relative to
`jotnar-bridge/bridge/qwen7b-l0-mlp/kv_generate_n.py`, it changes:

- `CACHE = "/tmp/opencode/qwen_cache_gguf"`
- `EMB = np.load("/tmp/opencode/gguf_embed_f32.npy")`
- `X = np.load(f"/tmp/opencode/prompts_gguf/{PID}/X.npy")`
- reference JSON defaults to `/tmp/opencode/llama_greedy_p1.json`

The `static/` mask/POS directory was copied from the HF cache into the GGUF
cache.

Example:

```sh
cd /tmp/opencode
python3 kv_generate_n_gguf.py --prompt p1 --n 8 \
  --hf /tmp/opencode/llama_greedy_p1.json \
  --out /tmp/opencode/kv_horizon_gguf_p1.json
```

---

## 6. What is verified, and what is not

### Verified

- T L2: 338/338 decoded planes byte-identical to the gated cache.
- S L2: 339/339 source tensors match HF bf16 exactly.
- S→T: 338/338 derived streams match the gated cache (`ALL EXACT`).
- GGUF repack: exact byte reconstruction (sha256).
- GGUF→T2: max T2 error 2.135e-7; 2–4% GGUF-vs-HF quantization difference.
- Token parity: 4/4 prompts, 32/32 tokens against llama.cpp f32-KV.
- The earlier HF f32 token parity (4 prompts × 8 tokens) is inherited by the
  T/S containers because the derived planes are byte-identical to the cache.

### Not verified / boundaries

- **Default f16-KV llama.cpp:** p1/p4 match; p2/p3 flip at near-ties
  (Δ0.017/0.019 on the T2 side). This is a reference precision boundary.
- **Bit-exact GGUF→T2 weights:** T2 is a high-precision approximation
  (~1e-9 relative), not a bit-identical f32/f16 recoding. GGUF is itself
  lossy relative to HF.
- **Runtime integration:** the `.t2z` container is not yet read directly by
  the runtime; the chain consumes a materialized cache directory.
- **Performance:** ~100 s/token in the current chain. Not optimized.
- **Generality:** the profile is Qwen2-7B-specific. Other architectures need
  their own tensor-name/transform profile.
- **Independent dequant C check:** the dequant path uses llama.cpp’s
  `gguf.quants.dequantize` reference. A separate C dequant cross-check would
  strengthen the claim but was not run.
- **No Jotnar certificate:** this work is storage/transport documentation, not
  a Jotnar listing or certificate.

---

## 7. Next steps

1. **Preserve `/tmp` artifacts** (see checklist). Nothing under `/tmp` is
   durable.
2. **Decide whether to commit the GGUF parity harness** (currently
   `/tmp/opencode/kv_generate_n_gguf.py` is a modified copy of the chain).
3. **Runtime integration:** add a reader that consumes `.t2z` directly and
   materializes layers on demand, instead of requiring a 45 GB cache.
4. **Optional C dequant check:** compare `gguf.quants.dequantize` against
   `dequantize_row_q5_K` / `q6_K` from llama.cpp’s C sources.
5. **Optional profile generalization:** make the Qwen2 tensor map a data file
   so other models can be packed.
6. **Optional L2 decode tuning:** rANS decode is currently offline; measure
   fused/streamed decode if runtime use matters.
7. **Cleanup:** remove stale `/tmp/opencode/t2z/test_*` containers and old
   experiment caches once the handoff copies are made.

---

## 8. Handoff checklist

- [ ] Copy `/tmp/opencode/t2z/` (three `.t2z` artifacts).
- [ ] Copy `/tmp/opencode/qwen_cache/` (42 GiB HF T2 cache).
- [ ] Copy `/tmp/opencode/qwen_cache_gguf/` (45 GB GGUF T2 cache).
- [ ] Copy `/tmp/opencode/gguf_embed_f32.npy`, `/tmp/opencode/prompts_gguf/`,
      `/tmp/opencode/llama_greedy_*`, `/tmp/opencode/kv_generate_n_gguf.py`.
- [ ] Copy `/tmp/opencode/build_kv_*`, `/tmp/opencode/build_qwen_head`,
      `/tmp/opencode/build_head_s1` if the chain will be rerun.
- [ ] Confirm the HF snapshot and GGUF paths still exist.
- [ ] Confirm `llama.cpp-dory/build/bin` and `gguf-py` still exist.
- [ ] Run one smoke check: `t2z.py info` on each `.t2z`.
- [ ] Run one correctness check: `t2z.py verify` on the T or S container.
- [ ] Check `git status`; commit the handoff doc if it is not already committed.

---

## 9. Environment notes

- Python 3.12, NumPy, PyTorch, `safetensors`.
- The `gguf` Python package is not installed globally; `t2z.py` adds
  `/home/balrog/Documents/OpenCode/llama.cpp-dory/gguf-py` when
  `import gguf` fails. Override with `GGUF_PY=<path>`.
- `rans.c` is compiled on demand to `scripts/t2z/rans` (ignored by git).
- The llama.cpp reference harness links against
  `/home/balrog/Documents/OpenCode/llama.cpp-dory/build/bin` and uses
  `LD_LIBRARY_PATH` at runtime.
- The GGUF parity chain uses the existing Jotnar binaries under `/tmp/opencode`
  (`build_kv_prefill`, `build_kv_dec5..11`, `build_qwen_head`, `build_head_s1`).
- The T2/S/GGUF code is self-contained in `scripts/t2z/`; the runtime chain
  lives in `jotnar-bridge/bridge/qwen7b-l0-mlp/`.
- The working tree still has untracked `bridge/`,
  `certificates/qwen-{dose-regime,shape-decompose-l10,sign-cover-l22}/`, and
  `demos/qwen2-7b/` from the earlier chain work. They were left uncommitted
  intentionally; decide whether to include them in the handoff repo.

---

## 10. One-paragraph summary

The project turned a 42 GiB T2 cache into a **9.39 GB** lossless T container and
a **10.11 GB** source-exact S container, both recoverable to the gated planes
and the exact HF bf16 weights. A 5.445 GB GGUF Q5_K_M is preserved losslessly,
and a 45 GB T2 cache is generated from it with a maximum round-trip error of
2.135e-7. The GGUF→T2 path matches llama.cpp token-for-token on 4/4 prompts
(32/32 tokens) with an f32 KV cache; the default f16 KV flips two near-ties.
The storage, source, GGUF, dequant, and inspection work is complete; the
remaining work is durable artifact storage and optional runtime integration.
