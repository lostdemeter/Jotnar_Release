# T2Z Encoding — A Lossless T2 Model Container

**Status:** T and S codecs implemented and verified end-to-end; L2/GGUF pending
**Date:** 2026-12-04
**Code:** `scripts/t2z/t2z.py`
**Related:** `docs/T2_PHI_FLOAT.md`, `docs/TELESCOPE_PHI_LATTICE_FINDINGS.md`

---

## 1. Goal

Convert a model file (safetensors or GGUF) into a **Jotnar-graph-specific,
lossless** container:

```
input:   HF safetensors (bf16/fp16)   or   GGUF (Q4_K/Q5_K/Q6_K/Q8)
output:  model.t2z
         ├─ Jotnar graph (listing text / opcodes)
         ├─ compact T2 constant streams
         ├─ manifest (shapes, codec, K/BIAS/M, hashes)
         └─ certificate (source hash, decoded hash, size, gates)
```

The storage target is **≤16 GB for Qwen2-7B bf16**. The measured design reaches
~12.4 GB with the simple codec, and ~10.4 GB with entropy coding.

Scope for this phase is **storage only**. RAM loading, GPU residency, and
runtime fusion are explicitly out of scope.

---

## 2. Exactness contract

T2 is:

```text
v = z ? 0 : s · φ^((e − 32768)/512) · (1 + m / 2^M)
```

with `K=512`, `BIAS=32768`, `M=30` for the Qwen2 gate.

T2 is not a bit-identical real number — φ is irrational. The meaningful
contract is at **bf16 granularity**:

> Decode the T2 tuple, round to bf16, and recover the exact source bf16 bits.

Measured against the actual HF weights:

| tensor | sample | bf16 round-trip | max rel. error |
|---|---:|---|---:|
| `layer0.mlp.down_proj` | 2,000,000 | **exact, 0 mismatches** | 4.66e-10 |
| `layer0.self_attn.q_proj` | 229,376 | exact | — |
| `layer0.mlp.gate_proj` | 229,376 | exact | — |
| `layer13.mlp.down_proj` | 1,212,416 | exact | — |

Including sign, the `(s,e,m,z)` tuple was injective on every sample. The
container still stores the **source bf16 bits** per dictionary symbol, so source
recovery does not depend on injectivity.

“Lossless” in this document means:

1. the decoded four T2 planes are byte-identical to the input planes, and
2. the source bf16 tensor is recoverable bit-for-bit.

Both are now measured:

- T codec: **338/338 tensors** decode byte-identical to the gated cache.
- S codec: **339/339 tensors** verify exactly against the HF safetensors.
- Derivation: **338/338 T2 streams** regenerated from the S container match
  the gated cache (`derive --layer all` → `ALL EXACT`).

---

## 3. Why the cache is 42 GB

Measured on `/tmp/opencode/qwen_cache`:

```
params        7,071,913,497
bytes         44,202,341,958   (44.2 GB / 41.2 GiB)
bits/param    50.00
```

The planes are stored as `s` 1 bit (packed), `e` u16, `m` i32, `z` 1 bit
(packed) = 50 bits/param. That is representation width, not information.

Per-tensor joint symbol `(s,z,e,m)`:

| tensor | params | distinct symbols | entropy |
|---|---:|---:|---:|
| layer0 `down_proj` | 67.9M | 6,134 | **10.93 bits/param** |
| layer0 `gate_proj` | 67.9M | 6,475 | 11.04 |
| layer0 `up_proj` | 67.9M | 5,866 | 10.84 |
| layer0 `q_proj` | 12.8M | 5,058 | 10.58 |
| layer0 `ln2` | 3,584 | 292 | 7.14 |
| embed sample | 14k | 1,973 | 10.36 |
| lm_head sample | 14k | 1,928 | 10.33 |

Layers 0 / 13 / 27 are stable at ~10.5–10.9 bits. Layer 0 weighted average:
**10.887 bits/param**. A `ceil(log2 K)` index costs **12.984 bits/param**.

Critical: `e` and `m` must be coded **jointly**. For `down_proj`,
`H(e)=9.926`, `H(m)=9.925`, but `H(e,m)=10.926`. Independent plane compression
wastes ~9 bits/param.

Projected whole model (cache + `embed_tokens`; `tie_word_embeddings=false`):

| level | index | cache | + embed | total |
|---|---|---:|---:|---:|
| current planes | 50 bits | 44.2 GB | — | 44.2 GB |
| L0 `dict16` | 16 bits | 14.14 GB | 1.09 GB | **15.2 GB** |
| L1 `dict-auto` | ~13 bits | 11.49 GB | 0.89 GB | **12.4 GB** |
| L2 `rans` | ~10.9 bits | 9.64 GB | 0.74 GB | **10.4 GB** |

L0 already equals the bf16 source size. L1/L2 beat it.

---

## 4. Container layout

Single file, little-endian. All offsets are bytes.

```
0        4    magic "T2Z1"
4        4    header_len  u32
8        H    header JSON (UTF-8, compact separators)
8+H      ...  data section
end-32   32   sha256 over [0, end-32)
```

Data section:

```
graphs          one or more blobs, in header order
per tensor      dictionary
                index stream
```

Offsets in the header are relative to the data-section start, so changing the
JSON length never moves the payload.

### 4.1 Header

```json
{
  "format": "t2z/1",
  "k": 512,
  "bias": 32768,
  "m_bits": 30,
  "codec": "dict-auto" | "s16",
  "source": "...",
  "graphs": [
    {"name": "model.jotnar", "rel": 0, "len": 1304, "sha256": "..."},
    {"name": "qwen2_profile.json", "rel": 1304, "len": 526, "sha256": "..."}
  ],
  "tensors": [
    {
      "dir": "layer0",
      "name": "WDOWN",
      "key": "layer0/WDOWN",
      "codec": "t2",
      "shape": [18944, 3584],
      "n": 67895296,
      "k": 6134,
      "bits": 13,
      "dict_rel": 1830,
      "dict_len": 49072,
      "stream_rel": 50902,
      "stream_len": 110329856,
      "plane_sha256": {"s": "...", "e": "...", "m": "...", "z": "..."},
      "packed_sha256": "..."
    },
    {
      "dir": "hf",
      "name": "model.embed_tokens.weight",
      "key": "model.embed_tokens.weight",
      "codec": "s16",
      "dtype": "bfloat16",
      "shape": [152064, 3584],
      "n": 545259520,
      "k": 4621,
      "bits": 13,
      "dict_rel": 1234,
      "dict_len": 9242,
      "stream_rel": 10476,
      "stream_len": 886046720,
      "source_sha256": "..."
    }
  ],
  "data_len": 378601677
}
```

### 4.2 Dictionaries

Per tensor, in this order:

- **T codec (`"codec":"t2"`):** `s[K] i8`, `e[K] u16`, `m[K] i32`, `z[K] u8`.
  Total `8*K` bytes.
- **S codec (`"codec":"s16"`):** `bits[K] u16`, the exact source 16-bit
  pattern. Total `2*K` bytes.

Dictionary order is deterministic: T entries are sorted by the composite key
`(s,z,e,m)`; S entries are sorted by the `u16` pattern.

### 4.3 Index stream

- `bits = 16` for L0, `ceil(log2 K)` for the auto codec.
- Packed LSB-first per element: index `i` occupies bits
  `[i*bits, (i+1)*bits)`, least-significant bit first.
- For `bits = 16`, the stream is a plain little-endian `u16` array.
- Packing works in chunks that are multiples of 8 elements, so each chunk ends
  on a byte boundary and chunked streams concatenate without a bit reservoir.

### 4.4 Decode

T codec:

```text
idx = unpack(stream, n, bits)
s, e, m, z = dict_s[idx], dict_e[idx], dict_m[idx], dict_z[idx]
v = z ? 0 : s · φ^((e − 32768)/512) · (1 + m / 2^30)
```

S codec:

```text
idx = unpack(stream, n, bits)
bits16 = dict_bits[idx]          # exact source bf16/fp16 pattern
```

### 4.5 Worked example

First element of `layer0/WDOWN` in the T codec:

```text
s = 1
e = 27132
m = -270267
z = 0

v = 1 · φ^((27132 − 32768)/512) · (1 − 270267 / 2^30)
  = 0.005004882812973363
```

The HF source `model.layers.0.mlp.down_proj.weight[0,0]` is bf16
`0.0050048828125` (bits `0x3ba4`). Decoding the T2 value and rounding to bf16
returns exactly `0x3ba4`. The relative error (`4.66e-10`) is far below one bf16
ULP, which is why the representation is lossless at bf16 granularity.

### 4.6 Integrity

- The 32-byte footer hashes every preceding byte.
- Each embedded graph blob has its own sha256.
- T tensors carry per-plane `plane_sha256`; S tensors carry `source_sha256`.
- The manifest/certificate records the source model hash, encoder constants
  (`K`, `BIAS`, `M`), sizes, and gate results.

---

## 5. Codec ladder

### L0 — `dict16`

Per-tensor dictionary of distinct `(s,e,m,z)` tuples, 16-bit index per weight.
No entropy coding. Simple, random-access, integer-only.

Measured on layer 0:

```
params            233,076,224
container         466,482,166 bytes
bits/param        16.011
vs cache          3.12× smaller
verify            byte-identical
```

Whole model: ~15.2 GB, i.e. the bf16 source size.

### L1 — `dict-auto`

Same dictionary, `ceil(log2 K_t)` bits per index. Bit-packed.

Measured on layer 0:

```
container         378,608,309 bytes
bits/param        12.995
vs cache          3.85× smaller
verify            byte-identical
```

Whole model: ~12.4 GB.

### Full-model measurement (T codec)

`/tmp/opencode/t2z/qwen2-7b.l1.t2z`, packed from the complete cache:

```
params        7,071,135,232
bytes         11,493,924,015   (11.49 GB)
bits/param    13.004
tensors       338
verify        OK, byte-identical to /tmp/opencode/qwen_cache
graphs        model.jotnar + layer0-t2.asm + head-t2.asm
```

`embed_tokens` is not in the cache; adding its 545,259,520 params at the same
rate gives **~12.38 GB total**. That is inside the 16 GB cap.

### Source codec measurement (S)

`/tmp/opencode/t2z/qwen2-7b.source.t2z`, packed from the complete HF snapshot:

```
params        7,615,616,512
bytes         12,372,272,100   (12.37 GB)
bits/param    12.997
tensors       339
verify        OK against HF safetensors (exact bf16 source bits)
graphs        model.jotnar + qwen2_profile.json + layer0-t2.asm + head-t2.asm
```

Both codecs for Qwen2-7B:

| codec | file | params | bytes | bits/param | exactness |
|---|---|---:|---:|---:|---|
| **T L1** | `qwen2-7b.l1.t2z` | 7.07B | 11.49 GB | 13.004 | decoded T2 planes byte-identical |
| **T L2** | `qwen2-7b.l2.t2z` | 7.07B | **9.39 GB** | **10.627** | decoded T2 planes byte-identical |
| **S L1** | `qwen2-7b.source.t2z` | 7.62B | 12.37 GB | 12.997 | HF bf16 bits exact |
| **S L2** | `qwen2-7b.source.l2.t2z` | 7.62B | **10.11 GB** | **10.620** | HF bf16 bits exact; derive ALL EXACT |

The S file is the one that carries the full model including `embed_tokens`.
The T file is the runtime-cache representation.

### Derivation check (S → T)

`derive` reads the raw source bits from the S container, applies the Qwen2
transform profile, encodes to T2, and compares all four planes to the gated
cache:

```
layer0       12/12 streams exact
layer1..27   12/12 streams exact per layer
head          2/2 streams exact
all           ALL EXACT (338/338 streams)
```

This is the bridge that proves the source container regenerates the exact
runtime planes, not merely that it stores source bits.

The full exactness chain is now:

```text
HF safetensors bf16
  -> S container (12.37 GB, source bits verified)
  -> derive + Qwen2 profile + T2 encode
  -> four T2 planes byte-identical to the gated cache (338/338 streams)
  -> the existing 4-prompt x 8-token gate is inherited unchanged
```

### L2 — `rans` (implemented)

A static rANS coder per tensor, implemented in `scripts/t2z/rans.c` and compiled
on demand. The dictionary is unchanged; only the index stream is entropy-coded.

Model:

- Alphabet is the tensor's dictionary (`K` symbols).
- Frequencies are normalized to `TOT = 65536`; every used symbol gets at least 1.
- 32-bit state, byte renormalisation, reverse encode / forward decode.
- The encoded stream carries `magic, K, N, freq[K]`; `start` and the decode
  table are rebuilt deterministically.
- Integer-only; fits the non-FPU lane.

Measured on `layer0 + head` (778,077,184 params):

```
fixed L1     1,264,288,556 bytes   12.999 bits/param
rANS L2      1,042,402,971 bytes   10.718 bits/param
saving       17.6%
verify       byte-identical
```

Full-model:

```
T  9,392,980,449 bytes    9.39 GB   10.627 bits/param   verify OK
S 10,109,621,057 bytes   10.11 GB   10.620 bits/param   verify OK
                                                       derive ALL EXACT
```

---

## 6. Source adapters

### S — safetensors bf16/fp16 (HF path)

1. Read the source tensor (safetensors shards).
2. Encode to T2 with `K=512`, `BIAS=32768`, `M=30`.
3. Build the per-tensor dictionary. Each dictionary entry carries:
   - the source bf16 bit pattern (2 bytes), and
   - the T2 tuple `(s,e,m,z)`.
4. Compress the index stream.
5. At load, decode to source bits and/or T2 planes; both are exact.

This is the only path that can claim HF exactness.

### 6.1 Source exactness vs transformed streams

There is an important distinction the prototype makes visible:

- The T2 cache is built from **transformed** streams. For example
  `WQ = q_proj.weight.T[:, PQ] * (1/√128)` and `BQ = tile(q_proj.bias)[:, PQ] * (1/√128)`.
  The scale is not a power of two, so the transformed value is not a bf16
  number, and dividing by the scale does not recover the original bf16 bits.
- Packing those T2 tuples is **lossless with respect to the gated runtime**
  (the decoded planes are byte-identical), but it is not invertible to the raw
  HF tensor for the scaled/permuted streams.

To claim **HF source exactness**, the container must store the **raw HF tensor**
and carry a model profile that derives the Jotnar stream:

```text
raw HF bf16 tensor
  -> profile transform (transpose / permutation / scale / tile)
  -> T2 encode (K=512, BIAS=32768, M=30)
  -> Jotnar stream
```

The per-tensor dictionary then maps distinct **raw source** bf16 patterns to
indices. It can also carry the derived T2 tuple for the runtime, so one entry
serves both purposes (2 bytes source + 8 bytes T2). The raw source is exact by
construction; the T2 planes are deterministic from it.

So there are two codecs, and they can share the container:

| codec | symbol | exactness | use |
|---|---|---|---|
| **S** | raw source bf16 pattern | HF source exact | primary storage |
| **T** | T2 tuple `(s,e,m,z)` | gated T2 planes exact | runtime cache / fallback |

The full-model pack above is the **T** codec. The **S** codec is now
implemented as `pack-hf`, with the Qwen2-7B profile embedded in the container.

Measured on the subset `layers.0.* + embed_tokens`:

```
tensors       13
params        778,055,168
bytes         1,263,972,848
bits/param    12.996
verify        OK against the HF safetensors (exact source bits)
```

The full 339-tensor S pack is being run against the complete HF snapshot.

### G — GGUF (Q4_K/Q5_K/Q6_K/Q8)

GGUF is already a lossy quantization of the source. The implemented codec is
the **repack** mode:

- The GGUF header/metadata prefix, every tensor block, and the tail are stored
  as structured blobs.
- Per-tensor entries carry `name`, `tensor_type`, `shape`, `n_elements`,
  `n_bytes`, `gguf_offset`, and a block hash.
- `gguf_manifest.json` records the tensor table and metadata keys.
- `qwen2_gguf_profile.json` maps GGUF names to Jotnar streams
  (`token_embd.weight → embed`, `blk.{i}.attn_q.weight → WQ`, etc.) and lists
  the quantization types.
- `verify --gguf <original>` reconstructs the byte stream and compares sha256.

Measured on `qwen2-7b-instruct-q5_k_m.gguf`:

```
input        5,444,828,960 bytes
container    5,445,014,294 bytes   (+185,334)
bits/param   5.720
tensors      339 (169 Q5_K, 29 Q6_K, 141 F32)
params       7,615,616,512
verify       exact reconstruction, sha256 match
```

This is lossless with respect to the GGUF, not HF: the GGUF is already a lossy
quantization. A **transcode** mode (dequantize → T2 → rANS) would be ~9–10 GB
and is only justified if the target must be a pure T2 stream.

### G.1 Dequant path (GGUF → T2)

`dequant-gguf` reads the repack, dequantizes each block with the llama.cpp
`gguf.quants.dequantize` reference, applies the Qwen2 profile in HF orientation,
encodes T2 (`M=30`), and writes a runtime cache:

```
layerN/{WQ,BQ,WK,BK,WV,BV,WO,WGATE,WUP,WDOWN,LN1,LN2}.{s,e,m,z}.bin
head/{HEAD,R}.{s,e,m,z}.bin
embed/embed_tokens.{s,e,m,z}.bin
```

Layer-0 validation:

```
T2 round-trip         max abs 1.42e-7; most streams round-trip to the same f32
GGUF vs HF (Q5_K)     rel L2 3.6%
GGUF vs HF (Q6_K)     rel L2 2.0%
GGUF vs HF (norms)    exact (F32)
```

The 2–4% difference is quantization noise, not a layout error.

Full model:

```
streams        339 (28 layers + head + embed)
output         45 GB T2 cache
max T2 error   2.135e-7 absolute
GGUF vs HF     layer0 3.6%, layer13 3.8%, layer27 4.1% (WQ)
               down_proj 2.0–3.7%, head 1.9%, norms exact
```

This produces a drop-in runtime cache (`layer0..27`, `head`, `embed`) from the
5.445 GB GGUF repack. The GGUF remains a lossy source; the T2 cache is the
dequantized materialization, not a second lossless archive.

### G.2 Token parity (GGUF→T2 vs llama.cpp)

Reference: a small C harness linked against `libllama` (`llama.h`), CPU-only,
greedy, no flash attention, **f32 KV cache**, run on the same Q5_K_M GGUF. The
T2 chain uses the GGUF cache and the GGUF `token_embd` for prompt/generated
embeddings.

Protocol: four 5-token prompts, 8 greedy tokens, exact token-ID comparison.

| prompt | text | T2 tokens | llama.cpp f32-KV | match |
|---|---|---|---|---|
| p1 | "The capital of France is" | `12095 13 1084 374 279 1429 94451 3283` | same | **8/8** |
| p2 | "The capital of Japan is" | `32671 624 32 13 26194 198 33 13` | same | **8/8** |
| p3 | "The capital of Italy is" | `21718 13 1084 374 279 7772 3283 304` | same | **8/8** |
| p4 | "The opposite of hot is" | `9255 13 220 50404 57218 54623 43268 99659` | same | **8/8** |

**4/4 prompts, 32/32 tokens exact** against llama.cpp with f32 KV.

The default llama.cpp reference uses an **f16 KV cache**. Against that, p1 and
p4 still match, but p2 and p3 flip at near-ties:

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

Performance: prefill 114–131 s; decode 101–134 s/token. Speed is not the target
here.

### F32 safetensors

The lossless floor is 32 bits/param. T2 `M=30` may drop low mantissa bits; if
f32 exactness matters, raise `M` or store source residuals. Most HF releases
are bf16, so this is a corner case.

---

## 7. Jotnar graph packaging

The container is graph-specific, not a generic tensor blob.

- `graph` holds the Jotnar listing for the layer/model. The current per-layer
  listings are already in `demos/qwen2-7b/`:
  `layer0-t2.asm`, `head-t2.asm`, `kv-decode-t*.asm`, `prefill-attn-t*.asm`.
- Weight tensors are named constant streams referenced by the listing
  (`IN WQ AS T2:[3584,3584]`, etc.).
- A full model package adds a chain manifest that names the 28 layer listings
  plus embed and head.
- `info` / `inspect` exposes the graph, tensor shapes, symbol counts, entropy,
  and φ-rung histograms. That is the research surface: the model is readable as
  a graph, and every weight stream is an explicit alphabet of T2 values.

A fully generative “weights as opcodes” representation is a different, lossy
research path. It is not used for the lossless storage goal.

---

## 8. CLI

```bash
# size/entropy census for a layer
python3 scripts/t2z/t2z.py census --cache /tmp/opencode/qwen_cache/layer0

# L0: 16-bit indices
python3 scripts/t2z/t2z.py pack \
  --cache /tmp/opencode/qwen_cache/layer0 \
  --listing demos/qwen2-7b/layer0-t2.asm \
  --graph demos/qwen2-7b/layer0-t2.asm \
  --out /tmp/opencode/t2z/layer0.d16.t2z --bits 16

# L1: ceil(log2 K) indices
python3 scripts/t2z/t2z.py pack ... --bits auto --out layer0.auto.t2z

# L2: per-tensor rANS entropy-coded indices
python3 scripts/t2z/t2z.py pack ... --bits rans --out layer0.rans.t2z

# byte-identical round-trip against the cache
python3 scripts/t2z/t2z.py verify \
  --packed /tmp/opencode/t2z/layer0.auto.t2z \
  --cache /tmp/opencode/qwen_cache/layer0

# header summary
python3 scripts/t2z/t2z.py info --packed /tmp/opencode/t2z/layer0.auto.t2z

# exact source codec: HF safetensors -> .t2z (raw bf16 constants + graph)
SNAP=$(ls -d ~/.cache/huggingface/hub/models--Qwen--Qwen2-7B-Instruct/snapshots/* | head -1)
python3 scripts/t2z/t2z.py pack-hf \
  --snapshot "$SNAP" \
  --layer-listing demos/qwen2-7b/layer0-t2.asm \
  --head-listing demos/qwen2-7b/head-t2.asm \
  --out /tmp/opencode/t2z/qwen2-7b.source.t2z --bits auto

# verify every decoded tensor against the HF source bits
python3 scripts/t2z/t2z.py verify \
  --packed /tmp/opencode/t2z/qwen2-7b.source.t2z --hf "$SNAP"

# derive the Jotnar T2 streams from the source and compare to the gated cache
python3 scripts/t2z/t2z.py derive \
  --packed /tmp/opencode/t2z/qwen2-7b.source.t2z \
  --cache /tmp/opencode/qwen_cache --layer all

# GGUF: lossless structured repack + dequant profile
python3 scripts/t2z/t2z.py pack-gguf \
  --input ~/models/qwen2-7b-instruct-q5_k_m.gguf \
  --layer-listing demos/qwen2-7b/layer0-t2.asm \
  --head-listing demos/qwen2-7b/head-t2.asm \
  --out /tmp/opencode/t2z/qwen2-7b.q5km.t2z
python3 scripts/t2z/t2z.py verify \
  --packed /tmp/opencode/t2z/qwen2-7b.q5km.t2z \
  --gguf ~/models/qwen2-7b-instruct-q5_k_m.gguf

# GGUF -> T2 runtime cache
python3 scripts/t2z/t2z.py dequant-gguf \
  --packed /tmp/opencode/t2z/qwen2-7b.q5km.t2z \
  --out /tmp/opencode/qwen_cache_gguf --layers all

# inspection
python3 scripts/t2z/t2z.py inspect \
  --packed /tmp/opencode/t2z/qwen2-7b.l2.t2z --limit 20
python3 scripts/t2z/t2z.py inspect \
  --packed /tmp/opencode/t2z/qwen2-7b.source.l2.t2z \
  --tensor model.layers.0.self_attn.q_proj.weight --json report.json
python3 scripts/t2z/t2z.py inspect \
  --packed /tmp/opencode/t2z/qwen2-7b.q5km.t2z --tensor blk.0.attn_q.weight
```

---

## 9. Gates

1. **Plane hash:** decoded `s/e/m/z` sha256 equals the input planes, every
   tensor.
2. **Source hash:** decoded source bf16 equals the HF tensor, every tensor.
3. **Token parity:** the existing 4-prompt × 8-token gate is unchanged
   (`e8fd42b6a45a`, etc.).
4. **Size:** whole model ≤16 GB (hard). Target ~12.4 GB at L1, ~10.4 GB at L2.
5. **Determinism:** dictionary ordering and index unpack are deterministic.
6. **GGUF:** dequant parity against a llama.cpp reference (separate gate).

A failure at any gate blocks the artifact. The certificate records which gates
were run and which were not.

---

## 10. Roadmap

**P0 — full census.** All 28 layers + embed + lm_head: symbol counts, entropy,
source round-trip, injectivity. Output: exact size model.

**P1 — full L0/L1.** Pack the whole cache; verify plane hashes; add source-bf16
dictionary entries and verify source hashes. Expected ~12.4 GB at L1.

**P2 — L2 rANS.** Implemented and verified (`rans.c`, `--bits rans`); full-model
T at 10.627 bits/param (9.39 GB) and S at 10.620 bits/param (10.11 GB).

**P3 — source adapter + graph package.** safetensors → T2 → `.t2z`; chain
manifest; `inspect` output.

**P4 — GGUF adapter.** Complete: storage repack 5.445 GB; Q5_K/Q6_K → T2
dequant across all 28 layers + head + embed (45 GB cache, max error 2.135e-7);
token parity 4/4 prompts, 32/32 tokens against llama.cpp with f32 KV.

**P5 — certificate.** Source hash → source recovery hash → plane hash → token
parity; signed manifest.

---

## 11. Reproduction and measured results

Environment: Python 3.12, NumPy, PyTorch, `safetensors`.

Source snapshot:

```
~/.cache/huggingface/hub/models--Qwen--Qwen2-7B-Instruct/snapshots/f2826a00ceef68f0f2b946d945ecc0477ce4450c
```

Commands:

```bash
# T codec: exact T2 planes from the gated cache
python3 scripts/t2z/t2z.py pack --model /tmp/opencode/qwen_cache \
  --layer-listing demos/qwen2-7b/layer0-t2.asm \
  --head-listing demos/qwen2-7b/head-t2.asm \
  --out /tmp/opencode/t2z/qwen2-7b.l1.t2z --bits auto
python3 scripts/t2z/t2z.py verify \
  --packed /tmp/opencode/t2z/qwen2-7b.l1.t2z --model /tmp/opencode/qwen_cache

# S codec: exact HF source bits + graph/profile
SNAP=$(ls -d ~/.cache/huggingface/hub/models--Qwen--Qwen2-7B-Instruct/snapshots/* | head -1)
python3 scripts/t2z/t2z.py pack-hf --snapshot "$SNAP" \
  --layer-listing demos/qwen2-7b/layer0-t2.asm \
  --head-listing demos/qwen2-7b/head-t2.asm \
  --out /tmp/opencode/t2z/qwen2-7b.source.t2z --bits auto
python3 scripts/t2z/t2z.py verify \
  --packed /tmp/opencode/t2z/qwen2-7b.source.t2z --hf "$SNAP"

# S -> T derivation, compared against the gated cache
python3 scripts/t2z/t2z.py derive \
  --packed /tmp/opencode/t2z/qwen2-7b.source.t2z \
  --cache /tmp/opencode/qwen_cache --layer all
```

Measured:

```
T L1   qwen2-7b.l1.t2z         7,071,135,232 params   11,493,924,015 bytes   13.004 bits/param
T L2   qwen2-7b.l2.t2z         7,071,135,232 params    9,392,980,449 bytes   10.627 bits/param
S L1   qwen2-7b.source.t2z     7,615,616,512 params   12,372,272,100 bytes   12.997 bits/param
S L2   qwen2-7b.source.l2.t2z  7,615,616,512 params   10,109,621,057 bytes   10.620 bits/param
GGUF   qwen2-7b.q5km.t2z       7,615,616,512 params    5,445,014,294 bytes    5.720 bits/param
GGUF->T2 qwen_cache_gguf      339 streams, 45 GB cache, max T2 error 2.135e-7
GGUF parity f32-KV            4/4 prompts, 32/32 tokens exact vs llama.cpp
derive layer0..27 + head       ALL EXACT (338/338 streams)
```

## 12. Prototype limitations

- Packs full model caches and full HF safetensors snapshots.
- Reads safetensors (S codec) and the existing T2 cache (T codec); GGUF is not
  wired yet.
- L2 rANS is implemented and verified.
- GGUF storage repack, Q5_K/Q6_K → T2 dequant, and token parity are complete.
  Parity is exact against llama.cpp with f32 KV; the default f16-KV reference
  flips two near-ties (documented above).
- `inspect` reports headers, tensor tables, entropies, φ-rung histograms,
  residuals, and GGUF quant/stream maps.
- The S container stores raw source bits and derives T2 via the profile; the
  derivation is verified for layer 0 and head, and the full-chain check is in
  progress.
- Dictionaries are stored raw; they are small (~8 KB–52 KB per tensor) and can
  be compressed later if needed.
- The prototype’s “lossless” claim is plane-exact; source-exactness is proven
  separately at bf16 granularity and becomes a P1 gate.
