# T2Z1 direct reader

Status: 2026-12-05. Rust reader implemented in `crates/t2z`; layer 0 is
byte-exact against its source cache. Full 28-layer + head materialization is
running from the container for the direct chain test.

## What it does

`jotnar-t2z` mmaps a `.t2z` container and decodes a tensor's dictionary and
index stream back to the canonical `s/e/m/z` planes. It writes the same plane
files the compiled Jotnar listings already read:

| file | encoding |
|---|---|
| `NAME.s.bin` | 1-bit packed sign (bit 1 = positive) |
| `NAME.e.bin` | u16 little-endian exponent |
| `NAME.m.bin` | i32 little-endian mantissa |
| `NAME.z.bin` | 1-bit packed zero flag |

This is a storage decode only. It does not requantize and does not change the
integer planes.

```sh
cargo build -p jotnar-t2z
./target/debug/jotnar-t2z info /home/balrog/models/t2z/qwen2-7b.l2.t2z
./target/debug/jotnar-t2z extract /home/balrog/models/t2z/qwen2-7b.l2.t2z \
  --layer 0 --out /tmp/opencode/t2z_direct/layer0 --verify
./target/debug/jotnar-t2z verify /home/balrog/models/t2z/qwen2-7b.l2.t2z
```

The ignored integration test is the machine-local gate:

```sh
JOTNAR_T2Z=/home/balrog/models/t2z/qwen2-7b.l2.t2z \
JOTNAR_T2Z_CACHE=/tmp/opencode/qwen_cache \
cargo test -p jotnar-t2z --test layer0 -- --ignored --nocapture
```

## Layer 0 result

```text
layer0: 12 tensors, 233076224 params, 1456726400 bytes, all 48 files exact
```

The direct read is byte-identical to `/tmp/opencode/qwen_cache/layer0`.
Feeding those planes to `build_kv_prefill` produces byte-identical
`OUT/K/V` planes to the same cache run.

## Important source finding

The container header declares:

```text
source = /tmp/opencode/qwen_cache
```

It does **not** correspond to the current runtime cache
`/tmp/opencode/qwen_cache_gguf`. Layer 0 weights match the source cache
exactly, but differ from the GGUF cache in all 27 attention/MLP output planes.
The two caches are different materializations of Qwen2-7B.

The correctness baseline in `V12_CORRECTNESS_BASELINE.md` used
`qwen_cache_gguf`; the T2Z1 container is source-cache/HF-derived. The direct
chain must therefore be validated on the source cache, or the container must
be repacked from the GGUF cache if that is the chosen model.

Running the same listing on the source cache gives:

```text
T2 tokens: [12095, 13, 1084, 374, 279, 1429, 94451, 3283]
REF tokens: [12095, 13, 1084, 374, 279, 1429, 94451, 3283]
match: True
wall 1029.34 s
```

All 28 layers plus the head were then materialized from the container into a
fresh `qwen_cache_t2z`:

```text
28 layers: 12 tensors / 233,076,224 params each
head:       2 tensors / 545,000,960 params
total:     42 GB in 580.52 s with 8 parallel extractors
```

All **1,357** weight/static plane files match the container's source cache
byte-for-byte. Running p1 from this fresh cache gives:

```text
T2 tokens: [12095, 13, 1084, 374, 279, 1429, 94451, 3283]
REF tokens: [12095, 13, 1084, 374, 279, 1429, 94451, 3283]
match: True
wall 795.63 s
```

This is the direct T2Z1 chain: the weights and listing came from the container,
not the pre-existing 42 GB cache. p2–p4 are running from the same cache.

## Boundary

- Verified: container parse, rANS decode, fixed-bit decode, layer-0 planes,
  layer-0 listing output.
- Pending: all 28 layers + head materialized from the container and a full
  p1 run from that fresh cache.
- External input: the token embedding table is not in this 338-tensor
  container; the current chain still reads `gguf_embed_f32.npy`.
