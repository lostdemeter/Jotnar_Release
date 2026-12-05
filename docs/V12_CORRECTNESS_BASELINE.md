# v12 correctness baseline — Qwen2-7B T2 geometric chain

Status: 2026-12-05. Correctness-first baseline; no performance optimization.

## Result

| item | value |
|---|---|
| prompt | p1 `"The capital of France is"` |
| tokens | 8 |
| T2 tokens | `12095 13 1084 374 279 1429 94451 3283` |
| llama.cpp f32-KV reference | same 8 tokens |
| match | **8/8** |
| text | `" Paris. It is the most populous city"` |
| wall | **1015.73 s** |
| prefill (5 tokens) | 132.1 s |
| decode steps | 114.5–137.2 s/token |
| hardware | AMD Ryzen 9 7950X3D, 32 threads, CPU non-FPU; no GPU |
| T2Z1 T verify | **OK: 338 tensors, 7,071,135,232 params**, 225.16 s |
| direct T2Z1 layer 0 | **48/48 plane files exact** vs `qwen_cache/layer0`; listing output exact |
| source-cache p1 | **8/8 exact**, wall **1029.34 s** |
| container-built cache p1 | **8/8 exact**, wall **795.63 s** |

The 1015.73 s row is the `qwen_cache_gguf` chain. The 1029.34 s row is the
same listing run on the T2Z1 container's declared source cache
(`/tmp/opencode/qwen_cache`). The 795.63 s row is the direct chain: all 28
layers and the head were materialized from `qwen2-7b.l2.t2z` into
`qwen_cache_t2z`, and p1 ran from that cache only. All three are 8/8.

This reproduces the handoff’s 4/4 prompt, 32/32 token result (f32 KV). The
handoff remains the 4-prompt record; this run re-baselines the current machine
and durable artifacts.

## What is running

This is the existing geometric chain, not PyTorch and not the direct T2Z1
runtime:

- Jotnar layer/head listings (`layer0-t2.asm`, `head-t2.asm`).
- Compiled non-FPU C binaries (`build_kv_prefill`, `build_kv_dec5..11`,
  `build_qwen_head`, `build_head_s1`) built from those listings.
- `CONFIG t2 30`, `bridge_f 30`, CPU non-FPU path; no GPU.
- Weight planes materialized from the `qwen_cache_gguf` directory.
- Python is glue for file I/O and token sampling; the arithmetic is the
  generated C from the listing.

Artifacts now durable under `/home/balrog/models/t2z`:

```
t2z/
  qwen2-7b.l2.t2z              9.39 GB  T codec
  qwen2-7b.source.l2.t2z      10.11 GB  S codec
  qwen2-7b.q5km.t2z            5.445 GB GGUF repack
  graphs/                     model.jotnar, layer0-t2.asm, head-t2.asm
  prompts_gguf/               p1–p4 prompt embeddings
  llama_greedy_*              llama.cpp references
  runtime/
    qwen_cache_gguf/          45 GB GGUF→T2 materialized cache
    build_kv_*                 compiled layer/prefill/decode binaries
    build_qwen_head, build_head_s1
    gguf_embed_f32.npy
    kv_generate_n_gguf_durable.py
```

The durable runner replaces the `/tmp/opencode` paths with the runtime
directory:

```sh
cd /home/balrog/models/t2z/runtime
python3 kv_generate_n_gguf_durable.py --prompt p1 --n 8 \
  --hf llama_greedy_p1.json --out runs/kv/p1_n8.json
```

## Correctness boundaries

- **Verified:** p1 8/8 against llama.cpp f32-KV; handoff’s 4/4, 32/32.
- **Verified here:** `/home/balrog/models/t2z/qwen2-7b.l2.t2z` passes the
  T2Z1 338-tensor verify against `/tmp/opencode/qwen_cache`.
- **Verified direct:** the Rust reader (`crates/t2z`) decodes layer 0 to 48
  plane files that are byte-identical to `qwen_cache/layer0`; the layer
  listing run on those planes is byte-identical to the same cache run.
- **Container source:** the T2Z1 header declares `source=/tmp/opencode/qwen_cache`.
  It is **not** the `qwen_cache_gguf` cache used by this baseline. All 27
  attention/MLP layer-0 output planes differ between the two caches. The
  direct chain must be validated on the source cache, or the container must be
  repacked from the GGUF cache.
- **Verified in the handoff:** T L2 338/338 planes, S L2 339/339 source bits,
  S→T ALL EXACT, GGUF repack exact, GGUF→T2 max error 2.135e-7.
- **Not verified here:** all 28 layers + head from a fresh container-built
  cache; a separate C dequant cross-check; a Jotnar certificate.
- **Reference boundary:** f16 KV flips p2/p3 near-ties; f32 KV matches.
- **Performance:** this is the correctness baseline, not a speed target.
  ~127 s/token wall including prefill; CPU-only non-FPU C.

## Next correctness steps

1. **Direct T2Z1 layer read:** done for layer 0; see
   `docs/T2Z_DIRECT_READER.md`. 48/48 plane files and the layer listing output
   are exact against the source cache.
2. **Direct T2Z1 chain:** materialize all 28 layers + head from the container
   into a fresh cache and reproduce p1 8/8 from it.
3. **Durable verification:** run the T2Z1 `verify` path against the durable
   containers and record hashes.
4. **Only then performance:** measure the same prompt against PyTorch and
   llama.cpp, then choose the T2 GPU vs F-compute lane.
