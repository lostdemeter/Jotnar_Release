# v12 correctness baseline — Qwen2-7B T2 geometric chain

Status: 2026-12-05. Correctness-first baseline; no performance optimization.

## Direct T2Z1 gate

The container is `qwen2-7b.l2.t2z`. All 28 layers and the head were decoded
from it into `qwen_cache_t2z`; the four prompts then ran with no pre-existing
cache.

| prompt | direct T2 tokens | HF f32 full-forward | match |
|---|---|---|---|
| p1 | `12095 13 1084 374 279 1429 94451 3283` | same | yes |
| p2 | `32671 563 624 52854 16032 198 28867 13334` | same | yes |
| p3 | `21718 13 1084 374 1083 279 7772 3283` | same | yes |
| p4 | `9255 13 576 14002 315 4937 374 6301` | same | yes |

**4/4 prompts, 32/32 tokens.**

| item | value |
|---|---|
| reference | HF Qwen2-7B-Instruct f32 full-forward (no cache) |
| cache | `qwen_cache_t2z`, all 28 layers + head decoded from `.t2z` |
| wall p1 / p2 / p3 / p4 | **795.63 / 741.94 / 754.80 / 751.92 s** |
| prefill | ~132 s for 5 tokens |
| decode | ~85–108 s/token |
| hardware | AMD Ryzen 9 7950X3D, 32 threads, CPU non-FPU; no GPU |
| T2Z1 T verify | **OK: 338 tensors, 7,071,135,232 params**, 225.16 s |
| direct layer 0 | **48/48 plane files exact** vs the container source cache |
| fresh cache | **1,357/1,357** weight/static files exact vs the source cache |

The direct result is recorded in
`/home/balrog/models/t2z/runs/direct_t2z_4prompts.json`.

## Baseline history

| lane | p1 | notes |
|---|---|---|
| `qwen_cache_gguf` chain | 8/8, wall 1015.73 s | matches llama.cpp on p1 |
| source cache `/tmp/opencode/qwen_cache` | 8/8, wall 1029.34 s | container's declared source |
| direct container cache `qwen_cache_t2z` | 8/8, wall 795.63 s | no pre-existing cache |
| direct container, four prompts | 4/4, 32/32 vs HF | full correctness gate |

## Reference boundary — the two models are not equivalent

The T2Z1 container is HF-derived. Its header declares:

```text
source = /tmp/opencode/qwen_cache
```

The llama.cpp reference is a different materialization (`Q5_K_M` GGUF). It is
not numerically equivalent to the HF f32 model:

- **p4:** a fresh llama.cpp run reproduces
  `9255 13 220 50404 57218 54623 43268 99659` (" cold. 选择与画线部分")
  with top logits around 14–30. That is not a near-tie.
- The HF f32 model produces `9255 13 576 14002 315 4937 374 6301`
  (" cold. The opposite of fast is slow"). The direct T2Z1 chain matches HF.
- The `qwen_cache_gguf` chain matches llama.cpp on p1 and p4, but not on p2
  or p3. It is **not** a 4/4 llama.cpp lane.
- The handoff’s 4/4, 32/32 result is the HF reference result. The earlier
  statement that it was verified against llama.cpp conflated the two models.

For PyTorch parity, HF f32 is the correct reference. If llama.cpp parity is
required, the T2Z1 container must be built from the exact GGUF model and the
GGUF cache chain must be debugged on p2/p3; that is a separate model-lane
question, not a T2 arithmetic defect.

## What is running

This is the existing geometric chain, not PyTorch:

- Jotnar layer/head listings (`layer0-t2.asm`, `head-t2.asm`).
- Compiled non-FPU C binaries (`build_kv_prefill`, `build_kv_dec5..11`,
  `build_qwen_head`, `build_head_s1`) built from those listings.
- `CONFIG t2 30`, `bridge_f 30`, CPU non-FPU path; no GPU.
- Weight planes decoded from `qwen2-7b.l2.t2z` by the Rust `crates/t2z`
  reader into `qwen_cache_t2z`.
- Python is test-only glue for file I/O and token sampling; the arithmetic is
  the generated C from the listing.

Artifacts under `/home/balrog/models/t2z`:

```text
t2z/
  qwen2-7b.l2.t2z              9.39 GB  T codec (source of truth)
  qwen2-7b.source.l2.t2z      10.11 GB  S codec
  qwen2-7b.q5km.t2z            5.445 GB GGUF repack
  graphs/                     model.jotnar, layer0-t2.asm, head-t2.asm
  prompts_gguf/               p1–p4 prompt embeddings
  llama_greedy_*              llama.cpp references
  runs/
    direct_t2z_4prompts.json  direct 4/4 HF result
    p1_t2z_n8.json ...        per-prompt direct results
  runtime/
    qwen_cache_t2z/           42 GB fresh cache decoded from the container
    qwen_cache_gguf/          45 GB GGUF→T2 materialized cache
    build_kv_*                 compiled layer/prefill/decode binaries
    build_qwen_head, build_head_s1
    gguf_embed_f32.npy
```

## Correctness boundaries

- **Verified:** direct T2Z1 4/4 prompts, 32/32 tokens against HF f32.
- **Verified:** the container's 338-tensor T2 planes against
  `/tmp/opencode/qwen_cache`; the Rust reader's layer 0 is 48/48 plane files
  exact; the fresh cache is 1,357/1,357 weight/static files exact.
- **Verified in the handoff:** T L2 338/338 planes, S L2 339/339 source bits,
  S→T ALL EXACT, GGUF repack exact, GGUF→T2 max error 2.135e-7.
- **Not verified:** a Jotnar certificate for the full chain; a C dequant
  cross-check; llama.cpp parity across p1–p4.
- **Reference boundary:** f16 KV flips p2/p3 near-ties; f32 KV matches HF.
- **Performance:** this is the correctness baseline, not a speed target.
  ~85–108 s/token decode; CPU-only non-FPU C.

## Next correctness steps

1. **Durable verification:** run the T2Z1 `verify` path against the durable
   containers and record hashes.
2. **Model-lane decision:** use HF f32 as the canonical reference for PyTorch
   parity, or repack the exact GGUF model and pursue llama.cpp parity
   separately.
3. **Then performance:** measure the same prompts against PyTorch and
   llama.cpp, then choose the T2 GPU vs F-compute lane.
