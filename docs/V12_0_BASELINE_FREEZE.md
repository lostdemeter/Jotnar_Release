# v12.0 — geometric correctness baseline and performance target

Status: frozen 2026-12-05.

| field | value |
|---|---|
| baseline | **v12.0** |
| tag | **`qwen7b-geometric-v12.0`** |
| code state | `862a598` plus this freeze commit |
| model | Qwen2-7B-Instruct |
| correctness reference | HF f32 full-forward (no cache) |
| performance reference | HF fp16 + manual KV cache, 3090 Ti |

## Correctness

The model source is `qwen2-7b.l2.t2z`. All 28 layers and the head were decoded
from the container by the Rust `crates/t2z` reader into `qwen_cache_t2z`; no
pre-existing cache was used for the gate.

**4/4 prompts, 32/32 tokens vs HF f32.**

| prompt | tokens |
|---|---|
| p1 | `12095 13 1084 374 279 1429 94451 3283` |
| p2 | `32671 563 624 52854 16032 198 28867 13334` |
| p3 | `21718 13 1084 374 1083 279 7772 3283` |
| p4 | `9255 13 576 14002 315 4937 374 6301` |

Walls: **795.63 / 741.94 / 754.80 / 751.92 s**; total **3044.29 s**;
decode **85–108 s/token**; aggregate **0.01051 tok/s**. CPU-only non-FPU.

The llama.cpp `Q5_K_M` reference is a different model materialization. It
diverges on p4 with high confidence and the GGUF cache chain also fails p2/p3.
HF f32 is the canonical reference for PyTorch parity. See
`docs/V12_CORRECTNESS_BASELINE.md`.

## Performance target

Measured on the same machine (RTX 3090 Ti, torch 2.14.1+cu130,
transformers 5.18.0):

| lane | 32 tok | 64 tok | 128 tok |
|---|---:|---:|---:|
| HF fp16 cache, fp32 head (B=8) | **307 tok/s** | **308** | **303** |
| HF fp16 cache, fp16 head (B=8) | 330 tok/s | 330 | 328 |
| HF fp16 full-forward (B=8) | 135 tok/s | 92 | 56 |
| HF fp16 cache, fp32 residual (B=8) | 311 tok/s | 311 | 309 |

Prompt-level p1–p4, B=1, 8 new tokens: **7.17–7.24 ms/token** decode,
**0.080–0.124 s** total per prompt. Batch 4, 8 tokens: **228.3 tok/s**
aggregate, 7.88 ms/step, **4/4** token match. Peak VRAM **17.7 GB**.

The direct T2 chain is **~6,400× slower** than HF fp16 on p1 and **~21,700×**
slower on the four-prompt batch-4 comparison. That is the gap to close.

## Artifacts and hashes

| artifact | value |
|---|---|
| container | `/home/balrog/models/t2z/qwen2-7b.l2.t2z` |
| container sha256 | `09c778850a789a1bf8604eff230411d6fe4567e1280f1ee9177b8f8f7d92f102` |
| container size | 9,392,783,649 bytes |
| tensors / params | 338 / 7,071,135,232 |
| cache | `/home/balrog/models/t2z/runtime/qwen_cache_t2z` |
| cache files | 1,357 weight/static plane files |
| cache manifest sha256 | `8a953caa84e246cd79bd61ffb910656b28feb97c3bd9467dca776ad8bc89c7e1` |
| cache source match | 1,357/1,357 byte-exact |
| baseline JSON | `baselines/v12.0/baseline.json` |
| full store | `/home/balrog/models/t2z/baselines/v12.0/` |

## Hard rule

> **All actual geometric-model processing code must be authored as a Jotnar
> listing and emitted directly from that graph.**

Host code is limited to I/O, tokenization, orchestration, measurement, and
container reading. No hand-written model kernels. The emitted C/Rust/CUDA is a
build artifact, not the source of truth.

This applies to both performance lanes:

1. **Option 1 — T2 storage + F16/F32 compute.** Weights remain T2Z1; the
   boundary decodes to F16/F32 and the matmuls run on tensor cores. Agreement
   claims are required. The graph is still a Jotnar listing.
2. **Option 2 — exact T2 GPU kernels.** The graph stays T2 end to end; CUDA/HIP
   lowerings for RMSNORM, ROTARY, ARGMAX, and fused attention must be added and
   parity-gated.

## Boundaries

- Correctness is established for this model/reference only: Qwen2-7B-Instruct
  HF f32, greedy, 4 prompts, 8 tokens.
- No Jotnar certificate is claimed for the full chain yet.
- The token embedding table is not in this 338-tensor container; the test
  harness still reads `gguf_embed_f32.npy`.
- Performance is the CPU non-FPU reference, not the optimized lane.
- llama.cpp parity is a separate model lane, not a defect in the T2 chain.

## Next

1. Author the Option 1 forward pass as a Jotnar listing and emit it directly.
2. Gate it against the v12.0 HF f32 tokens and the v12.0 HF fp16 performance
   numbers.
3. Then build the exact T2 GPU lane (Option 2) and gate it by T2 parity.
