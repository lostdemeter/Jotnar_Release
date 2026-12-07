# Jotnar LLM lane (Qwen2-7B)

This tree is the Jotnar-native Qwen2-7B runtime and harness merged onto the
Jotnar release (upstream `7dcd48f`). It is the second LLM lane; the first is
the Rust llama.cpp agent in `crates/jotnar-agent-rs` (v11).

## What runs

- A Jotnar graph for the model: `MATMUL_F16`, `QWEN_ATTN` (flash prefill),
  `QWEN_ATTN_KV` (GQA decode), `KV_STORE/KV_APPEND`, `ADD_BIAS`,
  `QWEN_LAYER` (cooperative fused decode), `RMSNORM`, `ROPE`, `SLICE`,
  `GATHER`, `SWIGLU`, `ARGMAX`.
- CUDA and HIP backends, with f16 weights, f16 KV, f32 activations.
- A resident service + Python agent harness (tokenizer, prompt loop, tools,
  task suite).

## Current release numbers

| lane | GPU | suite | wall | tok/s |
|---|---|---|---:|---:|
| CUDA v3.2 | RTX 3090 Ti | 16/16 | 481.7 s | 23.15 |
| HIP v2.6 | RX 7900 XTX | 16/16 | 430.4 s | 25.91 |

HIP v2.6 is 0.894× the CUDA wall and 0.970× per generated token. Prefill is
at parity (403/1088 vs 378/1077 ms). The long-context decode is faster than
the CUDA lane (38.2 vs 47.8 ms at L=2000).

## Data policy

No model weights, KV caches, or generated artifacts are in git. The work
directory (default `~/.cache/jotnar/llm`) holds:

```text
model_f16_io/     per-layer f16/f32 streams (L0_WQ ... R, HEAD)
decode_io/        merged WQKV/WGU/BQKV, KC/VC, X/POS/LEN, R, HEAD
embed_f32.npy     token embedding table [vocab, hidden]
runs/             built Jotnar artifacts
```

## Conversion

`llm/tools/convert_model.py` reads sharded HF safetensors or a GGUF file and
writes the runtime layout. The transform is not a plain transpose:

- `WQ = permute_out(q_proj * head_dim^-0.5).T` (interleaved RoPE + the
  attention scale; the decode kernel does not apply the scale).
- `WK = permute_out(k_proj).T`; `WV/WO/WUP/WGATE/WDOWN/HEAD = W.T`.
- `BQ = permute_1d(q_bias * scale)`; `BK = permute_1d(k_bias)`; `BV = v_bias`.
- `embedding = embed_tokens [vocab, hidden]`.

Safetensors is exact f16 (bf16→f16). GGUF is dequantized, so a quantized GGUF
carries quantization error; use it for the v11 lane or when f16 safetensors is
not available.

Validation against the existing 14 GB runtime cache (`model_f16_io`):

| file | max abs | note |
|---|---:|---|
| `WQ` | 0 | exact |
| `WK/WV/WO/WUP/WGATE/WDOWN` | 5.96e-08 | 1 f16 ULP (old T2 round-trip) |
| `LN1/LN2` | 3–6e-08 | 1 ULP |
| `BQ/BK/BV` | 4.8e-07 / 1.5e-05 / 1.2e-07 | 1 ULP / T2 round-trip |

The GGUF Q5_K_M path is structurally correct; its per-layer max is the
quantization error (e.g. `WDOWN` 0.024), not a layout error.

## Layout

The merge currently keeps the harness under `bridge/qwen7b-l0-mlp/` and the
generators under `scripts/`. The curated move is:

```text
llm/runtime/   backend, service, prompt loop, agent tasks, protocol, paths
llm/gen/       decode/prefill/merged generators, kv_common
llm/bench/     frame + GEMV benches, model check, build script
llm/tools/     convert_model.py, setup_model.py
llm/listings/  canonical decode/prefill/H1 listings
llm/freezes/   HIP v1.0-v2.6 and CUDA v1-v3.2 records
llm/docs/      AUDIT, GEMM16, GEMV, ATTN, PROFILE, JOTNAR_BACKEND
```

## Requirements

`llm/requirements.txt` covers the converter and the Jotnar client
(`numpy`, `safetensors`, `ml_dtypes`, `huggingface_hub`, `gguf`,
`transformers`, `tokenizers`). The HF reference lane additionally needs
`torch`.

## Next

1. Move the canonical runtime/gen/bench/docs into this tree and make all paths
   honor `JOTNAR_LLM_WORK` + `JOTNAR_REPO`.
2. `llm/tools/setup_model.py`: detect the model, download if missing,
   convert, build, and run the H1 + task smoke.
3. Test the full download → convert → load → harness → output pipeline with no
   pre-existing cache.
