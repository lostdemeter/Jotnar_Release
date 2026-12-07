# Jotnar 3.0.0

**The Jotnar-native Qwen2-7B lane, merged onto the current release.**

This release brings the LLM work into the main tree: a Qwen2-7B-Instruct
runtime emitted by Jotnar, on CUDA and HIP, with a model converter and a
one-command setup.

## Highlights

- **Qwen2-7B as a Jotnar graph**: `MATMUL_F16`, `QWEN_ATTN` (flash prefill),
  `QWEN_ATTN_KV` (GQA decode), `KV_STORE/KV_APPEND`, `ADD_BIAS`,
  `QWEN_LAYER` (cooperative fused decode), `RMSNORM`, `ROPE`, `SLICE`,
  `GATHER`, `SWIGLU`, `ARGMAX`.
- **Two backends**: CUDA and HIP. HIP v2.6 on the RX 7900 XTX is 16/16 in
  430.4 s; CUDA v3.2 on the RTX 3090 Ti is 16/16 in 481.7 s. The release
  validation from a fresh work dir (CUDA) is **16/16 in 441.5 s / 25.11
  tok/s**.
- **`llm/tools/convert_model.py`**: sharded safetensors or GGUF to the
  runtime streams. It applies the interleaved-RoPE Q/K transform and the Q
  attention scale (`head_dim^-0.5`), and writes merged WQKV/WGU/BQKV.
  Validated against the existing 14 GB runtime cache: **WQ exact**, K/V/O/FFN
  within 1 f16 ULP, biases within 1e-5.
- **`llm/tools/setup_model.py`**: detect/download → convert → generate →
  build → `calc_explain`. Model data stays in `~/.cache/jotnar/llm`.
- **Core merge**: preserves CONCAT axis 0, the fixed-point scale tag, and the
  new payload representation. **122 library tests pass.**
- **Both lanes ship**: the Jotnar-native tree and the v11 llama.cpp Rust agent
  (`crates/jotnar-agent-rs`).

## Performance

| lane | GPU | suite | wall | tok/s |
|---|---|---|---:|---:|
| HIP `qwen7b-agent-jotnar-hip-v2.6` | RX 7900 XTX | 16/16 | 430.4 s | 25.91 |
| CUDA `qwen7b-agent-jotnar-v3.2` | RTX 3090 Ti | 16/16 | 481.7 s | 23.15 |
| **release HIP fresh** | RX 7900 XTX | 16/16 | **430.5 s** | **25.76** |
| **release CUDA fresh** | RTX 3090 Ti | 16/16 | **441.5 s** | **25.11** |

The release HIP lane is 2.5% faster than the release CUDA lane on the same
suite; model generation is 3% faster per token.

Long-context decode is faster than the CUDA reference (38.2 vs 47.8 ms at
L=2000); prefill is at parity (403/1088 vs 378/1077 ms).

## Converter validation

| file | max abs | note |
|---|---:|---|
| `WQ` | 0 | exact |
| `WK/WV/WO/WUP/WGATE/WDOWN` | 5.96e-08 | 1 f16 ULP (old T2 round-trip) |
| `LN1/LN2` | 3–6e-08 | 1 ULP |
| `BQ/BK/BV` | 4.8e-7 / 1.5e-5 / 1.2e-7 | 1 ULP / T2 round-trip |

GGUF is dequantized, so a quantized GGUF carries quantization error; use it
for the v11 lane or when f16 safetensors is unavailable.

## Validations

- **CUDA fresh work dir** (local snapshot): 28 layers converted, three
  artifacts built, full suite **16/16 in 441.5 s / 25.11 tok/s**; `WQ` exact,
  the rest within 1 f16 ULP of the old T2 cache.
- **Clean download** (fresh `HOME`/`HF_HOME`): the 15 GB Qwen2-7B-Instruct
  snapshot was downloaded, converted, built, and `calc_explain` passed (484
  tokens, 18.3 s).
- **HIP fresh `--no-per-layer` work dir** (mintsession2): **16/16 in 430.5 s /
  25.76 tok/s**; `calc_explain` 484 tokens, 16.5 s. The `--no-per-layer` mode
  writes the unmerged `WO/WDOWN/LN` into `decode_io` and skips the 14 GB
  per-layer tree.

See `llm/validation/README.md`.

## Data policy

No model weights, KV caches, or generated artifacts are in git. The work
directory defaults to `~/.cache/jotnar/llm`:

```text
model_f16_io/   per-layer f16/f32 streams (optional; --no-per-layer skips it)
decode_io/      merged WQKV/WGU/BQKV, WO/WDOWN/LN, KC/VC, R, HEAD, X/POS/LEN
embed_f32.npy   token embedding [vocab, hidden]
runs/           built Jotnar artifacts
```

## Known gaps

- The GGUF path is structurally validated but a full-suite GGUF run was not
  done; safetensors is the exact path.
- The HF (`QWEN_BACKEND=hf`) reference lane is not a working reference on this
  ROCm host (NaN).

## License

GPL-3.0-only (Rust implementation). The model is Qwen2-7B-Instruct
(Apache-2.0); weights are not distributed here.
