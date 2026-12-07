# Freeze — `qwen7b-cache-resid-v1`

Status: 2026-12-03. Frozen no-fallback fast lane: **manual KV cache, fp16
matmuls, fp32 residual stream + fp32 RMSNorm, fp32 final logits, fp16 KV
cache**, greedy. Tag `qwen7b-cache-resid-v1` points at the commit containing
this file.

This is the v2 fast lane. It keeps the 15 GB checkpoint and cache speed, and
matches the f32 full-forward gold without a fallback.

## Exact configuration

| item | value |
|---|---|
| model | Qwen2-7B-Instruct, HF snapshot `f2826a00ceef68f0f2b946d945ecc0477ce4450c` |
| weights / matmuls | fp16 |
| residual stream | **fp32** adds + fp32 RMSNorm |
| final projection | **fp32** `h.float() @ lm_head.weight.float().T` |
| KV cache | **fp16** (`DynamicCache`), manual incremental loop |
| protocol | greedy, manual cache (not HF `generate`) |
| toolchain | Python 3.12, torch `2.14.1+cu130`, transformers `5.18.0` |
| hardware | RTX 3090 Ti 24 GB |
| peak VRAM | 17.5–17.8 GB |
| fallback | **none** |

Per layer:

```python
h32 = hidden_states.float()
x = self.input_layernorm(h32).half()
attn, _ = self.self_attn(x, ...)         # fp16 matmuls
h32 = h32 + attn.float()
x = self.post_attention_layernorm(h32).half()
mlp = self.mlp(x)                        # fp16 matmuls
h32 = h32 + mlp.float()
return h32
```

## Frozen results (against f32 full-forward gold)

| gate | result |
|---|---|
| p1–p8 × 128 | **8/8** (was 7/8 without the fp32 residual) |
| 12 held-out × 128, batch / b=1 / reversed | **12/12 in all three** |
| 4 held-out × 256, batch / b=1 / reversed | **4/4 in all three** |
| teacher-forced, 12×128 | **0 wrong**, 0 uncertified at `eps=0.005` |
| teacher-forced, 4×256 | **0 wrong**, 0 uncertified at `eps=0.005` |
| rerun determinism | byte-identical |
| peak VRAM | 17.5–17.8 GB |

The p6:122 cache flip moves from margin `0.0021` (baseline) to `0.00745`
(fp32 residual) and picks the gold token.

## Speed (b=8, greedy, includes prefill)

| lane | 32 tok | 64 tok | 128 tok |
|---|---:|---:|---:|
| frozen v1 (full-forward, fp32 head) | 178 | 112 | 67 |
| **frozen v2 (cache + fp32 residual)** | **362** | **361** | **362** |

- v2 is **~5.4× v1** at the 128-token horizon and **~82%** of the earlier
  HF-native cache throughput (~442 tok/s).
- The fp32 residual costs ~1% versus the fp16-residual cache.

## Precision findings (why this is the fix)

| mode (b=8, 128 tok) | match | tok/s |
|---|---|---:|
| baseline (fp16 residual, fp16 KV) | 7/8 | 305 |
| **fp32 residual** | **8/8** | **304** |
| fp32 KV only | 6/8 | 286 |
| both | 8/8 | 285 |

The residual stream is necessary and sufficient. fp32 KV alone does not fix the
flips and costs ~6%. A b=1 probe cannot see the b=8 flip; the production batch
is the gate.

## Artifacts

| file | sha256 |
|---|---|
| `precision_probe.py` | `27828f8898c4124f018b96816e25ac9a89557338d205cedc2f42fb95909c0de2` |
| `precision_lane.py` | `f7b5b3963e620a1a4dc024a680618999b6b410a6e0888dedd68251aa97c3ea34` |
| `stress_cache_precision.py` | `d5a01364f0e9d43fe0e68ab0dc08b4caf2a7598ee084638a36cfe2cd35da1db3` |
| `throughput_bench.py` | `45d39447037daacc4dc762b2c2ce5be545970b76d6d48db49c5a8bedca2e5f3b` |
| `CACHE_PRECISION.md` | `396d254c0f8d39ea9c1ecf535c788ac19a3c67df32e69fbfa5630e2296d9657a` |

Run artifacts: `/tmp/opencode/jobs/precision/`,
`/tmp/opencode/jobs/stress/stress_cache_fp32_resid_n*.json`.

## Reproduce

```bash
export CPATH=$HOME/.local/pydev/include/python3.12:$HOME/.local/pydev/include
export CPLUS_INCLUDE_PATH=$CPATH
export TRITON_CACHE_DIR=/tmp/opencode/triton_cache

# 8-prompt, 128-token gate, fp32 residual
python3 bridge/qwen7b-l0-mlp/precision_lane.py --mode fp32_resid --n 128

# held-out stress (reuses the cached f32 gold)
python3 bridge/qwen7b-l0-mlp/stress_cache_precision.py --n 128 --mode fp32_resid
python3 bridge/qwen7b-l0-mlp/stress_cache_precision.py --n 256 --mode fp32_resid

# lean throughput
python3 bridge/qwen7b-l0-mlp/throughput_bench.py --mode fp32_resid
```

## Scope and caveats

- Frozen: this lane, this model/toolchain, batch ≤ 12, horizon ≤ 256, greedy.
- Not frozen: larger prompt sets, longer horizons, sampling, and the exact T2
  bridge.
- The manual cache is not HF `generate`; `generate` is a different, less
  faithful path.
- The fp32 residual is a precision change, not a decision patch. Exact T2
  remains the guaranteed reference.
- v1 (`qwen7b-fp32-head-v1`) remains the full-forward lane; v2 is the cache
  lane.
