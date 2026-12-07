# Cache precision — fp32 residual is the correct fix

Status: 2026-12-03. Goal: cache speed with matching f32-gold accuracy and
**no fallback**. Two precision ideas were measured:

1. **fp32 residual stream** — fp16 matmuls, fp32 residual adds + fp32 RMSNorm,
   fp32 head, fp16 KV.
2. **fp32 KV cache** — custom attention with fp32 Q/K/V, fp32 cache, fp32
   attention, fp16 residual.

Result: **the residual stream is the necessary and sufficient fix.** fp32 KV
alone does not fix the cache flips (and can add one). With the residual fix the
cache lane is **8/8 @128**, **12/12 held-out @128**, **4/4 @256**, batch/order
invariant, at **362 tok/s** — no fallback.

## b=8 gate (p1–p8, 128 tokens, fp32 head)

| mode | match | first divergence | tok/s (instrumented) |
|---|---|---:|---:|
| baseline (fp16 residual, fp16 KV) | 7/8 | p6:122 | 305 |
| **fp32 residual** | **8/8** | — | **304** |
| fp32 KV only | 6/8 | p6:122, p7:94 | 286 |
| both | 8/8 | — | 285 |

- The baseline p6:122 flip has margin `0.0021`; with the fp32 residual it is
  `0.00745` and picks the gold token.
- The residual fix costs ~1% throughput; fp32 KV costs ~6% and does not fix the
  problem by itself.

### A b=1 probe is not the gate

An early probe at b=1 showed 4/4 for every mode. The p6:122 flip is
**batch-dependent** (the fp16 body rounds differently at b=8), so the precision
gate must run at the production batch. All numbers above are b=8.

## The fix

In each decoder layer:

```python
h32 = hidden_states.float()              # fp32 residual stream
x = self.input_layernorm(h32).half()     # fp16 matmul input
attn, _ = self.self_attn(x, ...)         # fp16 matmuls
h32 = h32 + attn.float()                 # fp32 residual add
x = self.post_attention_layernorm(h32).half()
mlp = self.mlp(x)                        # fp16 matmuls
h32 = h32 + mlp.float()                  # fp32 residual add
return h32
```

The final norm is fp32, and the logits are `h.float() @ lm_head.float().T`.
Weights and matmuls stay fp16; only the residual accumulation and norms are
fp32. The KV cache stays fp16 — that is enough.

## Held-out stress (fp32 residual, fp32 head)

| set | batch | b=1 | reversed | teacher-forced |
|---|---:|---:|---:|---|
| 12 held-out × 128 | **12/12** | **12/12** | **12/12** | 0 wrong, 0 ≥ 0.005 |
| 4 held-out × 256 | **4/4** | **4/4** | **4/4** | 0 wrong, 0 ≥ 0.005 |

Margin census (teacher-forced):

| eps | 12×128 uncertified / wrong | 4×256 uncertified / wrong |
|---:|---:|---:|
| 0.005 | **0 / 0** | **0 / 0** |
| 0.01 | 1 / 0 | 1 / 0 |
| 0.02 | 5 / 0 | 2 / 0 |
| 0.05 | 14 / 0 | 7 / 0 |

At `eps=0.005` **every token is certified** on both sets, and none is wrong.
The guard is no longer needed for correctness; it remains a monitor.

## Throughput (b=8, greedy, includes prefill)

| lane | 32 tok | 64 tok | 128 tok | accuracy @128 |
|---|---:|---:|---:|---|
| full-forward, fp32 head (frozen v1) | 178 | 112 | 67 | 8/8 |
| cache, fp16 residual, fp32 head | 366 | 366 | 364 | 7/8 |
| **cache, fp32 residual, fp32 head** | **362** | **361** | **362** | **8/8** |
| HF native cache (earlier) | — | — | ~442 | — |

- **362 tok/s at 128 tokens** with matching accuracy and no fallback.
- That is **~82% of the earlier HF-native throughput**, and **5.4×** the frozen
  full-forward lane at the same horizon.
- Peak VRAM 17.5–17.8 GB.

## Caveats

- Finite sets (p1–p8, 12 held-out @128, 4 @256), one model, greedy, b ≤ 12.
- The manual cache is not HF `generate`; `generate` remains a different,
  less faithful path.
- The custom fp32-KV attention needed an explicit causal mask in transformers
  5.18 (the model can return `attention_mask=None` and rely on `is_causal`);
  the fp32-KV numbers above are after that fix.
- Exact T2 remains the guaranteed reference. The fp32 residual changes
  precision, not the decision rule; it is not a fallback.
- The frozen tag `qwen7b-fp32-head-v1` is still the full-forward lane. This
  cache lane is a candidate **v2** pending a freeze decision.

## Artifacts

- `precision_probe.py` — b=1 diagnostic and the two patches.
- `precision_lane.py` — b=8 cache lane per mode.
- `stress_cache_precision.py` — held-out / b=1 / reversed / teacher stress.
- `throughput_bench.py` — `--mode fp32_resid` for the lean throughput.
- `/tmp/opencode/jobs/precision/`, `/tmp/opencode/jobs/stress/stress_cache_fp32_resid_n*.json`
