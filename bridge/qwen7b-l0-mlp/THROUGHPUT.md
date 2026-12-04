# Throughput — no fallback, b=8

Status: 2026-12-03. Greedy generation from the prompt, batch 8, including
prefill, RTX 3090 Ti. Accuracy is taken from the prior gated runs against the
f32 full-forward gold; this table measures speed only.

| lane | 32 tok | 64 tok | 128 tok | accuracy @128 |
|---|---:|---:|---:|---|
| **full-forward, fp32 head (frozen)** | **178 tok/s** | **112 tok/s** | **67 tok/s** | **8/8** |
| cache, fp32 head, no fallback | 366 | 366 | 364 | 7/8 (p6:122) |
| cache, fp16 head, no fallback | 389 | 388 | 389 | 6/8 (p6:98, p7:32) |

Per-step cost (ms/step, 8 sequences):

| lane | 32 | 64 | 128 |
|---|---:|---:|---:|
| full-forward, fp32 head | 45.0 | 71.1 | 118.6 |
| cache, fp32 head | 21.9 | 21.9 | 22.0 |
| cache, fp16 head | 20.6 | 20.6 | 20.6 |

## Reading

- **Matching accuracy, no fallback:** only the full-forward fp32-head lane
  qualifies. It is flat in accuracy but grows linearly in cost with the horizon
  (it recomputes the prefix every step): 178 → 112 → 67 tok/s at 32/64/128.
- **Cache:** fast and horizon-flat (364–389 tok/s, 83–88% of the earlier
  HF-native ~442 tok/s), but 6–7/8. The blockers are fp16 near-ties:
  p6:122 (0.0021, fp32 head) and p6:98/p7:32 (0.0, fp16 head).
- The two remaining levers for cache speed **with** matching accuracy and no
  fallback are precision, not scheduling: an fp32 residual stream / KV cache,
  or a compensated-fp16 residual. Neither is measured yet.
- The frozen tag `qwen7b-fp32-head-v1` is still the full-forward lane; nothing
  in this table changes it.

Artifact: `throughput_bench.py`.
