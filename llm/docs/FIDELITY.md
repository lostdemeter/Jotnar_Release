# Conversion fidelity — Qwen2.5 family

The instrument is `llm/tools/model_logits.py` (MCP: `model_logits`). It serves
the prefill graph's `LOGITS` stream as f32 and compares the next-token
distribution against transformers on the same checkpoint.

Per prompt it reports top-1 agreement, top-5 overlap, max/mean absolute logit
difference, and KL(HF ‖ ours). The gate is: all top-1 match, worst max-abs
≤ 0.02, mean KL ≤ 0.01.

## Method

- Source: Qwen2.5 safetensors (bf16 checkpoints), converted to f16 streams,
  `qk_permute=True` (HF half-split → adjacent pairs), lean layout.
- Our side: decode artifact (IPC weight export) + `logits1024` prefill serving
  f32 `LOGITS`, one frame per prompt, last prompt position.
- Reference: `transformers` on the same checkpoint, one forward per prompt.
- Prompts (8): France, quick brown fox, 1–5, fibonacci, water, 1492, hot/cold,
  once upon a time.

## Table 1 — reference bf16 (checkpoint dtype, fits every size)

| model | signature | top-1 | top-5 | worst max-abs | mean abs | mean KL | elapsed |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen2.5-1.5B | `qwen2:1536/12/2/128:i8960:v151936:l28:rope1e6:bias:tied` | 1.0 | 1.0 | 0.685 | 0.0451 | 1.8e-3 | 51.5 s |
| Qwen2.5-3B | `qwen2:2048/16/2/128:i11008:v151936:l36:rope1e6:bias:tied` | 1.0 | 1.0 | 0.571 | 0.0444 | 5.5e-4 | 106.7 s |
| Qwen2.5-7B | `qwen2:3584/28/4/128:i18944:v152064:l28:rope1e6:bias:untied` | 1.0 | 1.0 | 0.602 | 0.0996 | 5.7e-4 | 241.2 s |

## Table 2 — reference fp32 (exact for a bf16 checkpoint)

| model | top-1 | top-5 | worst max-abs | mean abs | mean KL | elapsed |
|---|---|---:|---:|---:|---:|---:|
| Qwen2.5-1.5B | 1.0 | 1.0 | 1.60e-2 | 1.61e-3 | 1.06e-6 | 13.1 s |
| Qwen2.5-3B | 1.0 | 1.0 | 1.24e-2 | 1.50e-3 | 5.36e-7 | 29.5 s |
| Qwen2.5-7B | — | — | — | — | — | fp32 needs ~28 GB; host RAM is 28 GB, so not run |

## Interpretation

- **Decisions are preserved across the family.** Top-1 and top-5 are 1.0 for
  every size and both reference dtypes.
- **KL is tiny.** ≤ 2e-3 with a bf16 reference, ≤ 1e-6 with fp32.
- **Absolute differences are dominated by the reference dtype.** bf16 has a
  7-bit mantissa while our f16 streams have 10; comparing to bf16 injects
  weight-rounding error that the conversion did not create. fp32 represents
  the bf16 checkpoint exactly and is the correct reference; it yields a
  ~1.5e-3 mean floor.
- **Resolution floor for experiments:** at the fp32 reference, a logit change
  must exceed roughly 1e-2 worst / 1.5e-3 mean / 1e-6 KL to be distinguishable
  from conversion noise. Any merge, prune, or edit smaller than that is not
  measurable with this instrument.
- **7B's reference is bf16 on this host.** Its table row is therefore a
  lower-bound quality comparison, not the strict floor. A 48 GB host would let
  fp32 run for the 7B and complete Table 2.

## Reproduce

```sh
python llm/tools/model_logits.py WORK --snap SNAPSHOT \
  --prompts prompts.json --dtype float32 --topk 5
```

The `logits1024` artifact is built once per work dir under
`runs/agent-logits1024`; `--rebuild` refreshes it.
