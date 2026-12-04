# Freeze — `qwen7b-fp32-head-v1`

Status: 2026-12-03. Frozen known-good fast lane: **fp16 Qwen2-7B body + fp32
final logits**, full-forward, greedy. Tag `qwen7b-fp32-head-v1` points at the
commit containing this file.

This is the lane that passed the held-out and batch/order stress tests. It is
frozen so later work (KV cache, geometric speedups) can be measured against a
fixed reference.

## Exact configuration

| item | value |
|---|---|
| model | Qwen2-7B-Instruct, HF snapshot `f2826a00ceef68f0f2b946d945ecc0477ce4450c` |
| body dtype | fp16 (`torch.float16`) |
| checkpoint size | ~15.3 GB VRAM |
| final projection | **fp32**: `h.float() @ lm_head.weight.float().T` (+ bias) |
| protocol | **full-forward** (`use_cache=False`), greedy |
| padding | left padding, explicit `attention_mask` and `position_ids` |
| toolchain | Python 3.12, torch `2.14.1+cu130`, transformers `5.18.0` |
| hardware | RTX 3090 Ti 24 GB |
| peak VRAM | **17.87 GB** |
| fallback | none |

The only change from the original fp16 lane is that the final logits are not
re-quantized to fp16. The head is 2.18 GB in fp32; the body stays fp16 and at
native tensor-core speed.

```python
out = model.model(input_ids, attention_mask=mask, position_ids=pos)
h = out.last_hidden_state[:, -1].float()
logits = h @ lm_head.weight.float().T      # + bias if present
token = logits.argmax(-1)
```

## Frozen results

| gate | result |
|---|---|
| p1–p8 × 128 tokens vs f32 gold | **128/128, 8/8** |
| rerun determinism | byte-identical tokens |
| 12 held-out prompts × 128, b=12 / b=1 / reversed | **12/12 in all three** |
| teacher-forced, 1536 decisions | **0 wrong, 0 wrong-certified** |
| 4 held-out × 256, b=4 / b=1 / reversed | **4/4 in all three** |
| teacher-forced, 1024 decisions | **0 wrong, 0 wrong-certified** |
| sub-ulp ties (f32 margin < fp16 ulp) | **5/5 resolved**: h12:20 0.0051, h07:49 0.0102, h01:78 0.0133 |
| margin census, no wrong at any eps | 0.005, 0.01, 0.02, 0.05, 0.1 |

Reference: HF **f32 full-forward** (CPU, greedy). The exact T2 lane remains the
guaranteed reference; it was not run at 256 tokens.

## Artifacts

| file | sha256 |
|---|---|
| `fp32_head_lane.py` | `576f9b061833d1bd7497749ba880d546961df5bb0f13f18688597d92967726e5` |
| `stress_fp32_head.py` | `b014b4f504cfa592471de5a40cf966a4dc908662c156d303d9f45e71d2873405` |
| `margin_guard.py` | `c6d930c782140e461f46de96c3e928f7772a89ec99f5337ec9f11757efd7e06c` |
| `MARGIN_GUARD.md` | `acae8bb290e35ef0e5b4364fa7b58e57c81885518a82a07bf28b4c982e4db44a` |
| `STRESS_FP32.md` | `3d782b4f6d7c2c3b00420ba3baeb46d3ebe285777b2724136f9d0e708a2da5de` |

Run artifacts (not in the repo): `/tmp/opencode/jobs/guard/`,
`/tmp/opencode/jobs/stress/`, `/tmp/opencode/jobs/drift/`.

## Reproduce

```bash
export CPATH=$HOME/.local/pydev/include/python3.12:$HOME/.local/pydev/include
export CPLUS_INCLUDE_PATH=$CPATH
export TRITON_CACHE_DIR=/tmp/opencode/triton_cache

# 8-prompt, 128-token gate
python3 bridge/qwen7b-l0-mlp/fp32_head_lane.py --n 128

# held-out stress (f32 gold is CPU-bound, ~22 min for 12x128)
python3 bridge/qwen7b-l0-mlp/stress_fp32_head.py --n 128

# 256-token stress (4 prompts, ~28 min gold)
python3 bridge/qwen7b-l0-mlp/stress_fp32_head.py \
  --n 256 --prompts h01,h05,h10,h12
```

## Scope and caveats

- Frozen: this full-forward lane, on this model and toolchain, at batch sizes
  and horizons tested (≤12, ≤256).
- Not frozen: the **KV-cache path**, the exact T2 bridge, sampling, and any
  speed work. Those may change without moving this tag.
- The fp16 **body** can still in principle flip a decision below its own error
  (~2e-3); none occurred. The margin guard is the monitor; exact T2 is the
  fallback of record.
- Full-forward cost grows with the horizon (~190–211 ms/step at b=12×128,
  ~121 ms/step at b=4×256). Tokens/s at short horizons is not a 256-token
  number.
- "Close to HF tokens/s" is a target, not a result of this freeze. The frozen
  lane is the fidelity baseline the speed work must match.
