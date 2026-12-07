# Agent-suite profile: where the wall goes

Status: 2026-12-07. Diagnostic for v2.5.1; the fix is v2.6.

The suite's tok/s is `tokens / total wall`, not a decode-only rate. The
instrumented service (v2.5.1, 509.5 s) decomposes as:

| component | s | share |
|---|---:|---:|
| model decode | 368.7 | 72.4% |
| model prefill | 51.9 | 10.2% |
| per-task startup | 85.0 | 16.7% |
| tools / agent / parsing | 3.9 | 0.8% |
| **wall** | **509.5** | 100% |

- **decode**: 11,136 steps, 33.1 ms/token, average context **1,158**
  (max 2,057). The short-context frame is 24.9 ms; the suite is long-context.
- **prefill**: 73 calls, 711 ms average, average prompt 1,000 tokens.
- **startup**: 5.3 s/task. `prompt_loop.py` imported torch, transformers,
  `precision_probe`, `sample_text`, then `AutoTokenizer`, before `t_start`.
- **tools**: <1%. The agent loop is not the cost.

## Three different tok/s numbers

| measurement | rate |
|---|---:|
| suite wall | 22.0 |
| model only (decode+prefill) | 26.7 |
| decode only at avg L=1,158 | 30.2 |
| short-context decode, HIP (L=0, 24.9 ms) | 40.2 |
| short-context decode, CUDA (L=0, 18.2 ms) | 54.9 |

The "57" was the CUDA short-context decode-only number. The suite cannot
reach it: the weights are 14.2 GB read per token, so the practical 570 GB/s
floor is 24.9 ms (40 tok/s) even at L=0, and the suite averages L=1,158.

## Fix (v2.6)

- `model_paths.py`: `SNAP` without torch/transformers.
- `prompt_loop.py`: lazy HF imports; the Jotnar client decodes with
  `tokenizers.Tokenizer.from_file(SNAP/tokenizer.json)` (the service owns
  encoding); `sample_text` only in queue mode; the HF `generate_stream`
  imports torch/`pos_ids` at call time.
- `jotnar_agent_service.py`: import `SNAP` from `model_paths`.
- `jotnar_backend.py`: optional profile counters (decode/prefill seconds,
  context lengths) in `stats()`.

Measured on mintsession2: `import prompt_loop` **4.99 s → 0.03 s**;
per-task startup **5.3 s → ~0.4 s**.

## Result

v2.6: **430.4 s / 25.91 tok/s**, startup **6.7 s**. The model is unchanged
(same listings, same agreement classes), and the suite is now **faster than
CUDA v3.2 on the wall** (430.4 vs 481.7 s) and per generated token
(38.00 vs 39.16 ms).
