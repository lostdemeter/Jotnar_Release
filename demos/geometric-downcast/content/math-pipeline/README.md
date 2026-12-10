# Math pipeline — LLM formalizes, kernel computes, gate on the value

`llm/tools/frame_math_pipeline.py`; kernel reference `frame_carry_scan.py`.
Artifacts: `pipeline_<model>.json`, `log_pipeline.txt`.

    natural language --(LLM)--> expression --(exact kernel)--> value --(exact gate)--> pass/fail

20 word problems with integer answers, the expression **not** given, graded by executing the
emitted expression and comparing to the true value. Never graded by the model's stated answer.

## Result

| | Qwen-7B | Qwen-1.5B |
|---|---:|---:|
| parse rate | 1.00 | 0.90 |
| **pipeline accuracy** | **0.95** | **0.70** |
| given parsed | 0.95 | 0.78 |
| direct answer accuracy | 0.85 | 0.65 |
| **delta (pipeline − direct)** | **+0.10** | **+0.05** |
| paired both / only-pipeline / only-direct / neither | 17 / 2 / 0 / 1 | 9 / 5 / 4 / 2 |

**Kernel error: 0 by construction** — the exact evaluator is 20000/20000 on random operands up to
6×6 digits (`frame_carry_scan.py --arith`). So the pipeline's accuracy *is* the formalization rate;
arithmetic contributes no error at all.

## Every remaining error is interpretation, not computation

Qwen-7B, the single miss:

> "Three consecutive integers sum to 72. What is the largest?" → `print(24)` — the *middle* integer.

Qwen-1.5B misses:

| problem | emitted | value | true | error kind |
|---|---|---:|---:|---|
| tank 120 L, 15% full | `print(120 * 0.85)` | 102 | 18 | wrong reading of "15% full" |
| 350 km at 8 L/100 km | `print(350/2.8)` | 125 | 28 | wrong unit relation |
| consecutive integers, largest | `print(72/3)` | 24 | 25 | off-by-one in the model, not the kernel |
| 5 workers / 50 workers | `500\nprint(100)` | 100 | 500 | two prints (ambiguous), wrong derivation |
| book 288 pages @ 12/day | *(empty)* | – | 24 | no expression |
| recipe 4 → 10 people | *(empty)* | – | 750 | no expression |

Not one failure is an arithmetic failure. They are all *formalization*: which operation, which
quantity, which of the three consecutive integers.

## What this establishes

1. **The exact half is exact.** A bilinear form over digits plus a carry scan reproduces `a*b`
   perfectly and generalises by length. There is no precision issue to solve; there is a
   representation to *use*.
2. **The soft half is where the LLM is, and it is measurable.** 0.95 for the 7B, 0.70 for the
   1.5B, with a parse rate that separates "no expression" from "wrong expression".
3. **The gate is objective exactly up to formalization.** Given the expression, the pass/fail is
   arithmetic truth. Given only the natural language, the pass/fail includes an interpretation.
   That is the precise location of the boundary, and it is not movable by more steering.

## Caveats

- 20 problems, one prompt format, greedy, two models. The 7B's 0.95 is one item away from 1.00 —
  read it as "high", not "0.95 ± small".
- The battery is written to have integer answers and unambiguous arithmetic; the residual is
  mostly lexical ("largest"), which is the point, but a larger and more varied set would be needed
  to estimate the formalization rate for real use.
- `code` parsing is line-based; multi-print outputs are flagged ambiguous rather than guessed.

## Reproduce

```
python llm/tools/frame_math_pipeline.py --model qwen25-7b-instruct
python llm/tools/frame_math_pipeline.py --model qwen25-1.5b-instruct
python llm/tools/frame_carry_scan.py --arith target/arith/arith_qwen25-7b-instruct.json
```
