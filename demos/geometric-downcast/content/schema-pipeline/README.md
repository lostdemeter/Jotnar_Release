# Typed schema vs direct expression — structure helps exactly as far as the model can hold it

`llm/tools/frame_schema_pipeline.py`. Artifacts: `schema_<model>.json`; raw log
`../math-pipeline/log_schema.txt`.

The pipeline's residual is interpretation ("15% full", "largest", "8 L per 100 km"). This tests
whether making the quantities explicit reduces it:

| condition | prompt |
|---|---|
| **direct** | `{q}` → one line of Python |
| **schema** | `{q}` → `name = number` per quantity (unit in the name), then `answer = <expression>` |

Both are graded by **execution**, never by a stated answer. The battery is 20 items chosen to be
*hard for formalization*: percent base, unit-rate direction, selection/scope, multi-step, reverse.

## Result

| | Qwen-7B | Qwen-1.5B |
|---|---:|---:|
| direct | 0.90 | **0.65** |
| schema, strict (`answer` binding) | **1.00** | 0.15 |
| schema, lenient (last binding) | 1.00 | 0.60 |
| format compliance (produced `answer`) | **1.00** | **0.25** |
| delta (strict) | **+0.10** | −0.50 |

**7B:** the schema fixes **both** scope items that the direct form gets wrong —
*"three consecutive integers sum to 72, largest"* → 24 becomes **25**, and the even variant becomes
**26** — and loses nothing. 20/20.

**1.5B:** the schema *destroys* it, and the reason is format, not reasoning: compliance is 0.25,
and under a lenient parse it is 0.60 against 0.65 direct. It writes `litres_in_tank = ...` with no
`answer` binding, or emits the literal placeholder `<expression>`.

## What this establishes

**An explicit schema is a capability-dependent format.** It converts an interpretation error
(which quantity, which scope) into a binding error (did the model keep the contract). For a model
that can hold the contract, that is a strict improvement on precisely the observed failure mode.
For a model that cannot, it converts a 0.65 into a 0.15.

That is an argument for *training the format* rather than prompting it — which is what
`../formalizer/` does — and it is a caution against assuming that more structure is free.

## A measurement bug worth recording

The first pass scored the 7B at 0.85 (below direct). The model had emitted perfectly valid
schemes, wrapped in markdown fences and with `int(...)` casts; the parser rejected them. With the
parser fixed, 17/20 became 20/20. The lesson is the same one as in the arithmetic work: a harness
error can look exactly like a model limitation, so the parser is part of the instrument and needs
its own checks.

## Caveats

- 20 items, one prompt, greedy, two models; the battery is deliberately narrow.
- "Lenient" is a diagnostic, not the metric: taking the last binding can pick an intermediate.
- The schema here is ad hoc (`name = number`, `answer = ...`), not a typed language: there is no
  unit checking, only unit-bearing names.

## Reproduce

```
python llm/tools/frame_schema_pipeline.py --model qwen25-7b-instruct
python llm/tools/frame_schema_pipeline.py --model qwen25-1.5b-instruct --max-new 320
```
