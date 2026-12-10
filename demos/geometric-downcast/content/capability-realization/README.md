# Capability vs realization — how much of a "capability" is the interface?

`llm/tools/frame_capability_realization.py`; MCP `frame_capability_realization`.
Artifacts: `capreal_<model>.json`, summary `frame_capability_summary.py`.

The question: *how much of what looks like an LLM's capability is actually realization?*

Method: hold the **item** fixed (18 exact-answer items) and vary only the **realization of the
answer**. Grading is exact integer equality against a known answer, so no judge is involved.

| realization | prompt asks for | what it isolates |
|---|---|---|
| `direct` | the bare number, one line | computation in the head |
| `cot` | think step by step, then `Answer: n` | test-time compute |
| `json` | `{"answer": n}` | format-constrained, same computation |
| `latex` | `$n$` | format-constrained, same computation |
| `code` | one line `print(<expr>)` | **tool offload** — the host evaluates it |

Battery: 8 two-digit products (`easy`), 4 three-digit products (`hard`), 6 word problems (`word`).

## Results (accuracy, 18 items, greedy)

| model | direct | cot | json | latex | code | format | compute | tool | tax\* | tax+ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Qwen2.5-7B** | 0.78 | 0.89 | 0.78 | 0.83 | **1.00** | +0.06 | +0.11 | +0.22 | **0.12** | 0.22 |
| **Mistral-7B** | 0.11 | 0.22 | 0.44 | 0.28 | **0.94** | +0.33 | +0.11 | +0.83 | **0.75** | 0.88 |
| **Qwen2.5-1.5B** | 0.61 | 0.39 | 0.44 | 0.50 | **0.83** | −0.11 | −0.22 | +0.22 | **0.00** | 0.27 |

`format` = max(json, latex) − direct; `compute` = cot − direct; `tool` = code − direct.
`tax*` = interface tax over the **model-only** ceiling (direct/cot/json/latex); `tax+` includes the
code tool. All rows: truncation 0.00 and ambiguity 0.00, except Mistral `cot` (0.11 truncation →
**excluded from the gate**) and Qwen-1.5B `json` (0.17 extraction failure: it echoed the template).

### By item kind — where the split actually lives

| | direct | cot | json | latex | code |
|---|---|---|---|---|---|
| **Qwen-7B** easy / hard / word | 1.00 / **0.00** / 1.00 | 1.00 / **0.50** / 1.00 | 1.00 / **0.00** / 1.00 | 1.00 / **0.25** / 1.00 | 1.00 / **1.00** / 1.00 |
| **Mistral** easy / hard / word | 0.12 / **0.00** / 0.17 | 0.12 / **0.00** / 0.50 | 0.38 / **0.00** / 0.83 | 0.25 / **0.00** / 0.50 | 1.00 / **1.00** / 0.83 |
| **Qwen-1.5B** easy / hard / word | 0.75 / **0.00** / 0.83 | 0.25 / **0.00** / 0.83 | 0.62 / **0.00** / 0.50 | 0.50 / **0.00** / 0.83 | 1.00 / **1.00** / 0.50 |

**The hard column is the result.** Every three-digit product is wrong in every unaided
realization, for every model. Only `code` gets them right — and only because the prompt already
contains the expression, so `code` is *transcription + an interpreter*, not arithmetic.

## Paired gates (pre-declared: p < 0.05, gap ≥ 0.15, both sides truncation/ambiguity ≤ 0.10)

- **Mistral:** `direct → json` +6/−0, p = 0.031 → **REAL**; `direct → code` +15/−0, p = 1e-4 →
  **REAL**. `cot` not comparable (11% truncation).
- **Qwen-7B:** nothing passes. The biggest gap is `direct → code` +4/−0, p = 0.125 — the right
  sign but 4 discordant items is not evidence.
- **Qwen-1.5B:** nothing passes; `cot` and `latex` are *negative* (+1/−5 and +1/−3).

## The steering direction is not a capability lever

The prose↔code direction from `realization-v1`, applied to the `direct` prompt:

| model | α | +v | −v | null | Δ+ | verdict |
|---|---:|---:|---:|---:|---:|---|
| Qwen-7B | 0.5 | 0.72 | 0.61 | 0.72 | −0.06 | no lever |
| Qwen-7B | 1.0 | **0.00** | 0.50 | 0.06 | −0.78 | destroys it |
| Mistral | 0.5 | 0.00 | 0.33 | 0.06 | −0.11 | no lever |
| Qwen-1.5B | 0.5 | 0.44 | 0.50 | 0.44 | −0.17 | no lever |

The axis the control surface can steer is **orthogonal to accuracy**: at the strength where it
flips prose↔code (α = 0.5) it costs a little; at α = 1.0 it collapses the 7B to zero. It changes
*how the answer is said*, not *whether the answer is right*.

## Diagnostic: expression is cheap, evaluation is not

From the first (buggy) pass, whose `code` prompt did not forbid prose, so models stated an
`Output:` block. Re-executing their emitted code (`frame_capability_claims.py`,
`diagnostic-run1/`):

| model | rows with a claim | claim == interpreter | **expression correct** | claim correct |
|---|---:|---:|---:|---:|
| Mistral-7B | 12 | 0.17 | **1.00** | 0.17 |
| Qwen-7B | 15 | 0.73 | **1.00** | 0.73 |
| Qwen-1.5B | 15 | 0.53 | 0.93 | 0.60 |

`print(34 * 29)` → claimed **1016** (true 986). `print(487 * 613)` → claimed **297031**
(true 298531). The model writes the correct program and misreads its own result.

## Reading — how much is realization?

Split "capability" into three measured pieces:

1. **Unaided capability** = the model-only ceiling (best of direct/cot/json/latex):
   **0.89 / 0.44 / 0.61**.
2. **Interface tax** = what the direct answer slot costs relative to that ceiling:
   **12% / 75% / 0%**.
3. **Tool gain** = what the interpreter adds beyond the model-only ceiling: **+0.11 / +0.50 / +0.22**.

So:

- **For a capable model (Qwen-7B), realization is a small effect — about 12% of what it can
  demonstrate.** It answers 2-digit products and word problems correctly in every realization;
  the only thing realization changes is whether the hard multiplication can be handed to a
  calculator. That is not the model's capability being revealed; it is the tool's.
- **For a weaker model (Mistral), most of what looks like capability is interface and tool.**
  Direct 0.11 → JSON 0.44 (format alone, significant) → code 0.94 (interpreter). Its unaided
  ceiling is 0.44; the other 56 points are the interface and the tool.
- **For the small model (1.5B), the interface cuts both ways.** Its direct score (0.61) beats
  both CoT (0.39) and code (0.83 but only via the interpreter); formalizing a word problem into
  an expression *hurts* it (0.83 → 0.50). Realization is not a free choice there.

**The general statement:** realization does not create capability. It determines *whether the
model can reach the thing that has it* — the tool, the extra tokens, the answer slot. On these
items the unaided ceiling is set by arithmetic that none of the models has; the realizations
differ only in how much of that missing arithmetic they route to an interpreter.

And the control surface, which is the part we built, moves this number by **zero**.

## Caveats

- 18 items, one prompt per realization, greedy decoding, one seed. Only two gate passes out of
  twelve comparisons — the effect sizes are reported but most are not established.
- **Mistral `direct` 0.11 → `json` 0.44 is significant but mechanistically unexplained.** A
  format change should not improve arithmetic. n = 18; treat it as a measured puzzle, not a law.
- `code` accuracy is **transcription**, not arithmetic: the expression is in the prompt. The
  honest formalization measure is the `word` column of `code` (1.00 / 0.83 / 0.50), where the
  model must derive the expression itself.
- The tool lane is not model capability and is never counted as such above (`tax*` excludes it).
- Greedy decoding suppresses variance; a sampling-based estimate would be wider.

## Reproduce

```
python llm/tools/frame_capability_realization.py --selftest          # 16/16, no model
python llm/tools/frame_capability_realization.py --model qwen25-7b-instruct
python llm/tools/frame_capability_summary.py --dir target/capability-realization
```
