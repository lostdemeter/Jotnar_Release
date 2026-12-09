# Generative modality test — representation bridge ≠ output bridge

`llm/tools/code_generative_test.py`, Qwen2.5-Coder-1.5B-Instruct layer 14.

The representation test said the code-tuned model is bridgeable: its NL-vs-code
probe is 100% accurate held out, and steering NL with the code direction flips it
to "code" **1.00** of the time (vs **0.00** on the instruct model). This asks
whether that bridge reaches the output.

## Next-token modality gap

Prompt: `Task: {docstring}\nAnswer:\n`. Gap = `logit(" def") − logit(" The")`.

| | value |
|---|---:|
| baseline gap | +1.27 (prefers code, as expected) |
| **shift under ±code_dir** | **−0.85** |
| sign consistency ( +v raises, −v lowers ) | **0.024** |
| random direction shift / sign | −0.50 / 0.154 |

The direction does **not** increase the code preference; if anything it lowers
it, and it is barely distinguishable from random.

## Free generation

16 greedy tokens under each condition, 20 held-out tasks; "code rate" = fraction
whose output contains code tokens.

| condition | code rate |
|---|---:|
| base | 0.50 |
| +code_dir | 0.45 |
| −code_dir | 0.55 |
| random | 0.45 |

Flat within noise. The coder model produces mixed "To solve this problem…" text
regardless of the direction.

## The contrast

| | instruct 1.5B | coder 1.5B |
|---|---:|---:|
| NL-vs-code probe (held out) | 0.988 | 1.000 |
| **steered NL classified as code** | **0.00** | **1.00** |
| code→NL retrieval (best) | 0.415 | 0.561 |
| generative code rate under +dir | — | 0.45 (base 0.50) |

So the **representation boundary is model-specific and bridgeable** in the coder
model — a linear direction moves NL across the probe — but the **same direction
does not change generation**. A probe flip is not a behavioral modality switch.

## Why, and the fair follow-up

The direction was estimated from the last token of full solutions vs full
docstrings, not at the decision site where the model chooses the first completion
token. A content-derived direction at a mismatched site is exactly the kind of
intervention that moves a probe but not the output (the same lesson as the
sentiment generation test).

The fair version: estimate the direction from **code-request vs prose-request
prompts** at the last prompt token (the decision site), then steer. That tests
whether an *instruction-style* direction can switch the output modality.

## Honest limits

- One model (coder 1.5B), one layer, a coarse code heuristic, 20 held-out tasks.
- The next-token gap uses `def` vs `The`; other tokens may behave differently.
- The direction is content-derived, not decision-site.
- Measurement, not a certificate.

## Re-run

```
python llm/tools/code_generative_test.py --model Qwen/Qwen2.5-Coder-1.5B-Instruct --out target/code-gen
```
