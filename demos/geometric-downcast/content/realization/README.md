# Realization switch — the same idea, English ↔ code

`llm/tools/frame_realization.py`; MCP `frame_realization`. Artifacts:
`realization_<model>.json`.

A decision-site direction estimated from instruction contrasts (write it *as Python code* vs *in
plain English*, shared suffix) is applied to a neutral prompt. Gate:

- **realization flips** — code-rate(+v) − code-rate(−v) large, beating the null;
- **the idea persists** — "hello" and "world" both present on both sides.

## Results (`hello world`)

| model | α | code+ | code− | sep | idea+ | idea− | verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| Qwen-1.5B | 0.5 | 0.13 | 0.00 | +0.13 | 0.00 | 0.20 | realization-failed |
| Qwen-1.5B | 1.0 | 0.73 | 0.00 | +0.73 | 0.00 | 0.00 | idea-lost |
| **Qwen-7B** | **0.5** | **0.87** | 0.00 | +0.87 | **0.87** | 1.00 | **realization-controlled** |
| Qwen-7B | 1.0 | 0.73 | 0.07 | +0.67 | 0.07 | 1.00 | realization-failed |
| **Mistral-7B** | **0.5** | **0.80** | 0.00 | +0.80 | **0.93** | 1.00 | **realization-controlled** |
| Mistral-7B | 1.0 | 1.00 | 0.00 | +1.00 | 0.13 | 1.00 | idea-lost |

## Reading

- **At α = 0.5 on the 7B models, the realization flips while the idea persists.** Qwen-7B:
  *"print("Hello World!") in Python"* on +v, *"Hello, world. The greeting…"* on −v. Mistral:
  *"here's how you can express 'hello world' in various programming languages: 1. Python…"*
  on +v, *"Hello World. A common phrase…"* on −v. Idea-rate 0.87 / 0.93.
- **α = 1.0 overdrives:** the code flips harder but the idea is **lost** (degenerate code:
  `#include <iostream>`, `import Java`, `print(\``). There is a **sweet spot** around α=0.5.
- **1.5B is too small** — the realization either doesn't move (α=0.5) or moves and destroys the
  idea (α=1.0).

This supports the **invariant hypothesis**: the idea ("hello world") can be steered between
**realizations** (English ↔ code) while staying the same idea — i.e., the representation encodes
*what* the idea is and *how* it is realized as separable controls, at moderate strength. Unlike
sentiment+formality, **realization and content do not compete** for the same output slot.

(The code-specialized Qwen2.5-Coder-1.5B wasn't cached; 7B/Mistral were used. A code model would
likely sharpen the effect.)

## Re-run

```
python llm/tools/frame_realization.py --model qwen25-7b-instruct --idea "hello world"
```
