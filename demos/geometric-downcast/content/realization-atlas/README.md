# Realization atlas — one axis, not several

`llm/tools/frame_realization_atlas.py`; MCP `frame_realization_atlas`. Artifact:
`ratlas_qwen25-7b-instruct.json`.

For each realization R ∈ {code, SQL, LaTeX, JSON}, estimate `v_R = unit(mean(H_R − H_english))`
at the decision site, apply **+α v_R** (α=0.5) to neutral "hello world" prompts, and measure
where the output lands (rows = direction applied, cols = realization measured).

## Matrix (Qwen-7B, α=0.5)

| applied ↓ | english | code | sql | latex | json | idea |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 0.47 | 0.53 | 0.00 | 0.00 | 0.00 | 1.00 |
| **+code** | 0.00 | **1.00** | 0.00 | 0.00 | 0.00 | 0.93 |
| **+sql** | 0.07 | **0.93** | 0.00 | 0.00 | 0.00 | 1.00 |
| **+latex** | 0.00 | **1.00** | 0.00 | 0.00 | 0.00 | 0.93 |
| **+json** | 0.00 | **1.00** | 0.00 | 0.00 | 0.00 | 0.93 |

## Reading — realization is one axis

- **Every "not English" direction collapses onto `code`.** `+sql`, `+latex`, `+json` all produce
  **code** (0.93–1.00), and SQL/LaTeX/JSON hit rates are **0.00** everywhere. The decision-site
  directions are **rank-1**: they encode a single **natural language ↔ formal notation** axis, not
  a set of independent formats.
- **The idea persists** across all (0.93–1.00). So *what* is said is invariant; *how* it is said
  moves along **one** realization axis.
- To pick the *specific* notation (SQL vs LaTeX vs JSON), a direction is not enough — use the
  **prompt** or a **decoding constraint** (as with length). The direction controls prose↔code; it
  does not discriminate among code-like notations.

This is a clean instance of the invariant framing: **the idea is one dimension; its realization is
one axis; the fine-grained notation is a choice, not a separable direction at this site.**

## Re-run

```
python llm/tools/frame_realization_atlas.py --model qwen25-7b-instruct --idea "hello world" --alpha 0.5
```
