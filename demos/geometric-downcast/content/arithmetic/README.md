# Arithmetic: the error is a carry chain, not "off by one"

`llm/tools/frame_arith_error.py`, `llm/tools/frame_arith_scratch.py`.
Artifacts: `arith_<model>.json`, `scratch_qwen25-7b-instruct.json`; raw logs `log_*.txt`.

The question: when an LLM gets a product wrong, *what kind of wrong* is it? The case that started
this — 487 × 613 answered as **298331** (true 298531) — looks like one digit. Is that a rounding,
an off-by-one, or a carry?

Battery: 300 random products over 2- and 3-digit operands, greedy, bare-number answer.

## Accuracy by operand width

| model | exact | 2×2 | 2×3 | 3×2 | 3×3 |
|---|---:|---:|---:|---:|---:|
| Qwen-7B | 0.610 | 0.95 (80) | 0.67 (69) | 0.60 (83) | **0.16** (68) |
| Qwen-1.5B | 0.373 | 0.71 (80) | 0.35 (69) | 0.33 (83) | **0.06** (68) |

## The error is not off-by-one

| wrong answers | \|Δ\| = 1 | \|Δ\| a power of 10 | median \|Δ\| | Hamming distance (digits differing) |
|---|---:|---:|---:|---|
| Qwen-7B (n=117) | **0.00** | 0.14 | 200 | 1:27, 2:62, 3:25, 4:2, 5:1 |
| Qwen-1.5B (n=188) | **0.00** | 0.07 | 265 | 1:50, 2:72, 3:50, 4:16 |

`|Δ| = 1` never happens. So the model is not rounding or slipping by one — it produces a
*plausible but wrong number*.

## Where the wrong digit is

Position of the first differing digit, counting from the right (0 = units):

| model | units | tens | hundreds | thousands |
|---|---:|---:|---:|---:|
| Qwen-7B | 8 | **69** | 37 | 2 |
| Qwen-1.5B | 12 | **126** | 45 | 5 |

The units digit is almost always right; the failure appears where the **carry** is.

## Accuracy falls with carry count at fixed width

Carries counted in the schoolbook algorithm (`a` times each digit of `b`), stratified so width is
not the confound:

| Qwen-7B | c3 | c5 | c6 | c8 | c9 | c12 |
|---|---:|---:|---:|---:|---:|---:|
| 2×3 | 0.89 (9) | 0.80 (5) | 0.58 (19) | – | 0.55 (20) | – |
| 3×3 | – | – | 0.27 (15) | 0.00 (13) | 0.11 (9) | 0.09 (11) |

| Qwen-1.5B | c3 | c5 | c6 | c8 | c9 |
|---|---:|---:|---:|---:|---:|
| 2×3 | 0.56 (9) | 0.60 (5) | 0.42 (19) | – | 0.10 (20) |
| 3×3 | – | – | 0.00 (15) | 0.00 (13) | 0.00 (9) |

Same width, more carries, lower accuracy. **That is a depth limit on the carry chain**, not noise in
digit recognition.

## Decomposition does not fix it

Supplying the place values and asking for partial products, with a worked example and an open first
line (Qwen-7B, n=60):

| | rate |
|---|---:|
| all three partials correct | **0.65** (line0 0.73, line1 0.72, line2 0.72) |
| total correct | **0.10** |
| total correct **given** all partials correct | **0.13** (n=39) |

Each 3-digit × 1-digit step is largely within reach; holding and adding the three intermediates is
not. The failure is **accumulation of the intermediates**, which is exactly the carry scan.

(Caveat: the scratchpad format is only partly obeyed; some rows drift and are parsed as missing.
n=60, one model. The direction of the effect — partials ≫ total, and total ≫ conditioned total —
is robust; the exact rates are not.)

## What this means

The mechanism is a **serial carry/depth limit**:

- digits are largely right, the carry chain is where it breaks,
- the break comes at the *tens* position and propagates left,
- more carries at the same width means less accuracy,
- externalising the partial products does not help, because the model still has to accumulate them.

That is the property a "mini math model" has to supply — either a scratchpad long enough for the
carry scan, or an exact accumulator outside the network. In base 10, `a × b` is a bilinear form
(one matmul over one-hot digits) plus a **prefix scan** for the carries; the scan is the part an LLM
does not get for free, and it is exactly the part a fixed circuit gets exactly.

## Caveats

- `carry_count` correlates with digit magnitude, so "carries" and "hard digits" are not fully
  separated; the stratification by width removes the obvious confound only.
- One prompt format, greedy decoding, two models.
- Scratchpad parsing is fragile at n=60.

## Reproduce

```
python llm/tools/frame_arith_error.py --model qwen25-7b-instruct --n 300
python llm/tools/frame_arith_scratch.py --model qwen25-7b-instruct --n 60
```
