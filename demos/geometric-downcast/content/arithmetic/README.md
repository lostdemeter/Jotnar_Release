# Arithmetic: a slide rule, not an abacus — and how I got that wrong first

`llm/tools/frame_arith_error.py`, `frame_arith_scratch.py`, `frame_carry_scan.py`.
Artifacts: `arith_<model>[_dtype].json`, `scratch_qwen25-7b-instruct.json`, `log_*.txt`.

The question: when an LLM gets a product wrong, *what kind of wrong* is it? The case that started
this — 487 × 613 answered as **298331** (true 298531) — looks like one digit.

Battery: 300 random products over 2- and 3-digit operands, greedy, bare-number answer.

## Accuracy by operand width

| model | exact | 2×2 | 2×3 | 3×2 | 3×3 |
|---|---:|---:|---:|---:|---:|
| Qwen-7B | 0.610 | 0.95 (80) | 0.67 (69) | 0.60 (83) | **0.16** (68) |
| Qwen-1.5B | 0.373 | 0.71 (80) | 0.35 (69) | 0.33 (83) | **0.06** (68) |

## It is not off-by-one, and not a discrete slip

| wrong answers | \|Δ\| = 1 | \|Δ\| a power of 10 | median \|Δ\| | median **relative** error |
|---|---:|---:|---:|---:|
| Qwen-7B (n=117) | **0.00** | 0.14 | 200 | **0.0035** |
| Qwen-1.5B (n=188) | **0.00** | 0.07 | 265 | **0.0083** |

`|Δ| = 1` never happens. But the decisive column is the relative error: **94% of 7B errors are
within 1% of the true value, 100% within 5%**, and the relative error is *independent of
magnitude* (corr(log rel-err, log magnitude) = −0.17 / +0.09).

That is the signature of **multiplication in the log domain**: a constant *relative* error, not a
constant absolute one. The 7B's log-error has sd **0.0054 ≈ 2^−7.5**; the 1.5B **0.0134 ≈ 2^−6.2**.
The model multiplies like a **slide rule good to ~3 significant digits**, with a slight downward
bias (P(pred < true) = 0.59 / 0.55).

## Three mechanistic hypotheses, tested

**1. One dropped carry?** Run the exact schoolbook algorithm with one carry forced to zero at each
position and see if it reproduces the prediction:

| | wrong | explained by exactly one dropped carry |
|---|---:|---:|
| Qwen-7B | 117 | **2 (0.02)** |
| Qwen-1.5B | 188 | **6 (0.03)** |

No. **2. A dropped partial product?** 0.00 / 0.01. No. **3. A multiplier error** (`pred = a·k`)?
`pred % a == 0` in 0.01 / 0.02. No.

**4. Low-precision arithmetic?** Same model, wider dtype:

| 1.5B, n=300 | bf16 | fp32 | fp16 |
|---|---:|---:|---:|
| exact | 0.373 | **0.367** | 0.363 |

**No change.** So the approximation is in the *learned function*, not in the activation precision.
That is what rules out "just run it in fp32".

## Why the carry correlation appears anyway

Accuracy does fall with the number of carries at fixed width (7B 3×3: c6 0.27, c8 0.00, c12 0.09),
and the first wrong digit is usually the **tens** (7B: 69 of 117; units 8). Both are what a
*constant relative* error looks like: 0.35% of a 5-digit answer is ~100, which lands in the
tens/hundreds digits; harder operands have more carries *and* larger products. The correlation is
real, the mechanism is not discrete. **My earlier "carry-chain depth limit" reading was wrong, and
the dropped-carry test is what falsified it.**

## Decomposition does not rescue it

Place values supplied, partial products requested (7B, n=60):

| | rate |
|---|---:|
| all three partials correct | **0.65** (line0 0.73, line1 0.72, line2 0.72) |
| total correct | **0.10** |
| total correct **given** all partials correct | **0.13** (n=39) |

Each 3-digit × 1-digit step is largely in reach; accumulating the intermediates is not. (Format
compliance is partial and n=60, so treat the rates as directional.)

## What this means

The model has an **approximate, log-domain multiplier** (~3 significant digits), not an exact
counter with a slip. Therefore:

- no prompt, direction, site, or dtype makes it exact — we tested all four;
- exactness must come from a **kernel** (`frame_carry_scan.py` implements the exact reference:
  bilinear form over digits + carry scan, **20000/20000 exact up to 6×6 digits**);
- the LLM's useful role is the part it does well: deciding *what* to compute
  (`../math-pipeline/`).

## Caveats

- One prompt format, greedy decoding, two models; the scratchpad rates are n=60 and format-fragile.
- `carry_count` correlates with operand magnitude; the stratification by width removes only the
  obvious confound.
- "Log-domain" is an inference from the constant relative error, not a direct read of the circuit.
  The testable content is: relative error constant, |Δ|=1 absent, one-carry and one-partial absent,
  dtype-invariant.

## Reproduce

```
python llm/tools/frame_arith_error.py --model qwen25-7b-instruct --n 300
python llm/tools/frame_arith_error.py --model qwen25-1.5b-instruct --n 300 --dtype float32
python llm/tools/frame_arith_scratch.py --model qwen25-7b-instruct --n 60
python llm/tools/frame_carry_scan.py --arith target/arith/arith_qwen25-7b-instruct.json
```
