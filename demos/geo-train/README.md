# `jotnar-fit` smoke demo

The repo had `src/bin/jotnar-fit.rs`, `grad::grad`, and the VJP ops, but no
worked example. This demo closes that gap: listings trained end-to-end by the
interpreter's own reverse-mode gradients, with Adam applied on the host.

```sh
./demos/geo-train/run_smoke.sh
```

Expected:

```text
PASS linreg max|W-W_true| = 2.384e-07
PASS cls acc train/val = 1.000/1.000
```

## What the lane is

- The **listing** is the forward graph. `jotnar-fit` runs it in the interpreter.
- `L` is the objective; `grad::grad` seeds it with ones and walks the tape.
- `--params` names the `F64` input streams to differentiate.
- Adam (`b1=0.9, b2=0.999, eps=1e-8`) runs on the host over the payload.

## Problems

| listing | model | objective | result |
|---|---|---|---|
| `linreg.asm` | `P = X @ W` | `L = (P - Y)^2` | recovers `W_true`, max err `2.4e-7` |
| `cls.asm` | `S = softmax(X @ W)` | `L = (S - onehot)^2` | 100% train and val |
| `block.asm` | RMSNORM → QKV → ROTARY → attention → SOFTMAX → out | `L = (O - T)^2` | train loss `0.088 → 0` |

## VJP coverage

`grad::grad` differentiates:

```text
ADD SUB MUL DIV RELU SILU GELU MATMUL MATMUL_BIAS*
LAYERNORM RMSNORM SOFTMAX TRANSPOSE CONCAT SLICE ROTARY
```

`RMSNORM` and `ROTARY` were added here (they already existed as forward ops in
the interpreter and emitters, but had no backward). Both are gated by central
differences in `tests/grad_fd.rs`, including a composed Qwen-style block:

```sh
cargo test --test grad_fd
# 9 passed; 0 failed
```

So a Qwen2-shaped attention block is now differentiable and trainable in the
geometric lane. What is still missing is the *scale* (7B in the interpreter is
impractical) and the matching arms in the emitted trainer
(`jotnar-emit-train` / `train_plan.rs`), which currently covers the older op
set.

This demo validates the *lane*, not any claim about Qwen quality.
