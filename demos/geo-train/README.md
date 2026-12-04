# `jotnar-fit` smoke demo

The repo had `src/bin/jotnar-fit.rs`, `grad::grad`, and the VJP ops, but no
worked example. This demo closes that gap: two listings trained end-to-end by
the interpreter's own reverse-mode gradients, with Adam applied on the host.

```sh
./demos/geo-train/run_smoke.sh
```

Expected tail:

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

## VJP coverage (the real boundary)

`grad::grad` differentiates only:

```text
ADD SUB MUL DIV RELU SILU GELU MATMUL MATMUL_BIAS*
LAYERNORM SOFTMAX TRANSPOSE CONCAT SLICE
```

It does **not** differentiate `RMSNORM`, `ROPE`/`ROTARY`, or GQA attention.
That is why Qwen2 cannot be a trainable listing: its forward needs all three.
The existing `demos/qwen2-7b/*` listings are `T2` inference graphs, and
`ADAM` / `*_BWD` are `t2_supported: false`, so they cannot be trained either.

This demo validates the *lane*, not any claim about Qwen.
