# Numeric model: the φ-ladder and T2

This is the mental model behind every numeric listing. It is not an opcode; it
is the arithmetic contract.

## The ladder (T)

A ladder value is a triple `(s, e, z)`:

```text
value = s · φ^((e - 32768) / 512)
```

- `s` = ±1, `e` ∈ `0..65535`, `z` = zero flag.
- `φ = 1.618033988749895`, `K = 512`, `BIAS = 32768`.
- The exponent is a rung on a discrete log-φ grid; the step is ~0.094 %.
- Every arithmetic result is re-snapped to the ladder. That is the frozen `T`
  path: exact on the lattice, limited by the snap.

### The φ-spoof identity

IEEE-754 and the φ-ladder have the same multiplication structure:

| component | IEEE-754 | φ-ladder |
| --- | --- | --- |
| sign | XOR | XOR |
| exponent | add with bias | rung add with bias |
| mantissa | multiply | fine-lattice correction |

A φ-spoofed value is a valid float whose multiplication already computes
φ-multiplication. Jotnar's triple is the ladder; the fine lattice is the
mantissa correction. That is why T2 is the non-FPU analogue of IEEE-754, not a
different numeric universe.

## T2: keep the fraction

T2 adds a binary mantissa plane:

```text
value = s · φ^((e - 32768)/512) · (1 + m / 2^M)
```

| plane | type | meaning |
| --- | --- | --- |
| `s` | `i8` | sign |
| `e` | `i32` | φ exponent |
| `m` | `i32` | binary residual |
| `z` | `u8` | zero flag |

`M = CONFIG t2 <M>` (default 24). The exponent does the ladder multiply; the
mantissa is the φ-vs-power-of-2 correction. Runtime is integer-only.
Encode/decode at the sensor/display boundary uses `f64`; do not reimplement it
— use `jotnar_t2_encode` / `jotnar_t2_decode`.

## Preflight declaration

Before authoring a numeric listing, state one line:

```text
representation: T | T2 | F | I
m_bits: <M> (T2 only)
exactness: parity-exact | agreement
ops: every op supported by the target? which are bridge-quantized?
```

- Exact kinds: `I`, `U8`, `Bool`, `T2`.
- Float `F`: agreement class, never bit equality.
- **Parity-exact is not rounding-free.** `ADD`, `SUB`, `DIV`, `MATMUL`, and the
  transcendentals route through the fixed-point bridge (`bridge_f`) and can
  lose one ladder rung each (~0.094%). `MUL`, `CONCAT`, `SLICE`, `RESHAPE`, and
  the integer lane are closed on the planes. Ask `jotnar_explain` for
  `residual_class` before claiming exactness.
- **Exact ADD/SUB at a forced common exponent.** `CONFIG common_e E` plus
  inputs encoded at `E` (use `jotnar_t2_encode` with `exponent: E`) makes
  `ADD`/`SUB` integer-mantissa exact. The mode uses the wider `[0,2)` range
  (`m in [-2^M, 2^M-1]`), not the canonical `[0.5,2)`; a value or result
  outside the range is refused, not rounded. This is ADD/SUB only: `MATMUL`
  still canonicalizes a general dot product and is not made exact by a common
  exponent.
- If an op has no T2 lowering, do not pretend. Restructure the math (for
  example `(u-cx)/f*z` as `(u*z - cx*z) * (1/f)`) or use an agreement claim on
  a float target.

## The scale contract

`CONFIG m_acc` / `m_cov` set the maximum representable value:

```text
max = φ^((m - 32768)/512)
```

Values above it saturate. The scale is part of the contract, not a hidden
constant. Check the value range before choosing it.

## `bridge_f` is not a precision knob

`CONFIG bridge_f` (default 18) is the fixed-point bridge used by `ADD`,
`MATMUL`, `LAYERNORM`, `GELU`, `SOFTMAX`. Widening it alone does not recover
precision. The fraction lives in `m` (T2), not in the bridge width. Use
`CONFIG t2 24` and the T2 ops; do not widen `bridge_f` and call it a fix.

## T2-supported ops

`MUL`, `SQUARE`, `ADD`, `SUB`, `DIV`, `MATMUL`, `LAYERNORM`, `GELU`, `SILU`,
`SOFTMAX`, `SOFTMAX_WIDE`, `TRANSPOSE`, `CONCAT`, `CONV2D`, `DECONV2D`,
`RESIZE2D`, `RELU`, `SLICE`, `RESHAPE2`, `RESHAPE3`.

Known not-yet / refuse: `BATCH_MATMUL`, `ROTARY`, `ARGMAX`, `RMSNORM`, `T2I`,
`GT`, `TSHIFT`. The upstream migration notes may lag the supported list; if an
op refuses, treat it as unsupported and report it. `DIV` is supported in the
improvements patch; `jotnar_explain` with `kind`/`target` is authoritative.

## Failure modes to avoid

- Treating T2 as IEEE float and expecting IEEE rounding.
- Forgetting `CONFIG t2 M` or mismatching `m_bits` between payload and listing.
- Using an op without a T2 lowering and blaming the tool.
- Forgetting the scale contract and saturating.
- Widening `bridge_f` instead of using T2.
- Re-snapping (frozen `T`) and expecting sub-lattice precision.
- Hiding a precision failure behind an agreement claim without declaring it.

## Upstream

- `jotnar/docs/T2_PHI_FLOAT.md` — semantics, arithmetic, gates, cost.
- `jotnar/docs/LADDER_OPS.md` — the ladder op set, scale contract, spoof
  identity.
