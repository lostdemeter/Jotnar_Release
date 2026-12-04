# Scale as a type

Status: **implemented, opt-in, verifier-only.** `CONFIG scale_tag 1` enables
the check; `SCALE <stream> <positive integer>` tags a stream.
`tests/scale_tag.rs` covers the rules. The interpreter, emitters, and wire
format are unchanged.

> A fixed-point stream carries its scale. Producers set it, consumers assert it,
> `RESCALE` is the only op that changes it, and a product of two tagged streams
> is tagged with the product of their scales.

## Why

Six independent ports discovered the same failure:

| Project | Failure |
|---|---|
| `phi-core` | `fix[C] @ m`: producers set the tag, consumers assert it; `rescale` is the only changer. |
| `new-target` | `to_fixed`/`from_fixed` must share an `m`; `fq_t` makes the tag part of the type. |
| `mamba-reverse` | Multiplying two tagged operands lands at `m²`; dividing once leaves the result `1/U` short (measured 0.229× on an isolated block). |
| `convnext-reverse` | The GRN affine hits the `m²` trap and errs by `1/U`. |
| `diffusion-reverse` | An additive constant entered `U²` too large, producing a 20 dB error while every unit gate stayed green. |
| `rife-reverse` | `fq_t` carries its unit; decode reads the tag. |

The repository already has the scale *contract* (`CONFIG m_acc`, `m_cov`,
`bridge_f`, `common_e`) and a `RESCALE` op. This adds the per-stream tag that
makes the product rule checkable.

## What is implemented (v1)

### Representation

A tagged stream stores integers `q` and a positive integer scale `s`, with

```text
value = q / s
```

so `s` is the number of integer counts per unit. The tag is written `@s`.
`SCALE X 16384` means `X` is `@16384`.

### Declaration and opt-in

- `CONFIG scale_tag 1` enables the checker. A `SCALE` line without it is a
  parse error, so a tag is never silently ignored.
- `SCALE <stream> <s>` may name an input, a `STATE` stream, or a produced
  stream. On an input/state it sets the tag; on a produced stream it asserts
  the producer's tag.
- A duplicate `SCALE`, a zero tag, or a name with no input/state/producer is an
  error.

### Rules

| Op | Rule |
|---|---|
| `IMUL`, `MUL`, `MATMUL`, `BATCH_MATMUL`, `IMATMUL` | `@a × @b → @(a·b)`. Both value operands must be tagged; a positive integer literal is `@1`. |
| `SQUARE` | `@a → @(a²)`. |
| `IADD`, `ISUB`, `SADD`, `ADD`, `SUB`, `IMAX`, `IMIN` | Both operands must have the same tag; the output keeps it. |
| `RESCALE(x, s)` | The output is `@s`. This is the only scale-changing op; the second argument is the target ladder scale, matching the op. |
| `GATHER`, `GATHER3`, `IGATHER1`, `IGET`, `SLICE`, `RESHAPE2`, `RESHAPE3`, `TRANSPOSE`, `PERMUTE3`, `IASSEMBLE`, `IWINDOW`, `ISCATTER1`, `ISCATTER_MIN1`, `ISUM`, `IREDUCE_SUM`, `CLIP`, `RELU`, `PRELU` | Preserve the first value operand's tag. |
| `CONCAT` | Both operands must share a tag; the output keeps it. |
| any other op with a tagged operand | Refused, naming the op. |

T2 and `F` are untagged: T2 is deliberately scaleless, and `F` carries an
agreement bound, not a scale tag. A T2 listing is byte-identical with
`scale_tag` on or off.

### Error surface

```text
SCALE A: producer is @4, declaration says @2
SCALE <line>: IADD tag mismatch: @2 vs @4
SCALE <line>: ISHL has a tagged operand and no scale rule; add one or RESCALE to @1
SCALE Q: no input, state, or producer with that name
SCALE <line>: RESCALE needs a positive integer target scale
```

### Example

```asm
CONFIG scale_tag 1

IN A AS I:HW
IN B AS I:HW
SCALE A 16384
SCALE B 16384

P = IMUL(A, B)          # P : @268435456  (16384 * 16384)
SCALE P 268435456
R = RESCALE(P, 16384)   # R : @16384, the only scale change
SCALE R 16384
OUT = IADD(R, R)
```

A consumer declared at `@16384` cannot take `P` directly; it must go through
`RESCALE`. With `scale_tag 0`, `SCALE` is a parse error and the listing is
otherwise unchanged.

## Implementation

| Layer | Change |
|---|---|
| Parser (`src/asm.rs`) | `SCALE <name> <positive integer>`; `CONFIG scale_tag` opt-in; `Program.scales`. |
| IR (`src/ir.rs`) | `scales: BTreeMap<String, u64>` on `Program` and `BoundProgram`. |
| Verifier (`src/scale.rs`) | Tag propagation, product/square rules, `RESCALE`, preserve list, refusal for an unhandled op; called from `asm::verify`. |
| Tests (`tests/scale_tag.rs`) | 10 cases: opt-in, product, product mismatch, rescale, additive mismatch, dimensionless literal, exact move, unhandled op, off, unknown name. |
| Runtime / emitters / payload | Unchanged. The tag is a `verify` contract, not a wire field. |

## Open questions

- **Integer tags only.** The tag is a positive `u64`; a rational tag is not
  representable. `RESCALE(x, s)` sets the target directly, so decreasing or
  increasing the scale is expressible without a rational factor.
- **`MATMUL` product rule.** A dot product of `@a` and `@b` values is `@(a·b)`;
  a consumer that wants `@a` must `RESCALE`. The accumulator width is the
  emitter's concern, not the tag's.
- **Untagged streams** remain unconstrained, matching gradual layout
  unification. A tag is a check on the streams that declare one.
- **No T2 tag.** Do not reopen the scaleless T decision; this is the
  fixed-point bridge.

## What this does not prove

- It is a static type check, not an error bound. A consistently wrong tag still
  passes; the tag makes the *change* visible, not the *value* correct.
- It does not make `F` exact and does not add a mantissa to `T`.
- It does not replace the per-op scale audits; it makes the common failure
  unrepresentable while the audits still cover the bridges.
- A listing that never calls `verify` is not checked. `assemble` enforces the
  opt-in but does not run the propagation; that is the same contract as layout
  unification.
