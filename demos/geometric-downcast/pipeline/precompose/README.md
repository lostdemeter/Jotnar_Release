# Whole-graph precompose (`--opt 2`)

```text
M = OP(X, R);  Y = OP(M, W)   ->   Y = OP(X, RW),   RW = R * W
```

`R` (the seedless projection) and `W` (a weight) are declared inputs, so the
optimizer needs their **values** to form `RW`. This pass runs at optimizer level
≥ 2 when a payload is supplied; `jotnar opt`, `build --opt 2`, and
`emit-* --opt 2` all use it.

## Lanes

- **`IMATMUL` — exact.** The op is i64 wrapping arithmetic (`Z/2^64`), where
  matrix multiplication is associative and distributive, so the folded graph is
  byte-identical. The pass still gates on byte parity and declines on a
  counterexample.
- **`MATMUL` — acceptance.** Float reassociation changes rounding, so the fold
  is applied only when the caller declares `--precompose-bound B`; the pass runs
  the original and folded graphs on the supplied payload and declines a fold
  whose `max|Δ|` exceeds `B`. Without a bound the float fold is skipped.

## Run the demo

```sh
cargo build -p jotnar --bin jotnar
demos/geometric-downcast/pipeline/precompose/run.sh
```

The listing is `IMATMUL(IMATMUL(X,R),W)`; the fold prints

```text
precompose: folded 1 (exact 1), refused 0, max|Δ| 0.000e0, new inputs PC0_RW, pruned inputs R,W
```

and reduces it to

```text
IN X AS I:1x8
IN PC0_RW AS I:[8,2]
Y = IMATMUL(X, PC0_RW)
```

`Y` is identical before and after, and the extended payload contains only `X`
and `PC0_RW`.

## Wiring and the payload sidecar

A fold adds a generated weight input and removes inputs that became dead (from
the listing, from `half_inputs`/`ipc_share`/`serve_inputs`, and from the
sidecar). The artifact therefore expects the **extended** payload:

- `jotnar opt … --payload-out FILE` writes it (required when a fold fires).
- `jotnar build --opt 2 …` writes `<workdir>/<name>.payload.json` by default and
  records it as `"payload"` in the manifest.
- `emit-c|emit-rust|emit-step --opt 2 …` requires `--payload-out FILE`.

## Preconditions (declared, not proved)

- `R` and `W` are **constant weights**; a caller that varies them between runs
  invalidates the fold. A `STATE` weight is refused, and repeat/break graphs are
  skipped: the pass is single-run/value-sampled, not loop-aware.
- The float bound is measured on the supplied payload, including its `X`; a
  dummy `X` gives a vacuous gate. It is a sample bound, not a uniform bound over
  all activations. A bound below four ulps of the outputs is refused as not
  meaningful (it would certify rounding noise).
- `R`/`W` must be F64 or F32 (mixed kinds are skipped). `MATMUL_F16` also works;
  the folded weight is added to `CONFIG half_inputs`, and the CUDA/HIP f16
  storage rounding is outside the interpreter gate. F16 *emission* is CUDA/HIP
  only — a reduced `MATMUL_F16` listing does not build for the default `c`
  target.
- A weight named in `CONFIG serve_input`/`serve_inputs` is not folded (the
  serving contract stays intact); `half_inputs`/`ipc_share` are scrubbed.
