# The f32 acceptance lane on ARM (NEON)

`CONFIG accept f32` selects the Rust emitter's f32 acceptance realization. It is
not exact: f64 and the non-FPU/T2 targets remain the verification path. This
document covers the opt-in NEON path inside that lane, and the bounds contract
that makes it safe to emit.

## Selection

```text
CONFIG accept f32     f32 acceptance lane (scalar by default)
CONFIG neon on        requires accept f32; uses the aarch64 kernels
```

`CONFIG neon on` without `CONFIG accept f32` is refused, not downgraded. The
emitted program carries

```rust
const NEON_ENABLED: bool = true; // or false
```

and every kernel entry checks it. On a non-aarch64 build the same functions
compile to their f32 scalar bodies, so the emitted source is portable and the
scalar path is always available.

## Numeric contract

The vector and scalar paths are both f32; the vector path uses FMA and may round
differently from a strictly-ordered scalar sum. That is inside the declared
acceptance class and is why the lane is f32-acceptance, never exact.

The f32 scalar helpers (`matmul_f32`, `conv2d_hwc_f32`, `deconv2d_hwc_f32`,
`softmax_rows_f32`, `gelu_rows_f32`) are explicit f32 implementations, not f64
bridges, so the fallback and the vector path share one numeric contract.

## Bounds contract

Every batch input is checked against its declared element count before any
kernel runs:

```text
input 'A' has 5 elements, expected 6; refusing
```

and the process exits 2 without writing an output. A short file is a refusal,
not a truncated vector. The shape of that check is compiled in from the listing,
so it cannot drift from the graph.

Inside the kernels, every entry point asserts its slice lengths against the
dims before any raw-pointer load, and the scalar tails use checked indexing.
There is no `get_unchecked` on an input slice.

## Gate

`device/run.sh` is the aarch64 gate. It cross-compiles the emitted program with
`rustc --target aarch64-unknown-linux-musl -C linker=rust-lld` (no cross gcc),
copies it to `frame`, and checks:

1. `MATMUL` on `[2,3]·[3,2]` returns exactly `(58, 64, 139, 154)`;
2. a one-element-short input exits 2 and writes no output.

```sh
./device/run.sh            # uses FRAME_HOST=frame and target/debug/jotnar
FRAME_HOST=other ./device/run.sh
```

The host side is covered by `tests/neon_gate.rs`: the config refusal, the
short-input refusal, the f32 `MATMUL` result with and without `CONFIG neon on`,
and build coverage for `SOFTMAX` and `CONV2D` so the f32 lane cannot regress to
f64-only call sites.

## Boundary

- Acceptance only. No exactness claim moves.
- Threading is the existing `JOTNAR_THREADS` / `CONFIG threads` behaviour.
- The kernels target aarch64 NEON. Other architectures run the scalar f32 path.
- Benchmark numbers from the device are cost evidence, not a claim.
