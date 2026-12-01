# Recipes

Verified listings from the upstream repository. Compose from these; do not
re-derive their arithmetic by hand.

## Elementwise: SAXPY

`showcase/language/saxpy.asm`

```asm
IN A
IN X
IN Y

ax = IMUL(A, X)
OUT = IADD(ax, Y)
```

## Select (no arithmetic)

`showcase/language/select.asm`

```asm
IN C
IN A
IN B

OUT = ISELECT(C, A, B)
```

## Balanced reduction

`showcase/language/reduce.asm` — 8-way fan-in-2 tree.

```asm
IN A0
...
IN A7

s0 = IADD(A0, A1)
s1 = IADD(A2, A3)
s2 = IADD(A4, A5)
s3 = IADD(A6, A7)
t0 = IADD(s0, s1)
t1 = IADD(s2, s3)
OUT = IADD(t0, t1)
```

## 2x2 matmul

`showcase/language/matmul2.asm` — four dot products sharing operands.

```asm
IN a00
...
IN b11

t00 = IMUL(a00, b00)
t01 = IMUL(a01, b10)
c00 = IADD(t00, t01)
...
```

## MLP block (float, declared geometry)

`demos/model-block/mlp.asm`

```asm
IN N2 AS F:HW
IN RES AS F:HW
IN W1 AS F:HW
IN WUP AS F:HW
IN W2 AS F:HW
G = MATMUL(N2, W1)
U = MATMUL(N2, WUP)
SIL = SILU(G)
M = MUL(SIL, U)
D = MATMUL(M, W2)
OUT = ADD(RES, D)
```

## Composition

`IMPORT`, `DEF`, and `CALL` are textual macro expansion with per-call-site
namespacing. Use them to factor a repeated subgraph; the call site gets its own
stream namespace.

```asm
DEF DOT(a, b, out)
  XX = IMUL(a, b)
  out = IADD(XX, XX)
END
```

Keep macros small and shape-stable. A macro whose arity or layout changes per
call site is harder to verify.

## Hello specimen

`programs/hello-jotnar.asm` — exact planar vector addition and dot product,
with a checked certificate at `runs/hello-jotnar/`.

## Exact translation: common-exponent ADD/SUB (B1a)

Use when a translation must be exact, not merely bounded.

```asm
CONFIG t2 24
CONFIG common_e 38905
IN U0 AS T:COL
IN CX AS T:COL

UN = SUB(U0, CX)
BACK = ADD(CX, UN)
CHECK = SUB(BACK, U0)
```

- Encode every input at `E` with `jotnar_t2_encode` `exponent: E`. The payload
  must fit the declared `[0,2)` window; out-of-range values are refused.
- The certificate records `Δ = φ^E/2^M`, the minimum significant steps, and the
  off-grid snap policy. The `common_e` guard refuses `MUL`/`DIV`/`MATMUL` and
  unknown ops on the path.
- This is ADD/SUB only. It does not make a general `MATMUL` exact.

Verified: `runs/b1_translation_common`.

## Exact centered section (centered frame, origin, axis-aligned)

Hoist the principal-point translation out of the listing and keep the camera at
the origin with a signed-permutation rotation. Then the section law is exact.

```asm
CONFIG t2 24
IN D0 AS T:COL
IN V0C AS T:COL
IN Z AS T:COL
IN R AS T:R33
IN RT AS T:R33T
IN EYE AS T:N3
IN FF AS T:COL
IN NEG1 AS T:COL

DU = DIV(D0, FF)
QX = MUL(DU, Z)
...
CHECKU = SUB(UM, D0)
CHECKV = ADD(VM, V0C)
```

Verified: `runs/assert_section_exact_centered` (0/8 both axes). The general
camera round trip remains a certified negative; centered + identity + zero eye
is also exact (`assert_section_centered_flat`).

## Bounded round trip (acceptance lane)

When the exact claim is false, use a predicted bound, never a fitted one.

```json
{"stream":"CHECK","predicate":"assert_max_abs","bound":2.0,
 "bound_source":"K=2 x structural 1.0525 ...",
 "derivation":{"bridge_ops":13,"rung_rel":0.0009403,"scale":1119.36}}
```

The bound must satisfy `bound <= K * structural` (`K=2`, one rung at each bridge
op's output magnitude). The certificate records `bound`, `measured`, the
structural estimate, and a falsifier at `1.5 x bound`. Verified:
`runs/j2_roundtrip_t2_bounded` (2.0; measured `6.09e-05`).

## Host-supplied table (W1)

A table generated outside the listing is an input asset, not a hidden constant.

1. Write the table to a path the host controls.
2. Pass it in `certify` as `host_assets: ["/path/to/table.bin"]`.
3. The certificate hashes it as a `host-asset` artifact and cites it in
   `space.hashes`; `does_not_prove`/`assumptions` state that the host supplied
   it out of band.

Verified: `runs/host_asset_demo`.

## MSE / RMSE (acceptance)

The residual square is `MUL(D, D)`; the mean is a reduction over it. State the
reduction mnemonic from `jotnar_ops` and the float agreement bounds in the
certificate. RMSE is the square root of MSE; on float targets it is an
acceptance claim, never exact. Do not report an agreement pass as exactness.

## Declare the fiber (W4)

Before authoring, write the expected determined/free/dropped inputs. Then run
`jotnar_identify` with the intended `outputs` and `intent`. If the analysis
disagrees, fix the graph or the expectation; do not let the certificate claim a
recovery the graph cannot support.
