# Factor-section acceptance assets

These files accompany `PROMPT.md`. They are test assets, not a certificate.
The reference listing is deliberately not included.

## Provenance

The canonical table was generated through the Jotnar T2 interpreter:

- State grid: `a, b` each in `{0.5, 0.75, 1.0, 1.25, 1.5, 2.0}`, 36 states.
- Forward map: `F(a, b) = GELU(a * b)` with `CONFIG t2 24`.
- Distinct output codes: **20**.
- Fiber sizes: min 1, median 2, max 3.
- Canonical representative: the smallest `(a, b)` in each fiber.
- Table rows are reversed relative to the sorted observation order; `IDX` is
  the dense reverse mapping.

The payload is host-generated data. The section claim must still be gated on
the emitted non-FPU artifact.

## Payload hashes

```text
seam_pass.json  af90ba2cc9af524a1560dd5d345f20260331b91e0fd776dd26844cd4e5d400a6
seam_fail.json  7706f1bfea431f1b5d5a4f3b8019314a04f9814c6d57f10e81d7e2d62348e31a
```

`seam_fail.json` changes `OBS` row 0 to the code from row 1. With the supplied
table row 0, the residual at index 0 decodes to approximately:

```text
-0.09265138720007729
```

## Reference outcomes

The maintainer's reference listing produced:

```text
pass: verdict pass / verify PASS / parity.exact true / claim 0 of 20
      rounding bridge_quantized / bridge_ops [GELU, SUB]
fail: verdict fail / certified_negative true / stage declaration
      claim 1 of 20 / first_nonzero index 0
      decoded -0.09265138720007729
```

Reference certificate hashes, for comparison only:

```text
listing sha256   63866df10b2259b0910e69b21020534b93c01f1729abd8aef4b8e1243be7e7d6
pass cert        ffa82da522e76786b4aee472fa92908252266b416f24e6f5d949d9d360a8f912
fail cert        5797cba7763fcc1b1b672e95b6a8b13f32f90eafb59ab056aaacbc811b38a804
```

Do not treat the reference hashes as an answer key. A different but valid
listing will have a different listing hash and certificate hash; the acceptance
is the section law, the non-vacuity classification, and the negative control.

## Non-vacuity control

A listing that copies `OBS` into its recomputed output must leave
`TABLE_A`, `TABLE_B`, and `IDX` in `free`. The exact free set depends on the
control listing, but those three must be free and `OBS` must be determined.
