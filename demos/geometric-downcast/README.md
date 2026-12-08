# Geometric downcast — runnable examples

These listings are the exact-lane cores of `docs/GEOMETRIC_DOWNCAST.md`. Run
them with the release CLI:

```sh
./demos/geometric-downcast/run.sh          # from the repo root
```

or directly:

```sh
jotnar check phi_block_roundtrip.asm
jotnar run   phi_block_roundtrip.asm --payload payloads/phi_block_ok.json  --outputs R
jotnar run   phi_block_roundtrip.asm --payload payloads/phi_block_off.json --outputs R
```

| listing | shows | expected |
|---|---|---|
| `phi_block_roundtrip.asm` | φ-block downcast/upcast round-trip | `R=0` on the ok payload; `R≠0` off the subspace |
| `phi_scale_moment.asm` | `MUL` adds φ exponents exactly | `R=0` (order-2∘order-3 = order-5) |
| `seedless_projection_linear.asm` | `γₙ` projection is an exact integer linear map | `D=0` |

The exact / negative status is reproducible with the MCP `scope → declare →
certify` loop; the sealed claims (hashes) live in the workspace, not in this
repo.
