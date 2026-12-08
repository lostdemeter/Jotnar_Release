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

`pipeline/` holds the compiler-side slice: `jotnar downcast` applies
lane-qualified rewrites (`phi_scale`, `roundtrip_elide`, `precompose`) and can
gate them on a payload. See `pipeline/README.md`. `qwen/` is the real
Qwen2.5-1.5B rank → fold → artifact case.

The exact / negative status is reproducible with the MCP `scope → declare →
certify` loop; the sealed claims (hashes) are study-workspace artifacts, not in
this repo.

**`verify` note:** `verify` reports the `GATHER` outputs (`D`, `U`) as `UNKNOWN`
— static shape inference is conservative for dynamic gather — even though the
listing runs and certifies byte-exactly. `run`/`certify` are authoritative
(`R=0`).

**CLI:** `run.sh` needs the `jotnar` CLI (`cargo build --release -p jotnar`);
without it, use the MCP `check`/`run` tools, which give the same results.
