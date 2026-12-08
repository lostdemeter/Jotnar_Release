# jotnar-mcp

The MCP server for Jotnar. It exposes the assembler, the reference interpreter,
the certificate gate, and the publish seam as tools, and it is the agent's only
output channel: a numeric result is a listing plus a certificate, not a number
typed into a chat.

## Start here

`TUTORIAL.md` walks one section problem from a listing to a sealed certificate,
including the v2 declaration, the pass/fail gates, the T2 spelling, and the
common error surfaces. The `help` tool returns the same front door from inside
the MCP when the file is not readable. `V2.md` documents the v2 protocol; the
acceptance tests under `acceptance/` are the worked examples.

## Build and run

```sh
cargo build --release -p jotnar-mcp
```

The binary is `target/release/jotnar-mcp`. It speaks MCP over stdio; there is no
port and no daemon.

Environment:

| variable | meaning |
| --- | --- |
| `JOTNAR_ROOT` | Jotnar checkout (the language source of truth) |
| `JOTNAR_OUT` | where runs, listings, and certificates are written |
| `JOTNAR_PUBLISHED` | where frozen host-facing interfaces live |
| `JOTNAR_TARGETS` | default targets for `certify` (e.g. `nonfpu,rust`) |

## Register it with OpenCode

```jsonc
{
  "mcp": {
    "servers": {
      "jotnar": {
        "type": "local",
        "command": ["/path/to/Jotnar_Release/target/release/jotnar-mcp"],
        "cwd": "/path/to/Jotnar_Release",
        "environment": {
          "JOTNAR_ROOT": "/path/to/Jotnar_Release",
          "JOTNAR_OUT": "/path/to/Jotnar_Release/runs",
          "JOTNAR_PUBLISHED": "/path/to/Jotnar_Release/published",
          "JOTNAR_TARGETS": "nonfpu,rust"
        }
      }
    }
  }
}
```

## Agent mode

The server sends its doctrine to the client in the MCP `instructions` field.
Those instructions are the behavioural contract: the two lanes,
declare-the-fiber, claims-as-gates, and publish-as-the-only-seam.

A project-local skill/agents/commands set is maintained separately in the MCP
workspace and is not vendored in this crate. Keeping it out of the language
repository avoids a second, drifting copy of the agent contract.

## Tools

| tool | what it does |
| --- | --- |
| `scope` | declare whether a request is a Jotnar task |
| `numeric_model` | the T / T2 / F / I contract |
| `ops`, `explain` | search mnemonics; arity, signature, capability |
| `check` | assemble and bind a listing |
| `verify` | layouts and shapes resolve |
| `run`, `run_values` | execute on a payload; inspect decoded values |
| `trace` | per-op trace for a failing stage |
| `identify` | determined / free / dropped inputs, lossy ops |
| `certify` | the gate: parity or agreement, plus claims |
| `certify_artifact` | certify a pre-built artifact |
| `certify_chain`, `verify_chain` | compose certified listings |
| `verify_claims`, `verify_toolchain` | re-check a sealed certificate |
| `publish` | freeze a run as a host-facing binding |
| `t2_encode`, `t2_decode` | boundary conversion |
| `emit` | realize a listing for a target |
| `step` | training-step driver (interpreter lane; see boundaries) |

## The work order

```text
scope -> numeric_model -> ops/explain -> check -> verify -> run -> certify
                                                         identify (reverse)
```

Stop at the first failing stage and repair it. A refusal is a result.

## Boundaries

- **Two lanes.** Exact (`I`, `U8`, `Bool`, `T2`) is gated by interpreter/artifact
  parity; acceptance (`F`) is gated by declared agreement bounds. Parity means
  the emission added no spurious error — not that the evaluation was
  rounding-free.
- **This crate follows the linked core.** The registry is whatever the checkout
  provides; today that is 126 mnemonics. The training/autodiff surface (`ADAM`
  and the `*_BWD` ops) is part of the language core.
- **`step`** works on the interpreter lane. The `rust-step` realization needs
  the MCP `train` feature at runtime; without it the tool refuses by name
  rather than falling back.
- **Emitted C/Rust is not the integration surface.** `publish` is.

## Release candidates (experimental)

Some techniques are exposed as a **release-candidate** surface instead of a
trusted part of the loop. They are real and useful, but the current
understanding may be wrong, so they carry an explicit contribution request
rather than a certified promise.

Call `rc` to list them. Each entry names its `lane` (exact / acceptance /
measurement), the docs and example, and asks you to *improve, refute, or modify*
it with a reproducer and a gate or witness, then record the result.

Current entries: `t2_t_downcast`, `phi_block_roundtrip`, `phi_scale_moment`,
`gaussian_amplitude`, `seedless_projection`, `operator_vs_frame`. See
`docs/GEOMETRIC_DOWNCAST.md`, `demos/geometric-downcast/`, and
`acceptance/geometric-downcast/`.

The `rc` result is not a certificate (`certified: false`); a claim still needs
`scope -> declare -> certify`.

## Tests

```sh
cargo test -p jotnar-mcp
```
