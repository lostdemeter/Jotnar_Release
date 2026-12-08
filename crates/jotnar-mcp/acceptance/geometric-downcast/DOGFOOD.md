# Dogfood / RC usability task — geometric downcast

A task for a fresh session: exercise the release-candidate surface and the
geometric-downcast examples as a user, then report. Do not modify the repo; do
not commit.

## Run

```sh
cargo build -p jotnar-mcp --bin jotnar-mcp-v2
JOTNAR_ROOT=. JOTNAR_OUT=/tmp/jotnar-dogfood JOTNAR_TARGETS=nonfpu \
  target/debug/jotnar-mcp-v2        # stdio JSON-RPC 2.0
```

`initialize`, then `tools/list` and `tools/call`.

## Exercise

1. `help` and `tools/list`: is `rc` listed? does the startup instruction mention
   the release-candidate surface?
2. `rc`: six entries (`t2_t_downcast`, `phi_block_roundtrip`,
   `phi_scale_moment`, `gaussian_amplitude`, `seedless_projection`,
   `operator_vs_frame`), `status: "experimental"`, `certified: false`, a clear
   `notice`, and per-entry `lane`/`summary`/`docs`/`example`/`contribute`.
3. `rc {id}` for each; an unknown id must be a clear error, not a panic.
4. The acceptance here (`PROMPT.md`): ok payload passes `assert_zero`; off
   payload is a certified negative (`verdict: fail`, `first_nonzero`).
5. `demos/geometric-downcast/`: the three listings `check`; the payloads give
   `R=0` (ok, scale), `R!=0` (off), `D=0` (seedless) as the README claims.
6. The docs `docs/GEOMETRIC_DOWNCAST.md`, `llm/docs/QWEN_PROTOCOL.md`: claims
   clear and consistent; any wrong path, stale number, or overclaim.

## Report

Worked (with tool calls) / issues by severity (correctness, usability,
robustness) with reproducer + suggested fix / merge verdict.
