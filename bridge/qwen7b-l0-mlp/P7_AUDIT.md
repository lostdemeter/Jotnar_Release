# p7 near-tie audit — the exact lane resolves it

Status: 2026-12-03. The fp16 full-forward first diverges on p7 at token index
32. Here the p7 prompt + the first 32 f32 gold tokens (**37-token prefix**) is
fed to the f32 model and to the exact T2 chain; the next token is compared.

## Result

| next token at index 32 | top-1 | top-2 | margin |
|---|---|---|---:|
| f32 gold | **7407 ` located`** (20.3549) | 279 ` the` (20.3451) | **0.0098** |
| exact T2 | **7407 ` located`** (20.3426) | 279 ` the` (20.3308) | **0.0118** |
| fp16 full-forward | 279 ` the` | — | — |

- The f32 margin is **0.0098 logits**: a true near-tie.
- The exact T2 preserves the f32 ordering and chooses ` located`; **exact == gold**.
- The fp16 full-forward crosses the margin and chooses ` the` — the observed
  first divergence.
- Exact chain over 37 tokens: **216.4 s** (S=37 prefill attention + 37-row MLP).

Artifacts: `exact_prefix_audit.py`,
`/tmp/opencode/jobs/audit/p7_prefix37.json`.

## Reading

- The p7:32 failure is a **near-tie decision**, not accumulated drift.
- The exact T2 error (~2e-4 relative) is below the 0.0098 margin; the fp16 error
  (~2e-3 relative) is above it. A near-tie guard that falls back to the exact
  lane at this margin recovers the token, and the fast lane continues on the
  gold path.
- This is the first direct validation of the hybrid: **fast 15 GB lane for the
  body, exact lane only at the near-ties**. The 30-bit exact lane is justified
  as the fallback/reference, not as the main engine.

## Caveat

This is a **teacher-forced** audit: the exact lane is given the f32 gold prefix,
which the fp16 full already matches for the first 32 tokens. It proves the exact
lane's decision at the near-tie. A free-running exact 36-token run is the full
generation confirmation and remains optional; the fallback design uses exactly
this prefix (the fast prefix is the gold prefix up to the near-tie).

## Next

1. Add the top-2 margin to the drift harness and choose a pre-registered
   threshold (e.g. margin < 0.05 logits).
2. Prototype the fallback: at each step, if the margin is below threshold, run
   the exact prefix forward (or a KV-advance) and take its token; gate on the
   128-token set.
3. Optionally, the free-running exact 36-token p7 run.
