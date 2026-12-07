# Stability — exact T2 matches Hugging Face past five tokens

Status: 2026-12-02. Priority: stability and fidelity to HF. The exact T2 path is
the trusted lane; the compressed/factorized path is not yet stable.

## The horizon test

Prompt `p1 = "The capital of France is"`, greedy, 8 new tokens.

| | tokens |
|---|---|
| HF f32 greedy | `12095, 13, 1084, 374, 279, 1429, 94451, 3283` |
| exact T2 KV | `12095, 13, 1084, 374, 279, 1429, 94451, 3283` |
| match | **true** |

Text: `" Paris. It is the most populous city"` — identical.

- prefill: 73.2 s (28 layers)
- full horizon: 523.8 s for 8 tokens
- the fifth-token barrier is passed; the exact lane does not accumulate error
  into a wrong token.

## The compressed path

The 28-layer section-factorized model at scenario B (q/gate 1024,
o/up/down 2048) gave:

- pre-norm rel 13%, logits rel 5.3%,
- `Paris → " ______"` — argmax flip on the first prompt.

The single-layer test did not compose. bf16 was irrelevant; the rank error
dominates. The compressed path is **not** admitted as stable.

## Completion contract

A job is complete iff its `manifest.json` exists with `state=done` and
`verdict=pass`. The next job starts only on that seal. No cron, no GPU-heat
polling; the seal is the deterministic event Hermes watches.

The horizon job sealed:

```
/tmp/opencode/jobs/stability/manifest.json
  state=done, verdict=pass, horizon=8, match=true
```

## What this establishes

- The exact T2 lane is geometric, deterministic, and faithful to HF over at
  least 8 generated tokens.
- The compressed lane is behind the same gate; it must pass this horizon test
  before it is considered a representation.
- Stability is the admission criterion, not speed.

## Next

1. Broaden the horizon: more prompts, longer generations, and a pass/fail
   manifest per prompt.
2. The compressed lane needs either a higher rank (r=2048 for q/gate) or exact
   weights on the sensitive layers, and must then pass the same horizon gate.

## Broader set — 4 prompts × 8 tokens

All four prompts are 5 tokens (the prefill length); 8 greedy tokens each,
exact T2 KV vs HF f32.

| prompt | exact T2 = HF f32 | match |
|---|---|---|
| p1 "The capital of France is" | `Paris. It is the most populous city` | ✓ |
| p2 "The capital of Japan is" | `________.\nTokyo\nOsaka` | ✓ |
| p3 "The capital of Italy is" | `Rome. It is also the largest city` | ✓ |
| p4 "The opposite of hot is" | `cold. The opposite of fast is slow` | ✓ |

Token sequences are identical, including the p2 blank-underscore/Tokyo/Osaka
behavior and the p4 multi-sentence completion. The set sealed at
`2026-12-02T17:39:50` (≈26 min for the new prompts) with:

```
/tmp/opencode/jobs/stability/set/manifest.json
  state=done, verdict=pass, all_match=true
```

Per-prompt seals live at `/tmp/opencode/jobs/stability/<pid>/manifest.json`;
each has `state=done` and `verdict=pass`. The next job starts only on that
seal — no cron, no GPU polling.

The exact lane is stable across the set. The compressed lane remains excluded
until it passes this same gate.
