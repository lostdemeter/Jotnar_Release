# W3 — two lanes: fast fp16 and exact T2

Status: 2026-12-03. The fast lane is the production/interactive engine; the
exact T2 lane is the reference and audit lane. Every manifest records its lane.

## Lane matrix (p1–p8, 8 greedy tokens, vs HF f32 full forward)

| lane | match |
|---|---|
| fp16 cache | 7/8 (p5 near-tie) |
| **fp16 full** | **8/8** |
| bf16 cache | 7/8 (p5) |
| bf16 full | 7/8 (p3) |

The checkpoint is bf16. The **fp16 full-forward** forward matches the f32
reference on the expanded set, including p5. The cache path (both fp16 and
bf16) flips p5 — the same near-tie the HF f32 cache flips. The fast lane
therefore uses `use_cache=False` full-forward greedy.

Gate manifests: `/tmp/opencode/jobs/fast/{fp16,bf16}_{cache,full}/manifest.json`
(fp16 full = pass 8/8).

## Fast lane (`qwen_fast.py`)

- Loads fp16 on the 3090 Ti, greedy, `generate(text, n, protocol)`.
- `--dtype fp16 --protocol full` on p1–p8: **8/8**, verdict pass.
- Arbitrary prompts are supported (variable length), but outputs are
  `lane=fast` and `verdict=unverified` unless a prepared reference exists.

## Two-lane endpoint (`qwen_http.py`)

`POST /v1/chat/completions` takes `lane`:

- `lane=fast` (default): fp16 full-forward. A prepared p1–p8 prompt is audited
  against the f32 full (`match`/`verdict=pass`); an arbitrary prompt is
  `verdict=unverified`. The model is `qwen2-7b-instruct-fp16-fast`.
- `lane=exact`: T2 exact, prepared p1–p8 only; `verdict=pass`; the model is
  `qwen2-7b-instruct-t2-exact`. Unknown prompts are refused with 400.

`/v1/models` lists both; `/health` and `/v1/jotnar/state` report both lanes.
Async jobs accept the same `lane`.

Test on `:8901`/`:8902`:

| request | result |
|---|---|
| fast p5, n=8 | `" a city of contrasts. It is a"`, tokens `[264,3283,315,82279,13,1084,374,264]`, match true, **pass** |
| fast arbitrary, n=8 | `" The sea, with its vast expanse"`, **unverified** |
| exact p5, n=2 | `" a city"`, **pass** |
| exact p1, n=2 | `" Paris."`, **pass** |
| async fast p5 | queued → done, lane fast |

## Gate

- Fast lane: 8/8 on p1–p8 vs the f32 full-forward reference.
- Exact lane: 8/8 on p1–p8 (B=8 unique, sealed).
- p5's near-tie is resolved by the full-forward protocol in both lanes.
- No output is labelled exact unless it came from the exact T2 lane.

## Next

1. Two-lane queue: audit jobs → exact, interactive → fast; the queue already
   seals per-job manifests and can carry a `lane` field.
2. Keep the fast lane's cache path for speed, with a p5-style near-tie audit,
   or keep full-forward (the current choice).
3. Variable-length/short-prompt prefill for the exact lane; deployment to
   Hermes with lane routing.
