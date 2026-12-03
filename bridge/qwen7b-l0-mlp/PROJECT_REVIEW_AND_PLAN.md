# Project review and forward plan

Status: 2026-12-03, after the decision-ordered experiment. Scope: the
geometry-first Qwen2-7B program in this repo, not the separate yarn-ball
integer suite.

## 1. Where the project stands

### Proven and sealed

- **Exact T2 28-layer path** runs Qwen2-7B and matches HF f32 token-for-token
  for 8 greedy tokens on four prompts:
  - p1 chain `e8fd42b6a45a`, logits `96b387252a62`, rel `2.363e-3`, argmax 5/5
  - p2 chain `6af4ec454a61`, logits `4c8cb8870c84`, rel `1.699e-3`, argmax 5/5
  - p1 `Paris. It is the most populous city`
  - p2 `________.\nTokyo\nOsaka`
  - p3 `Rome. It is also the largest city`
  - p4 `cold. The opposite of fast is slow`
- Stability set sealed at `/tmp/opencode/jobs/stability/set/manifest.json`
  (`state=done`, `verdict=pass`, `all_match=true`).
- Shape/dose/topology descriptions are real and partly certified:
  common strand ~99% of raw stream energy; idea rank ~500–800 for 90%;
  edits ~97% orthogonal (section); funnel layers 26–27 collapse edit rank
  (`223 → 60 → 14`) and concept discriminant (`~.48 → .39 → .19`);
  dose is a bounded readout gauge in the ball (≤3.5%) and readout-active in
  the funnel (≥15%); 16/84 loop cases carry a π Berry phase; signed cover
  certificate at l22. Certificates: `certificates/qwen-shape-decompose-l10/`,
  `qwen-sign-cover-l22/`, `qwen-dose-regime/`.

### Closed: lossy compression of the ball

Every attempt fails the same generation gate:

| attempt | size | gate result |
|---|---|---|
| section factorization, all layers, r=2048 (B+) | ~10 GB bf16 | fail; first divergence tokens 1–5 |
| near-full r=2500 on larger corpus | ~13.8 GB bf16 | fail at token 0, all four |
| every layer factorized alone, r=2048 | one layer | each layer flips ≥1 prompt |
| u16 exact `e`-plane | ~53 GB | exact, but slower (64–94 s/token vs 62) |
| residual-ordered pivoted QR, l12 r=1024 | one layer | worse than SVD; only p2 matched |
| decision-ordered abs score, l12 r=1024 | one layer | 0/4; worse than variance |
| decision-ordered signed score, l12 r=1024 | one layer | 1/4 (p2 only); much larger weight error |
| variance exact SVD, l12 r=1024 | one layer | 1/4 (p2 only) |

The decision-ordered result is the cleanest closure of the "ordered, not
averaged" hypothesis: at the same rank and basis, ordering by decision effect
does not preserve more tokens than variance. The information is in the
discarded directions, and a first-order decision score is not a sufficient
certificate.

### The rank lesson (settled)

- An activation/section rank is an energy count on visited data. It is a
  description, not a function guarantee.
- SVD truncation is optimal for average Frobenius energy, not for the top-1
  decision margin.
- Per-layer errors do not compose; residual and nonlinearity create new
  directions.
- Do not promote an energy rank — or an ordered rank — to a format decision.
  Only exactness or a certified function-level bound below the decision margin
  is admissible.

### Open: the work is now systems, not rank theory

- Exact lane cost: ~6.525B params at 10 B/param ⇒ ~61 GB cache; decode
  ~62 s/token; prefill 5 tokens ~70–77 s; 8-token horizon ~504–524 s.
- 61 GB exceeds the ~49 GB page cache, so every token re-reads GBs from disk.
- The decode driver rebuilds a per-`T` binary and re-encodes the KV planes in
  Python each step; that overhead is on top of the weight reads.
- No persistent 7B service, and the supervisor is a fixed two-step pipeline,
  not a general queue.
- The stability set is four prompts. It is enough to kill bad compressions but
  too narrow for production admission.

## 2. The decision

**Exactness is the reference; no lossy compression is admitted.** The project
now optimizes and operates the exact lane. The bf16/fp16 PyTorch lane is an
interim production engine only if it is itself gated against the exact
reference; it is not a format decision and it does not replace the exact lane.

The bottleneck is bandwidth, storage layout, batching, and persistence — not
the rank of the ball.

## 3. The plan

### W0 — Freeze and hygiene (immediate)

- Checkpoint the working tree: the decision-ordered experiment, its manifest,
  the reports, and the existing certificates. Nothing is committed today.
- Decide the u16 state deliberately. Recommended: keep the u16 branch in the
  tree but make int32 the default exact baseline (fastest known exact path),
  then replace it with a lossless packed cache (W1). Document the choice.
- Re-seal the exact baseline (hash + 4/4) after any cache/encoding change.
- Do not delete manifests or certificates.

**Gate:** clean, documented tree; exact baseline re-sealed with p1
`e8fd42b6a45a` and 4/4.

### W1 — Exact-lane performance (highest value)

1. **Lossless packed cache.** The `e` plane is a rung index in `[0,65535]`, so
   u16 is lossless. Pack `s` and `z` into bitfields instead of one byte each.
   10 B/param → ~8 B (u16) → ~7.25 B (packed s/z) ⇒ ~47 GB, which can fit the
   page cache. Use a native u16 inner loop (no u16→int32 widening) to avoid the
   slowdown seen in the first u16 attempt.
2. **Batch decode.** Run N independent requests through one weight pass. If the
   decode is I/O-bound, time per token falls roughly as 1/N; a batch of 8 is
   the first target. This is the single biggest throughput lever.
3. **Persistent KV service.** Keep KV planes in memory and in T2 form; stop
   rebuilding a binary and re-encoding the cache every step. One long-lived
   process, hash-pinned state.
4. **Cache-locality / loop order.** Only after the above; GEMM tiling and
   weight layout for the actual read pattern.

**Gate for every item:** p1 chain `e8fd42b6a45a`, p2 chain `6af4ec454a61`,
4/4 8-token HF match, argmax 5/5, plus measured cache size and tokens/s.
A speed win that changes the hash is a lossy change and is rejected.

### W2 — Autonomy runtime

- Generalize `pipeline_supervisor.py` into a job queue: a job starts only when
  every dependency has `state=done` and `verdict=pass`; a fail stops the queue
  and seals the queue manifest as fail.
- Watchdog on heartbeat freshness, not GPU polling. A stale `running` job is
  marked failed.
- Extend the OpenAI-compatible service from the block demo to the 7B path:
  `/health`, `/v1/models`, `/v1/jotnar/state`, deterministic step hash.
- Failure policy: no silent fallback from exact to fast. The manifest records
  the lane that produced the output.

**Gate:** a multi-job run where each job seals and the next starts only on
pass; an injected fail stops the queue; the same prompt yields the same step
hash twice.

### W3 — Two-lane interim (only if interactive latency is required)

- Fast lane: fp16/bf16 PyTorch forward/generate on the 3090 Ti (~15 GB),
  greedy, deterministic at the token level. The fp16 lane already matches HF
  f32 4/4 on the current set; re-gate it on the expanded set.
- Reference lane: exact T2, run on the stability set and on a sampled audit of
  fast-lane outputs.
- Route by workload: interactive → fast; audit/batch → exact. Record the lane
  in every manifest.

**Gate:** fast lane matches the reference on the expanded set; the exact audit
sample matches; no output is labelled exact unless it came from the exact lane.

### W4 — Evaluation and residual research (deprioritized)

- Expand the stability set to ~20–50 held-out prompts, 16–32 tokens, with
  cached HF f32 references. The four-prompt gate is too easy to overfit.
- Optional: the r=2048 single-layer decision-order boundary test. Expected
  value is low: the full-model B+ r=2048 already failed, and the r=1024
  decision order did not beat variance.
- The only admissible future compression is a function-level error bound with
  a declared source (`assert_max_abs`) proven below the decision margin. The
  near-full r=2500 failure at token 0 says that margin is very tight.
- Keep the shape/dose/topology results as descriptions and certificates. They
  explain why compression fails; they do not license a format change.

## 4. Suggested sequence

| session | deliverable | gate |
|---|---|---|
| A | freeze tree; decide u16; expand stability set with cached HF refs | clean tree, exact 4/4 + expanded set |
| B | lossless packed cache + native u16 | hash unchanged, 4/4, cache < page-cache budget, faster |
| C | batch decode N=8 + persistent KV service | each sequence 4/4, throughput measured |
| D | job queue + watchdog + 7B service | multi-job seals; fail injection stops queue |
| E | (optional) two-lane routing + audit | fast lane gated against exact |

## 5. Decision points

1. **Exact-only or two-lane?** Exact-only is faithful but ~1 token/min; two-lane
   gives interactive throughput with the exact lane as auditor. Recommendation:
   two-lane interim, exact lane as the north star.
2. **u16: revert or pack?** Recommendation: default int32 now; build lossless
   packed u16 next. Do not leave the slower u16 as the default.
3. **Evaluation breadth:** four prompts is not enough for production. Approve
   the expanded set before calling anything "stable".
4. **Commit policy:** the whole tree is uncommitted. Approve a checkpoint
   commit so the experiment and certificates are not lost.

## 6. Risks

- The packed 47 GB cache may still miss the page cache under other load; the
  hash gate protects correctness, not the speed target.
- Batching increases peak memory and listing complexity; gate every sequence
  independently.
- The fast lane can drift; never label it exact, and audit it against the exact
  lane.
- Runtime complexity can hide failures; keep the completion contract simple
  (`state=done` + `verdict=pass`) and make every failure seal a fail.
- The uncommitted tree is the largest immediate project risk.
