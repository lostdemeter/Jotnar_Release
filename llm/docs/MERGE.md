# Checkpoint interpolation — Qwen2.5-1.5B base → Instruct

The simplest task vector: interpolate every weight between the base and the
instruct checkpoint.

```
θ(α) = (1 − α)·θ_base + α·θ_instruct
```

Nothing else changes. All streams keep their shapes, so the graph hash is
identical at every α — this is a pure weight experiment.

## Method

- Parents: Qwen2.5-1.5B (base) and Qwen2.5-1.5B-Instruct, both converted to
  f16 streams, lean layout.
- Interpolation: all `decode_io` f16/f32 weight streams plus
  `embed_f32.npy`. KV caches and frame files are copied, not averaged.
- Measurement: the f32 `LOGITS` probe on 8 fixed prompts, compared with each
  parent (KL, top-1, top-5).
- Behavior: the Longboat gate suite (`add_f32`, `iadd_on_f32`) at
  α = 0, 0.25, 0.5, 1.
- Graph: `c7477cb1c2bff020` for every α; `same=True`.

## Distributional distance

| α | KL(base‖θ) | KL(instr‖θ) | top-1 vs base | top-1 vs instr | top-5 vs base | top-5 vs instr |
|---:|---:|---:|---:|---:|---:|---:|
| 0.00 | 0 | 1.231e-1 | 1.00 | 0.88 | 1.00 | 0.85 |
| 0.25 | 4.249e-3 | 7.993e-2 | 0.88 | 1.00 | 0.95 | 0.90 |
| 0.50 | 1.795e-2 | 4.041e-2 | 0.88 | 1.00 | 0.95 | 0.90 |
| 0.75 | 4.582e-2 | 9.967e-3 | 0.88 | 1.00 | 0.93 | 0.93 |
| 1.00 | 8.677e-2 | 0 | 0.88 | 1.00 | 0.85 | 1.00 |

The parents are not symmetric: KL(base‖instr) = 0.123 at α=0,
KL(instr‖base) = 0.087 at α=1. The base is more surprised by the instruct
checkpoint than the other way round.

## Behavior (gate suite, 2 tasks)

| α | add_f32 | iadd_on_f32 | model_ok |
|---:|---|---|---|
| 0.00 | no tool calls | no tool calls | 0/2 |
| 0.25 | check + verify | no tool calls | 1/2 |
| 0.50 | check + verify | check + verify | 2/2 |
| 1.00 | check + verify | check + verify | 2/2 |

## What it says

1. **The tuning direction is not a scalar.** At α=0.25 the next-token decision
   is already instruct-like on all 8 prompts (top-1 1.00), while the model is
   still distributionally close to base (KL 4.2e-3) and still fails the second
   tool task.
2. **Distribution and behavior move at different rates.** By α=0.5 the model
   passes both tasks, while its KL to each parent is of the same order
   (1.8e-2 vs 4.0e-2). A merge cannot be judged on KL alone.
3. **The behavioral threshold is between 0.25 and 0.5 on this suite.** Two
   tasks is a coarse instrument; the 16-task suite would locate it properly.
4. **Architecture is fixed.** The graph hash is identical at every α; every
   difference above is weight magnitude.

## Implication

The merge tool generalizes directly: base + a fine-tune is the same
interpolation with a different `b`. The study should score merges on two axes:

- **distributional distance** (KL to each parent, top-k overlap), which the
  logit probe measures at ~1e-6 resolution;
- **behavior** (task suite), which does not move with KL.

α=0.25 is the interesting "base-like distribution with instruct decisions"
point; α=0.5 is behaviorally instruct on this suite. Neither is a claim about
general quality — that needs a larger benchmark.

## Reproduce

```sh
python llm/tools/model_merge.py --a BASE --b INSTRUCT --out OUT \
  --snap SNAPSHOT --sweep 0,0.25,0.5,0.75,1
```

The output work dir is built once; each α rewrites the weight streams and
restarts the probe. The graph hash is asserted equal before interpolation.
