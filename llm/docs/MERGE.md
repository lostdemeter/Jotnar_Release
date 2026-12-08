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

## Behavior — gate suite (2 tasks)

| α | add_f32 | iadd_on_f32 | model_ok |
|---:|---|---|---|
| 0.00 | no tool calls | no tool calls | 0/2 |
| 0.25 | check + verify | no tool calls | 1/2 |
| 0.50 | check + verify | check + verify | 2/2 |
| 1.00 | check + verify | check + verify | 2/2 |

## Behavior — full suite (16 tasks)

| α | passed | tasks passed |
|---:|---:|---|
| 0.25 | **10/16** | plot_explain, plot_edges, plot_gray_info, calc_explain, remember_recall, workspace_notes, workspace_python, template_csv_mean, template_csv_filter, template_text_upper |
| 0.50 | 7/16 | plot_explain, plot_edges, remember_recall, workspace_python, template_csv_filter, template_json_count, template_sum_numbers |
| 1.00 | 8/16 | plot_explain, plot_edges, remember_recall, workspace_notes, workspace_python, workspace_script, csv_stats, template_csv_filter |

The pass sets are different, not nested. α=0.25 passes `calc_explain`,
`plot_gray_info`, and `template_text_upper`, which the instruct endpoint
fails; α=1 passes `workspace_script` and `csv_stats`, which α=0.25 fails.

## What it says

1. **There is no monotone behavioral ladder.** On the 16-task suite, α=0.25
   scores 10/16, α=0.5 scores 7/16, and the instruct endpoint scores 8/16. The
   interpolants are not ordered; the instruct endpoint is not the best model on
   this suite.
2. **Behavior is task-specific.** The pass sets differ rather than nest. A
   single scalar (α, KL, or a total score) cannot rank these checkpoints for a
   capability; the per-task profile is the result.
3. **The 2-task gate suite was misleading.** It suggested a clean 0.25 → 0.5
   threshold; the 16-task suite does not reproduce that ordering. Two tasks is
   not a behavioral instrument.
4. **The decision/distribution split still holds.** At α=0.25 the next-token
   decision is instruct-like (top-1 1.00) while the distribution is still close
   to base (KL 4.2e-3). But behavior is not predicted by either: that model
   passes 10/16.
5. **Architecture is fixed.** The graph hash is identical at every α; every
   difference above is weight magnitude.

## Caveat on resolution

The 1.5B is near the floor of this suite (the 7B scores 16/16), and each task is
a single deterministic run. A difference of 2–3 tasks is not a reliable
capability ordering. A follow-up should repeat the suite per checkpoint and/or
use a larger benchmark before drawing a capability conclusion. What is solid is
the non-nesting: the checkpoints fail different tasks.

## Implication

The merge tool generalizes directly: base + a fine-tune is the same
interpolation with a different `b`. The study should score merges on two axes:

- **distributional distance** (KL to each parent, top-k overlap), which the
  logit probe measures at ~1e-6 resolution;
- **behavior** (task suite), which does not move with KL.

α=0.25 is the interesting point: base-like distribution, instruct decisions,
and the best total on the 16-task suite. That is not a quality claim — the
suite is small and single-run — but it is a clear warning that "closer to the
instruct endpoint" is not the same as "better", and that merge studies must
report per-capability profiles.

## Reproduce

```sh
python llm/tools/model_merge.py --a BASE --b INSTRUCT --out OUT \
  --snap SNAPSHOT --sweep 0,0.25,0.5,0.75,1
```

The output work dir is built once; each α rewrites the weight streams and
restarts the probe. The graph hash is asserted equal before interpolation.
