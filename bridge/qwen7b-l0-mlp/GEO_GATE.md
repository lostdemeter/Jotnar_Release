# Geometric acceptance gate — first result

Status: 2026-12-04. Experiment, not a certificate. The gate is a Jotnar listing
head trained by `jotnar-fit` on frozen Qwen2-7B hidden states. No LoRA, no SFT,
no PEFT, no activation steering, no templates.

## Setup

- Tasks: `freeform_tasks.make_tasks` — 8 families × variants, generated.
- Plans: Qwen2-7B (fp16 body + fp32 residual lane), planner JSON with
  `workspace_run.code_lines`, temperature 0.7, up to 4 samples per task.
- Feature: the last-token hidden state of `prompt + generated plan` (3584-d).
- Label: task success from the task checker; also parse/runs.
- Head: `softmax(F @ W)` with MSE-to-onehot, trained by `jotnar-fit`
  (interpreter VJP + host Adam). PCA-64 fitted on training tasks only.
- Split: train on seed 42 (48 tasks × 4 = 192 plans); test on seed 99
  (24 tasks × 4 = 96 plans). Hyperparameters chosen on a task-level split of
  seed 42.

## Data

| split | plans | parse | runs | task |
|---|---:|---:|---:|---:|
| train (seed 42) | 192 | 144 | 51 | 51 |
| eval (seed 99) | 96 | 70 | 23 | 23 |

`runs == task` for every plan in both splits: on this suite, a plan that
executes also produces the right answer, and a plan that fails is dominated by
the model's **pandas prior** (blocked by the stdlib gate) or a syntax error.
So the gate is effectively predicting *executability*, which happens to equal
correctness here.

## In-distribution result (new instances, seen families)

Chosen by validation: `d=64, lr=0.02, 100` steps.

| metric | value |
|---|---:|
| gate AUC (task) | **0.945** |
| mean-logprob AUC (confidence baseline) | 0.575 |
| gate AUC (runs) | 0.945 |
| accuracy @ 0.5 | 0.938 |

Per-task selection (4 sampled plans each):

| policy | success |
|---|---:|
| first sample | 6 / 24 |
| gate argmax | **11 / 24** |
| gate first-accept ≥ 0.5 | 12 / 24 |
| oracle best-of-4 | 15 / 24 |

The oracle is 15/24 because the three `csv_*` families never succeed at this
temperature (the pandas prior is absolute), so 9 tasks have no successful
sample. The gate captures 11 of the 15 achievable tasks.

## Is it plan quality or task identity?

Both:

- **Between-task AUC 1.000**: task-mean score perfectly ranks families by
  success rate (csv ≈ 0.06, numbers_sum ≈ 0.70).
- **Within-task AUC 0.905** (mean over 14 mixed tasks): it ranks plans of the
  *same* task, so it is not only family identity.
- Argmax picks a success in 10/14 mixed tasks.

## The honest limit: no out-of-family transfer

Leave-one-family-out (train on 7 families, score the held-out family on seed
99, fixed `d=64, lr=0.02, 100`):

| held-out family | n | pos | AUC | argmax |
|---|---:|---:|---:|---:|
| json_count | 12 | 3 | 0.333 | 0/3 |
| json_sum | 12 | 4 | 0.469 | 1/3 |
| numbers_sum | 12 | 7 | 0.257 | 1/3 |
| text_upper | 12 | 6 | 0.639 | 2/3 |
| word_count | 12 | 3 | 0.481 | 0/3 |
| csv_filter/group/mean | 12 each | 0 | — | — |

**Macro AUC 0.436 over the 5 families with positives** — at or below chance.

So the gate learns *family-specific* failure cues (pandas vs stdlib, indentation,
JSON shape). It generalizes to new instances of a known family, but not to a
new family.

## Structural features: the OOD fix is the preflight

Added 12 execution-free plan features (JSON parsed, AST-valid, stdlib-only,
non-stdlib import count, import count, line count, control-flow count, writes a
file, f-string, paren balance, code length, mean line length) and retrained the
same Jotnar head. Three ablations, same seeds, same trainer:

| head | in-dist AUC | within-task | argmax | LOFO AUC |
|---|---:|---:|---:|---:|
| hidden | 0.945 | 0.905 | 11/24 | 0.436 |
| struct | **1.000** | **1.000** | **15/24** | **1.000** |
| both | 1.000 | 1.000 | 15/24 | 0.880 |

The structural head is perfect, in and out of family. But look at what it is:

```
parsed & ast_ok & stdlib_only
```

matches runs/task on **188/192** train plans and **94/96** eval plans. Those
are exactly the agent's existing preflight conditions: JSON parse, the AST
syntax gate, and the stdlib import allowlist. So the head has learned the
preflight, and on this suite preflight == success.

Implications:

- OOD is not solved by a better model here; it is solved by family-agnostic
  static checks the agent already has.
- The hidden state adds nothing beyond preflight, and the 76-d concat is
  *worse* OOD (0.880) than struct alone.
- The suite has almost no **preflight-passing-but-wrong** plans: only 2/96
  eval plans pass preflight and fail at runtime (both `text_upper`). So there
  is no semantic-correctness signal for a model-level gate to learn.

The honest conclusion: this suite is preflight-dominated. A gate that predicts
"will this run" is not a free-form gate; it is the preflight with a learned
calibration. To test a real model-level gate, the suite needs plans that
execute but produce the wrong answer.

## What this means

- It is a real model-level, geometric result: a listing head trained on frozen
  Qwen features lifts selection from 6/24 to 11/24 (oracle 15/24) on new
  instances of known families.
- It is **not** a general free-form acceptance gate. On an unseen task family it
  is at chance. A "router" or "triage" is the accurate name.
- Because `runs == task` here, the gain is largely "reject the plan that will
  not execute." That is useful, but it does not demonstrate semantic
  correctness prediction.
- The 3 csv families are a model-prior failure, not a selection failure; no
  gate can fix them. The ceiling stays 15/24.

## Reproduce

```sh
cargo build --release --bin jotnar-fit
export TMPDIR=/tmp/opencode/tmp
python3 bridge/qwen7b-l0-mlp/geo_gate_data.py \
  --seed 42 --variants 6 --samples 4 --temp 0.7 \
  --out /tmp/opencode/jobs/geo_gate/train42.npz
python3 bridge/qwen7b-l0-mlp/geo_gate_data.py \
  --seed 99 --variants 3 --samples 4 --temp 0.7 \
  --out /tmp/opencode/jobs/geo_gate/eval99.npz
python3 bridge/qwen7b-l0-mlp/geo_gate_train.py
python3 bridge/qwen7b-l0-mlp/geo_gate_lofo.py
```

## Does not prove

- Semantic correctness prediction; `runs == task` on this suite.
- Transfer to unseen task families; LOFO is at chance.
- Any improvement to the frozen v7 agent stack; v7 is unchanged.
- That the gain survives a real agent loop with repair; this is offline
  selection, not an end-to-end run.

## Next

The harder suite has now been built; see `GEO_GATE_HARD.md`.

- With every candidate passing preflight, the hidden-state head reaches
  **AUC 0.961 and 46/48 strict** on seen families (preflight-only 0.507).
  That is real semantic signal beyond the static checks.
- Leave-one-family-out is still **AUC 0.525**: the linear probe does not
  transfer to an unseen family.
- Next diagnostics: a text n-gram baseline (is the contrast learnable across
  families at all?) and a nonlinear hidden head (`MATMUL → SILU → MATMUL`).
- Wiring the gate into the loop now adds little on the easy suite: the existing
  preflight already rejects the malformed/pandas plans, which is what the
  structural head learned. It would matter on the harder suite, within seen
  families.
