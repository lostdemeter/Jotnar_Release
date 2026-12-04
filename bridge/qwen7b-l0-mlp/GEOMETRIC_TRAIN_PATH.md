# Geometric training path — what the lane can and cannot reach

Status: 2026-12-04. On branch `qwen7b-bridge`. This note records a validation
and a boundary, not a certificate.

## The lane

Jotnar's geometric trainer is `jotnar-fit` (source `src/bin/jotnar-fit.rs`):

- the **listing** is the forward graph, run by the interpreter;
- the loss is the `L` stream; `jotnar::grad::grad` seeds it with ones and walks
  the tape in reverse;
- `--params` names the `F64` streams to differentiate;
- Adam (`0.9 / 0.999 / 1e-8`) is applied on the host over the payload;
- outputs are written as raw little-endian `f32`.

This is a real training loop. It is **not** a PyTorch fine-tuner and it does
not import a pretrained model.

## Validation (`demos/geo-train/`)

Built `jotnar-fit` and `jotnar-emit-train` (12 s), then trained two listings:

| problem | objective | result |
|---|---|---|
| `P = X @ W`, `L = (P-Y)^2` | recover a known 3x2 matrix | `max|W-W_true| = 2.4e-7` (f32) |
| `S = softmax(X @ W)`, `L = (S-T)^2` | two-blob classification | 100% train / 100% val |

Loss for the regression: `433 -> 0.0` train, `458 -> 0.0` val. So the forward,
VJP, and Adam all agree end-to-end.

## The boundary that decides the target

`grad::grad` (and therefore `jotnar-fit`) differentiates only:

```text
ADD SUB MUL DIV RELU SILU GELU MATMUL MATMUL_BIAS
MATMUL_BIAS_RESIDUAL MATMUL_BIAS_GELU LAYERNORM SOFTMAX TRANSPOSE
```

There is **no VJP for `RMSNORM`, `ROPE`/`ROTARY`, or GQA attention**. Qwen2's
forward needs all three. The `demos/qwen2-7b/*` graphs are `T2` inference
listings, and `ADAM` and every `*_BWD` op are `t2_supported: false`.

Consequences, stated plainly:

1. **Qwen2-7B cannot be fine-tuned in this lane.** You cannot backprop through
   a forward the VJP does not cover, and you cannot train the T2 graphs because
   `ADAM`/`*_BWD` are refused for `T2`.
2. A small **listing-defined model** trains fine, but it cannot generate
   free-form code as well as Qwen; swapping it in is a downgrade.
3. A **head on Qwen hidden states** trains fine *if* its loss is defined on the
   head's own output (offline targets), because Qwen stays frozen and is only
   used to produce features. This is the only model-level geometric path.

## Tractable geometric options

| option | what trains | targets | honest limit |
|---|---|---|---|
| **A. Geometric reranker** | listing scorer over `k` Qwen candidates | picks the runnable/correct candidate; no templates | needs `k` generations at inference; shallow scorer may miss semantic errors |
| **B. Geometric acceptance gate** | listing classifier on the hidden state at the plan position | accept/retry malformed plans before execution | catches likely-fail plans, not subtle wrong output |
| **C. Small standalone navigator** | listing model over compact state | next action/tool | weaker than Qwen at code generation |

Option A or B is a genuine model-level, geometric intervention that does not
touch Qwen's weights and does not use LoRA/SFT/PEFT/steering. Both are gated
by the free-form task set (syntax, runs, task success), not by templates.

## Recommendation

Start with **B**, the acceptance gate, then grow it into **A** if the signal
holds:

- one Qwen forward per plan (cheap) to capture the hidden state;
- labels from parse + sandbox execution (objective, no human labels);
- a Jotnar listing head (`MATMUL` + `SOFTMAX`, MSE-to-onehot) trained by
  `jotnar-fit` on a train/held-out split;
- gate: does the head cut malformed plans / raise task success on held-out
  tasks, versus no gate?

If the gate cannot beat no-gate on held-out tasks, that is a negative result
and it should be reported as one. It is not a license to fall back to
templates.

## Reproduce

```sh
cargo build --release --bin jotnar-fit --bin jotnar-emit-train
./demos/geo-train/run_smoke.sh
```

## Does not prove

- That a geometric head will generalize; that is the experiment.
- That Qwen is or is not phi-structured; see `PHI_LATTICE_PROBE.md`.
- Any improvement to the frozen v7 agent stack; v7 is unchanged.
