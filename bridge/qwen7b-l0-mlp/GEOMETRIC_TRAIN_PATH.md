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

Built `jotnar-fit` and `jotnar-emit-train` (12 s), then trained listings:

| problem | objective | result |
|---|---|---|
| `P = X @ W`, `L = (P-Y)^2` | recover a known 3x2 matrix | `max|W-W_true| = 2.4e-7` (f32) |
| `S = softmax(X @ W)`, `L = (S-T)^2` | two-blob classification | 100% train / 100% val |
| Qwen-shaped block | RMSNORM → QKV → ROTARY → attention → out, `L = (O-T)^2` | train loss `0.088 → 0` |

Loss for the regression: `433 -> 0.0` train, `458 -> 0.0` val. So the forward,
VJP, and Adam all agree end-to-end.

## The VJP coverage, corrected

The earlier note said `RMSNORM` and `ROTARY` had no backward. That was true of
the **gradient** path, not the forward: both ops already existed in the
interpreter (`src/ops/linalg.rs`) and in every emitter. The missing pieces were
the VJP arms.

They are now implemented in `src/grad.rs`:

- `RMSNORM`: `dx_k = rs*w_k*dy_k - (x_k*rs^2/d)*sum_j dy_j*y_j`,
  `dw_j = sum_r dy_rj*x_rj*rs_r`.
- `ROTARY`: the transpose rotation of each `(2j, 2j+1)` pair; `POS` is carried
  on the tape as a non-differentiable integer stream.

`tests/grad_fd.rs` gates both against central differences, plus a composed
Qwen-style block (RMSNORM → MATMUL → ROTARY → TRANSPOSE → MATMUL → SOFTMAX →
MATMUL → out) over `X, LN, WQ, WK, WV, WO, T`:

```text
9 passed; 0 failed
```

The differentiable op set is now:

```text
ADD SUB MUL DIV RELU SILU GELU MATMUL MATMUL_BIAS*
LAYERNORM RMSNORM SOFTMAX TRANSPOSE CONCAT SLICE ROTARY
```

## What this changes

A Qwen2-shaped **attention block** is now differentiable and trainable in the
geometric lane. That removes the structural objection: the block's ops are
covered.

Two gaps remain, and they are different in kind:

1. **Scale.** A 7B forward/backward in the interpreter is impractical. A
   block, a layer slice, or a small model is tractable; the full model is not.
2. **Emitted trainer.** `jotnar-fit` uses `grad::grad`, so it has the new arms.
   `jotnar-emit-train` / `train_plan.rs` (and the `*_BWD` step ops) still cover
   the older set. Extending those is mechanical but not done.

## Tractable targets

| target | trains | honest limit |
|---|---|---|
| **A. Acceptance gate** | listing head on frozen Qwen hidden states | predicts likely-fail plans; cannot fix a wrong-but-plausible plan |
| **B. Block / slice training** | F64 Qwen-shaped block via `jotnar-fit` | scale; needs activations and a local objective |
| **C. Candidate reranker** | listing scorer over `k` Qwen candidates | needs `k` generations; shallow scorer may miss semantics |

Option B is newly credible because of the VJP work. It is still a research
step: training a block needs a well-posed objective and held-out gate, and
"trains" is not "helps."

## Recommendation

The acceptance gate has now been run; see `GEO_GATE.md`.

- **In-distribution** (new instances of seen families): AUC **0.945**, task
  selection **6/24 → 11/24** (oracle 15/24).
- **Out-of-family** (leave-one-family-out): AUC **0.436** — at chance.

So it is a real geometric, model-level selector for *known* task families, but
not a general free-form gate. The honest order from here:

1. Test whether **structural features** (imports, AST shape, output filenames)
   move the out-of-family AUC. That is the real generalization question.
2. Use the new VJP coverage to train a **small Qwen-shaped block** on a real
   local objective, and gate it.
3. Only after 1–2 show signal should scale be discussed. A negative result is
   a result and should be reported as one; it is not a license to fall back to
   templates.

## Reproduce

```sh
cargo build --release --bin jotnar-fit --bin jotnar-emit-train
cargo test --test grad_fd
./demos/geo-train/run_smoke.sh
```

## Does not prove

- That a geometric head/block will generalize; that is the experiment.
- That Qwen is or is not phi-structured; see `PHI_LATTICE_PROBE.md`.
- Any improvement to the frozen v7 agent stack; v7 is unchanged.
- That the emitted trainer supports RMSNORM/ROTARY; it does not yet.
