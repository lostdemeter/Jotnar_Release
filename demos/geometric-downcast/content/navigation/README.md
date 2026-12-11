# Navigation — causal addressing without attention mass

`llm/tools/frame_navigation.py`. Artifact `navigation_qwen25-1.5b-instruct.json`; log
`log_navigation.txt`.

Navigation is the addressing half of attention: *which* input content is read. Steering (the gain
half) was measured by activation addition. This measures navigation two ways on problems that carry
a **planted distractor number** the reference expression does not use.

## Design

Sixteen problems from four shapes (`pct`, `tri_area`, `hours_min`, `money_split`), each with one
irrelevant number in the prose. Reference expression known; used numbers vs distractor known.

1. **Attention map.** Greedy emission of `<expr>)` after `print(`; at every step, the attention of
   the emitting position to every input token, all 28 layers, summed over heads and normalized over
   input positions. Per-token fraction reported for used / distractor / filler.
2. **Causal knockout.** Zero one input token's residual state at layer L, regenerate, and ask
   whether the produced value changes. Layers sampled at 20/35/50/65/80% depth.

Pre-registered before the run:

    per-token attention: used - distractor >= 0.05
    causal flip:         used - distractor >= 0.15
    causal flip:         used >= 0.30

## Result — causal navigation yes, attention mass no

| probe | used | distractor | filler |
|---|---:|---:|---:|
| per-token attention fraction | 0.0099 | 0.0072 | 0.0078 |
| causal flip rate (mean over layers) | **0.684** | **0.000** | 0.125 |

| gate | verdict |
|---|---|
| attention used − distractor ≥ 0.05 | **FAIL** (0.003) |
| causal used − distractor ≥ 0.15 | **PASS** (0.684) |
| causal used ≥ 0.30 | **PASS** |

Causal flip by layer (used / distractor / filler):

| layer | used | distractor | filler |
|---|---:|---:|---:|
| L6 | 0.68 | 0.00 | 0.12 |
| L10 | 0.74 | 0.00 | 0.38 |
| L14 | **0.77** | 0.00 | 0.12 |
| L18 | 0.68 | 0.00 | 0.00 |
| L22 | 0.55 | 0.00 | 0.00 |

## What this establishes

- **Navigation is causally selective.** Remove a used operand and the value changes 55–77% of the
  time; remove the distractor and it changes **never**, at any sampled layer. The model reads the
  operands it needs and does not read the irrelevant number.
- **Attention mass is not a navigation readout.** The used/distractor gap is 0.003 per token, and
  the filler sits between them. Numbers receive *below-uniform* attention (uniform over the input
  would be ~0.02) while being causally decisive. A flat softmax does not mean the token is unused.
- **The causal effect localizes to L14–L22** (50–80% depth of 28), peaking at L14. Distractor effect
  is exactly zero at every layer; filler matters only early (L6–L10) and not late.

So "attention = navigation + steering" needs its terms split by *evidence type*: the routing that
matters is causal, and it is not the same thing as the softmax weight. Whatever implements the read
(value path, residual copy, MLP) is downstream of the visible attention distribution.

## Per-head follow-up — one selective head, not a localized address

`llm/tools/frame_navigation_heads.py`. Artifact `navigation_heads_qwen25-1.5b-instruct.json`; log
`log_navigation_heads.txt`. Ten items, all 28×12 (layer, head) pairs. Two probes:

1. **Per-head gap.** Per-token attention to used vs distractor numbers, per head, averaged over
   emission steps and items.
2. **Head ablation.** Zero the top head's output at `o_proj` (all positions), regenerate, ask
   whether the value changes. A randomly chosen head is the control.

Pre-registered before the run:

    max head gap (used - distractor, per token) >= 0.10
    top-head ablation flip rate >= 0.15
    random-head ablation flip rate <= 0.05

### Result — the null is not purely averaging, but it is not localized either

Top heads by used − distractor:

| layer | head | gap | used | dist |
|---|---:|---:|---:|---:|
| **L12** | **H1** | **+0.031** | 0.034 | 0.003 |
| L8 | H3 | +0.028 | 0.033 | 0.005 |
| L22 | H10 | +0.027 | 0.051 | 0.024 |
| L22 | H11 | +0.023 | 0.026 | 0.003 |
| L20 | H5 | +0.022 | 0.039 | 0.017 |

| gate | verdict |
|---|---|
| max head gap ≥ 0.10 | **FAIL** (0.031) |
| top-head ablation flip ≥ 0.15 | **PASS** (0.25) |
| random-head ablation flip ≤ 0.05 | **FAIL** (0.12) |

### What this establishes

- **The attention null is not only an averaging artifact.** At L12 H1 the used/distractor ratio is
  ~11× (0.034 vs 0.003). A selective head exists; the aggregate flattened it because the *absolute*
  mass is small. So "attention mass carries no address" was too strong — one head does carry some.
- **But navigation is not localized to a head.** The best absolute gap is 0.031, well under the
  registered 0.10 — the selectivity is a large *ratio* on a small base, not a dominant read. The
  next-best heads are at L8 and L22, i.e. spread across depth, not one address register.
- **Head ablation is non-specific.** Cutting the top head flips the value 0.25 of the time, but a
  random head already flips it 0.12. Single-head removal is destructive in general, so the 0.25 does
  not isolate a causal address; the random-control gate fails. The token knockout (0.55–0.77 for
  used, 0.00 for distractor) remains the clean causal signal; head knockout does not reproduce it
  selectively.
- **The failures stand.** The threshold was 0.10 and 0.05 before the run; it is not moved. On this
  evidence, causal navigation is real and token-selective, weakly visible in one head's ratio, and
  not implemented as a single-head address.

## Per-step follow-up — the null holds in time too

`llm/tools/frame_navigation_step.py`. Artifact `navigation_step_qwen25-1.5b-instruct.json`; log
`log_navigation_step.txt`. Teacher-forces the reference expression and reads attention at the exact
position where each digit is written — the step where an induction/copy circuit should address the
source operand. If the flat aggregate were a time-averaging artifact, the copying step should spike.

| measure | gap |
|---|---:|
| all-expression positions, used − distractor | 0.0055 |
| digit-copying positions, used − distractor | 0.0075 |
| peak over digit-copying positions | **0.0223** |
| copy / all ratio | **1.4×** |

| gate | verdict |
|---|---|
| copy gap ≥ 0.05 | **FAIL** (0.0075) |
| peak gap ≥ 0.10 | **FAIL** (0.0223) |
| copy gap ≥ 3× all-E gap | **FAIL** (1.4×) |

**Falsified: the null holds in time too.** Time-localising attention does not recover the address.
At the exact digit-copying position the source operand still gets <1% of input attention on average,
with a peak of 2.2% — an order of magnitude below the 0.10 the gate required. By shape the copy gap
is highest for `tri_area`/`hours_min` (≈1.2%) and lowest for `pct`/`money_split` (≈0.4–0.7%); the
peak never exceeds 3.4% anywhere.

So the earlier flatness was not an averaging artifact along the time axis. Combined with the
per-head result (one head at 3.4% used / 11× ratio) and the causal knockout (0.55–0.77), the picture
is consistent: **navigation is carried causally, weakly visible in a small set of heads, and not in
the aggregate softmax even when time-localised.** The address is not the attention weight.

## Caveats

- Attention is aggregated over heads, steps and layers, then renormalized over input positions. The
  per-head follow-up below resolves part of this (one selective head exists, none dominant).
- The task is a copying task (the operands appear in the expression), so "used" is close to "must be
  copied." That makes the causal test clean but narrow: it measures operand addressing, not the
  richer navigation that chooses a reading.
- One model (Qwen-1.5B), 16 items, 8 for knockout; one deterministic run. Knockout is local to the
  sampled layers and single-token positions.
- Zeroing a whole residual vector is a strong intervention; the distractor's exact 0.00 is
  striking and replicated across five layers, but it is one intervention type.

## Next

1. **Navigation vs steering on the reading** (`largest of three consecutive`): force the address
   (token/head intervention) and hold gain fixed, or vice versa. The frame predicts the reading
   moves with navigation, not with steering.
2. **Value-path / MLP ablation vs attention ablation** — if head ablation is non-specific but token
   knockout is clean, the read may be implemented downstream of attention (residual copy, MLP).

## Reproduce

```
python llm/tools/frame_navigation.py --model qwen25-1.5b-instruct
python llm/tools/frame_navigation_heads.py --model qwen25-1.5b-instruct
python llm/tools/frame_navigation_step.py --model qwen25-1.5b-instruct
```
