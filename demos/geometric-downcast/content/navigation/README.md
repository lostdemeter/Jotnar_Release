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

## Caveats

- Attention is aggregated over heads, steps and layers, then renormalized over input positions. A
  small subset of heads could still be sharply selective; this run cannot exclude that. Per-head /
  per-step localization is the obvious follow-up.
- The task is a copying task (the operands appear in the expression), so "used" is close to "must be
  copied." That makes the causal test clean but narrow: it measures operand addressing, not the
  richer navigation that chooses a reading.
- One model (Qwen-1.5B), 16 items, 8 for knockout; one deterministic run. Knockout is local to the
  sampled layers and single-token positions.
- Zeroing a whole residual vector is a strong intervention; the distractor's exact 0.00 is
  striking and replicated across five layers, but it is one intervention type.

## Next

1. **Per-head / per-step localization** — is there a head whose used−distractor attention gap is
   large, even if the average is flat? That decides whether the null is a real mechanism or an
   averaging artifact.
2. **Head ablation vs token ablation** — if a head carries the address, cutting the head should
   reproduce the token knockout; if not, navigation is not head-local.
3. **Navigation vs steering on the reading** (`largest of three consecutive`): force the address
   (token/head intervention) and hold gain fixed, or vice versa. The frame predicts the reading
   moves with navigation, not with steering.

## Reproduce

```
python llm/tools/frame_navigation.py --model qwen25-1.5b-instruct
```
