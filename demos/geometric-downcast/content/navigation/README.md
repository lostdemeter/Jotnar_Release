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

## Reading follow-up — the referent is navigated; the magnitude is not gain-steered

`llm/tools/frame_navigation_reading.py`. Artifact `navigation_reading_qwen25-1.5b-instruct.json`;
logs `log_navigation_reading.txt` (12 sums) and `log_navigation_reading_smalln.txt` (first 8-sum run,
same pattern). The item is the ambiguous reading: *"Three consecutive integers sum to S. What is the
{smallest|middle|largest}?"* selects one referent. The **reading is graded by the sign of the
offset** (which referent was selected), because the magnitude is systematically wrong:

| referent | base expression | raw offset | sign (correct) |
|---|---|---|---:|
| smallest | `S//3 - 2` | −2 (should be −1) | −1 (11/12) |
| middle | `S/3` | 0 (correct) | 0 (11/11) |
| largest | `S//3 + 2` / `+3` / `+1` | +2/+3/+1 (should be +1) | +1 (12/12) |

**Selection is correct; magnitude is wrong** — the reading/computation split in a single table. The
model picks the right referent every time and bakes in a wrong offset.

Interventions at L\*=14/28 on the single referent token (one token, all three words, position 12):

| intervention | type | moves reading to target |
|---|---|---:|
| content swap smallest→middle | navigation | **9/9 (1.00)** |
| content swap middle→smallest | navigation | **0/10 (0.00)** |
| gain scale (0.5, 1.5, 2.0) | steering | 1/30 (0.03) |
| random direction add | steering control | 9/40 (0.23) |
| mean-difference direction ±d | steering | 2/19 (0.11) |

| gate | verdict |
|---|---|
| BASE referent sign read ≥ 0.5 | PASS |
| NAV content swap moves to base(w′) ≥ 0.5 | PASS (1.00) |
| STEER gain/random leaves reading ≤ 0.2 | **FAIL (0.23)** |
| DISSOC nav − steer ≥ 0.4 | PASS (0.77) |
| DIR direction add carries its sign < 0.5 | PASS (0.11) |

**Partial support, with a real asymmetry and a failed control.**

- **Gain does not move the reading.** Scaling the referent residual 0.5–2.0 leaves the sign unchanged
  29/30 times. A linear direction estimated from largest−smallest produces the target sign only 2/19.
  The reading is not gain-steerable and is not carried by a single linear direction.
- **Navigation moves the reading, but only toward the default.** Swapping the referent content to
  "middle" moves the sign to 0 in 9/9; swapping "middle" to "smallest" moves it to −1 in 0/10. The
  model has a default (middle) attractor: an address swap knocks an extreme back to it but cannot
  push the default out to an extreme. "The reading moves with navigation" holds in one direction.
- **The failed control.** Random direction perturbation changed the sign 9/40 (22.5%), just over the
  20% bar. Inspection shows reversion-to-default or parseable garbage, not targeted readings
  (`30//3-2` → `30//3`; `30//3+2` → `30//3*3+3`). That is *fragility to arbitrary direction
  corruption*, not gain steering the reading. The gate is left failed.
- **Net.** The reading is a content/direction selection at the referent token, invariant to gain,
  only partially reachable by address swap (toward the default), and not carried by a linear
  direction. `navigation ≠ steering` holds on the gain half; the navigation half is
  direction-of-motion limited.

## Schema follow-up — selection transfers, the offset does not (`schema-offset-v1`)

`llm/tools/frame_schema_offset.py`. Artifact `schema_offset_qwen25-1.5b-instruct.json`; log
`log_schema_offset.txt`. Three contracts on the same 44 items (12 sums, 3 seen referents, 8 held-out
synonyms), all graded by executing the result:

| contract | LLM emits | kernel does | extreme accuracy |
|---|---|---|---:|
| direct | full `print(S/3 ± k)` | evaluate | 0.17 (4/24) |
| pick | one of smallest/middle/largest | fixed `{−1,0,+1}` table + `S//3` | **1.00 (24/24)** |
| adjust | one integer to add to the middle | `S//3 + integer` | 0.50 (degenerate) |

- **Selection is reliable and generalizes.** `pick` is 24/24 on the extremes and **8/8 on held-out
  synonyms** (`least/lowest/minimum` → smallest; `median` → middle; `greatest/biggest/maximum/highest`
  → largest). The model maps unseen words to the right class.
- **The offset is not formalized even when isolated.** `adjust` passes G3 only degenerately: it emits
  **+1 for every referent** (smallest 10/12 = +1; middle 12/12 = +1; largest 12/12 = +1). Correct for
  largest, wrong for the rest. Asking for the integer directly does not recover it.
- **The fix is the kernel table.** `pick` + a fixed `{smallest:−1, middle:0, largest:+1}` table is
  **1.00 on the extremes and synonyms**, vs direct 0.17. The LLM selects; the kernel computes.
- Direct failures are the extremes: `30 // 3 - 2` → 8 (smallest), `33/3` → 11 (smallest, offset
  dropped). The middle is right, so `direct_all` = 0.41, not 0.17.

All four gates pass, but **G3 is a degenerate pass** and is not counted as evidence that the LLM can
formalize the offset. The headline is G2/G4: selection + a kernel table closes the gap.

## Site follow-up — the read is the token embedding, not contextual attention (`navigation-site-v1`)

`llm/tools/frame_navigation_site.py`. Artifact `navigation_site_qwen25-1.5b-instruct.json`; log
`log_navigation_site.txt`. Zero one component at the operand token, 8 items, layers 6/10/14/18/22,
distractor token as control:

| component | used flip | distractor flip |
|---|---:|---:|
| residual (layer input) | 0.74 | 0.12 |
| **embedding** | **0.94** | 0.25 |
| attention-block output | 0.03 | 0.15 |
| MLP output | 0.06 | 0.03 |
| attn + MLP | 0.04 | 0.07 |

- **The operand is read by its content.** Zeroing the token embedding flips 0.94; the residual control
  0.74 (per layer 0.81/0.84/0.81/0.66/0.56). The attention-block and MLP contributions at the token
  are nearly irrelevant (0.03–0.06). The read is a **residual/content copy**, not a contextualised
  attention/MLP computation.
- **This explains the attention null.** If the read copies token content, softmax mass (where the
  query looks) need not reflect it. The address is the content, not the weight.
- **The control is not clean.** Zeroing any number's embedding is disruptive: the distractor embedding
  flips 0.25. "Embedding" is necessary and used ≫ distractor (3.75×), but the ablation is coarse. The
  `dist ≤ 0.05` gate **fails**; the residual control is cleaner (0.74 vs 0.12). Both failures stand.
- **Caveat.** Ablating the operand's outgoing attn/MLP at layer L tests its contribution to layers
  > L, so "attn low" means the token's contextual *update* is not necessary — not that attention is
  uninvolved. A query-side / path-patch test would sharpen the source.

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
- The reading test grades by **sign**, because the model's magnitude is wrong. That measures
  referent selection, not the offset formula; the offset is a separate formalization error. One
  model, one site (L\*=14), 12 sums; the swap arms have n=9–10, so the asymmetry is a strong pattern
  but a small sample. The random-add control is destructive rather than neutral, so the STEER
  composite gate fails even though pure gain (scale, n=30) is inert.
- The base reading (`S//3 ± 2`) is a *formalization* error, not an arithmetic one: the exact kernel
  would faithfully compute the wrong expression. The fix is a schema that emits the referent
  selection and lets the kernel build `n−1/n/n+1`, not a better evaluator.

## Next

1. **Query-side / path patching** — the site test ablates the operand's *outgoing* components; a
   query-side ablation and a path patch (operand → attention output at the decision site) would
   separate the read's source more sharply than "the embedding carries it."
2. **Cross-model replication** — every result here is Qwen-1.5B. Repeat the reading/site/schema
   tests on the 7B and a different tokenizer (Mistral) before treating them as model-general.
3. **Schema in the pipeline** — wire `pick` + the kernel offset table into the
   coverage → formalize → execute product pipeline and re-measure held-out wording accuracy.

## Reproduce

```
python llm/tools/frame_navigation.py --model qwen25-1.5b-instruct
python llm/tools/frame_navigation_heads.py --model qwen25-1.5b-instruct
python llm/tools/frame_navigation_step.py --model qwen25-1.5b-instruct
python llm/tools/frame_navigation_reading.py --model qwen25-1.5b-instruct --n-sums 12 --n-intervene 10
python llm/tools/frame_schema_offset.py --model qwen25-1.5b-instruct
python llm/tools/frame_navigation_site.py --model qwen25-1.5b-instruct
```
