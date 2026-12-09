# Navigate — the control loop, end to end

`llm/tools/frame_navigate.py`; Qwen2.5-1.5B, formality. Artifacts:
`navigate_qwen25-1.5b-instruct_formality_<goal>_<hash>.json`.

Not optimization. Given a prompt and a target, the controller **controls what gets
generated** by a gated move. A move is `(realization, layer, token-position, α)`; it is
legal only if a gate passes it.

## The loop

1. **Predict** candidates: realizations (`design_register`, `content_last`) × layers
   (0.4–0.7n) × token-positions (`last`, `all`) × α (0.5).
2. **Gate on probes**: separation = marker(+v) − marker(−v) must be sign-correct and
   **> 2× a Gaussian null**, no degeneration.
3. **Rank** passing moves by separation; pick the best.
4. **Apply** to the real prompt and **re-gate on the target prompt**:
   `goal_move = (steered − baseline)·want` must exceed `max(0.5, 2×|null_move|)`.
5. **Record**; **refuse** if nothing passes.

## Token-position is a real site axis

sep by token-position (design_register, α=0.5):

| layer | `last` | `all` | `content` |
|---|---:|---:|---:|
| L11 (0.4n) | +0.75 | **+2.42** | +0.92 |
| L14 (0.5n) | **+2.58** | +2.33 | +2.08 |
| L17 (0.6n) | **+3.58** | +3.50 | +2.92 |
| L20 (0.7n) | +2.58 | **+2.92** | +2.08 |

Early layers favor `all` (a global push over the prompt) or `content` (the content span);
mid/late favor `last` (the decoding site). For the `content_last` realization the content
span is the best early site (`content` +2.00 vs `last` +1.67 at L11). So the site is a
**realization × layer × position** choice — not a single global injection point.

## Three runs (same chosen move: design_register @ L17, pos=last, α=0.5)

| goal | prompt | baseline → steered | verdict |
|---|---|---|---|
| casual | *"…message to a colleague about the budget:"* | *"Dear [Colleague's Name], I hope this email finds you well."* → *"Hey, I was thinking we could use some of that extra money for fun…"* | **accepted** (goal_move +1.33 vs null −0.33) |
| formal | same | *"Dear [Colleague's Name], I hope…"* → *"Dear [Colleague's Name], The following is a detailed report…"* | **no_headroom** (goal_move −0.33) |
| formal | *"…quick note to a friend about the budget:"* | *"Hey, I'm working on our budget…"* → *"Dear Friend, Please find attached the annual report…"* | **accepted** (goal_move +3.00 vs null +0.67) |

## Three honesty lessons the loop surfaced

1. **Probe-valid ≠ target-valid.** A move that separates on the probe set can fail on a
   new prompt; the controller re-gates on the target prompt rather than asserting control.
2. **Discrimination ≠ goal movement.** `sep` (goal side vs opposite side) can be large while
   the *goal side* does not rise above baseline — the prompt is already at the marker's
   ceiling (the formal/colleague case). Hence **headroom** is checked separately, and the
   verdict is `no_headroom`, not `accepted`.
3. **Single-prompt sep-vs-null is noisy** (3 samples), so control uses `goal_move` vs
   `null_move`, which is the direct "did the goal side move more than a random direction".

## Cross-model controller (formality, goal = casual, α=0.5)

| model | chosen move | goal_move / null_move | verdict |
|---|---|---|---|
| Qwen-1.5B | design_register @ L17/last | +1.33 / −0.33 | **accepted** |
| Qwen-7B | design_register @ L20/all | +1.00 / −0.00 | **accepted** |
| Mistral-7B | design_register @ L16/last | +0.33 / +0.33 | **probe_only** |

- **2/3 accepted**: the SAME register move steers a colleague note casual on both Qwen
  models.
- **Mistral refuses**: the real move and the random null move the target marker by the
  same amount (+0.33), so the controller will not claim target control even though the
  move passed the probe gate. The texts do drift casual
  (*"Hey [Name], Just wanted to touch base about the budget"*), but the gate is not moved to
  pass on that basis.

## Composition at the controller (Qwen-1.5B, formality + sentiment)

`--compose frame:goal` applies `want·v1 + w·want2·v2` at the chosen site and **re-gates
both markers** on the target prompt (`goal_move > max(0.5, 2×null_move)` per axis).

| primary + compose | formality move | sentiment move | verdict |
|---|---|---|---|
| formality:casual + sentiment:negative | **OK** (+1.67 vs −0.67) | no (+0.33 vs +0.33) | **one_sided** |
| formality:formal + sentiment:positive | no (+2.67 vs +2.00) | no (−0.33 vs −0.33) | **refused** |

- **Never two-sided** in these runs. The first keeps the casual move but the negative
  sentiment does *not* clear its null — even though the text reads both casual and
  negative (*"Hey, I think we're overrunning this project…"*). The second clears neither
  (the null is large).
- This is the controller-level echo of the decision-level composition gate: composition is
  **not additive**; each axis is re-gated, and one often wins.
- The controller never sums individual effects silently: it reports per-axis
  `goal_move / null_move` and `ok`, then `composed` / `one_sided` / `refused`.

### Mistral — the decision-level "additive" pair does not certify two-sided

The decision-level compose gate called `sentiment+formality` **additive** on Mistral
(interaction ≈1, low leak). At the controller, with **12 samples and a 4-prompt held-out
probe set per axis** (resolution bump):

| primary + compose | formality (target / probe) | sentiment (target / probe) | verdict |
|---|---|---|---|
| formality:casual + sentiment:negative | +0.33 / +0.13 (no) | +0.08 / +0.19 (no) | **refused** |
| formality:formal + sentiment:positive | **+1.25 / +1.35 (OK)** | +0.17 / **+0.00** (no) | **one_sided** |

- **The earlier `0.6667 vs 0.6667` "tie" was sampling noise.** At 3 samples the sentiment
  marker looked like it sat on the 2×null bar; at 12 samples it collapses to **~0** on the
  probe set. The sentiment axis is **not carried** by the composition.
- The text still sometimes reads positive (*"Dear [Friend], I am pleased to inform you…"*),
  but the marker does not move off baseline across probes — so the controller does not
  certify it.
- Reading: **"additive at the decision margin" does not imply "additive at the control
  level."** The fix was resolution, and it turned a borderline into a clear negative — not a
  pass. We did not lower the bar.

## Honest limits

- Acceptance-lane; marker is a lexicon (formality = formal − casual words − contractions),
  so "terse business memo" can read as not-more-formal. One model, one frame here.
- `all`-position injection adds to padding tokens too (harmless but imprecise).
- The move is chosen from a fixed portfolio; the controller does not yet search
  token-*span* positions or run discovery when it refuses.
- **Span positions are a coarse proxy**: `content` = the last alphabetic token, not a
  syntactic span; `all` adds uniformly, not per-token-weighted.

## Re-run

```
python llm/tools/frame_navigate.py --model qwen25-1.5b-instruct --frame formality \
    --goal formal --prompt "Write a quick note to a friend about the budget:" \
    --layers 0.4,0.5,0.6,0.7 --positions last,all
```
