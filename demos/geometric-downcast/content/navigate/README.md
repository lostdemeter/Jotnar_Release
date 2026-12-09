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

| layer | `last` | `all` |
|---|---:|---:|
| L11 (0.4n) | +0.75 | **+2.42** |
| L14 (0.5n) | **+2.58** | +2.33 |
| L17 (0.6n) | **+3.58** | +3.50 |
| L20 (0.7n) | +2.58 | **+2.92** |

Early layers favor `all` (a global push over the prompt); mid/late favor `last` (the
decoding site). Same interaction the layer sweep showed — **the site is part of the move**.

## Three runs (same chosen move: design_register @ L17, pos=last, α=0.5)

| goal | prompt | baseline → steered | verdict |
|---|---|---|---|
| casual | *"…message to a colleague about the budget:"* | *"Dear [Colleague's Name], I hope this email finds you well."* → *"Hey, I was thinking we could use some of that extra money for fun…"* | **accepted** (goal_move +1.33 vs null −0.33) |
| formal | same | *"Dear [Colleague's Name], I hope…"* → *"Dear [Colleague's Name], The following is a detailed report…"* | **no_headroom** (goal_move −0.33) |
| formal | *"…quick note to a friend about the budget:"* | *"Hey, I'm working on our budget…"* → *"Dear Friend, Please find attached the annual report…"* | **accepted** (goal_move +3.00 vs null +0.67) |

## Two honesty lessons the loop surfaced

1. **Probe-valid ≠ target-valid.** A move that separates on the probe set can fail on a
   new prompt; the controller re-gates on the target prompt rather than asserting control.
2. **Discrimination ≠ goal movement.** `sep` (goal side vs opposite side) can be large while
   the *goal side* does not rise above baseline — the prompt is already at the marker's
   ceiling (the formal/colleague case). Hence **headroom** is checked separately, and the
   verdict is `no_headroom`, not `accepted`.
3. **Single-prompt sep-vs-null is noisy** (3 samples), so control uses `goal_move` vs
   `null_move`, which is the direct "did the goal side move more than a random direction".

## Honest limits

- Acceptance-lane; marker is a lexicon (formality = formal − casual words − contractions),
  so "terse business memo" can read as not-more-formal. One model, one frame here.
- `all`-position injection adds to padding tokens too (harmless but imprecise).
- The move is chosen from a fixed portfolio; the controller does not yet search
  token-*span* positions or run discovery when it refuses.

## Re-run

```
python llm/tools/frame_navigate.py --model qwen25-1.5b-instruct --frame formality \
    --goal formal --prompt "Write a quick note to a friend about the budget:" \
    --layers 0.4,0.5,0.6,0.7 --positions last,all
```
