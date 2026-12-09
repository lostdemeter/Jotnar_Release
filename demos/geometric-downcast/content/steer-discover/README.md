# Steering discovery — the knob is (direction, realization, site, α)

`llm/tools/frame_steer_discover.py`; Qwen2.5-1.5B, frame = formality. Artifact:
`discover_steer_qwen25-1.5b-instruct_formality.json`.

The steering gate proved a direction controls generation when estimated at the decoding
site and null-gated. This expands that into a **search**: portfolio of realizations ×
sites (layers) × α, each gated, ranked. A knob is not a direction alone — it is
`(direction, realization, site, α)`.

Portfolio: `content_last`, `content_mean` (old pooling), `design_register`,
`design_tone` (two instruction-style contrasts with a shared suffix). Site = layer,
α = 0.5, 8 neutral prompts × 5 samples. Gate: sep > 0, sep > 2×|null|, no degeneration.

## sep by site (α = 0.5; `*` = gated pass)

| layer | null | content_last | content_mean | design_register | design_tone | best |
|---|---:|---:|---:|---:|---:|---|
| L11 (0.4n) | −0.35 | **+1.32\*** | −0.25 | +0.65 | +1.07\* | content_last |
| L14 (0.5n) | +0.55 | +1.68\* | −0.67 | **+1.88\*** | +1.17\* | design_register |
| L17 (0.6n) | −0.22 | +1.88\* | −0.32 | **+2.62\*** | +2.42\* | design_register |
| L20 (0.7n) | −0.30 | +1.90\* | −0.25 | +2.10\* | **+2.17\*** | design_tone |

## The reading

1. **`content_mean` fails at every site** (−0.25 to −0.67) — the pooling artifact again.
2. **The best realization moves with the site.** Early (0.4n) the *content* direction is
   the working move; mid (0.5–0.6n) `design_register` peaks (+2.62); late (0.7n)
   `design_tone` takes over. So the map has a genuine **realization × site interaction** —
   a knob is not portable across sites.
3. **`content_last` rises with depth** (1.32 → 1.90); the design directions peak mid-stack
   and fall. Different shapes, same frame.
4. **The null never separates** (−0.67 … +0.55), so the seps are real.

Samples at L17, `design_register`:
- +v → *"Dear [Colleague], I am writing to inform you that…"*
- −v → *"Hey! I just checked out your last quarter's report,"*

Samples at L11, `design_register`: −v is *still formal* (*"Dear [Colleague], I hope this
message finds you well"*) — the design direction has not separated, which is why
`content_last` is the better move at that site.

## Cross-model

Same sweep on three models (formality, α=0.5, layers 0.5–0.7n):

| model | best realization | layer | sep | notable runner-up |
|---|---|---:|---:|---|
| Qwen-1.5B | design_register | L17 | +2.62 | content_last L20 +1.90 |
| Qwen-7B | design_register | L14 | +2.22 | design_tone L20 +1.94 |
| Mistral-7B | design_register | L16 | +1.22 | content_last L22 +1.19 |

- **Register/formality → the design direction wins on all three** — the cross-model result
  holds under discovery, not just the gate.
- **The best layer shifts** (L14 / L16 / L17 for 7B / Mistral / 1.5B) — the site is
  per-model, another reason the surface is a measured index.
- On Mistral `content_last` is close at L22 (+1.19), consistent with its per-model
  content/design closeness seen in the gate.

## Why this matters for navigation

Discovery shows the control space is a **gated graph over (realization, site)**, not a
single global direction. The process for navigating is therefore: search the graph,
gate each move, keep what passes — see `synthesis/NAVIGATION.md`.

## Re-run

```
python llm/tools/frame_steer_discover.py --model qwen25-1.5b-instruct --frame formality \
    --layers 0.4,0.5,0.6,0.7
```
