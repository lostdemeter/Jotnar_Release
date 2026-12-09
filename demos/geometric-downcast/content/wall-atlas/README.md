# Wall atlas — model × token-position

`llm/tools/frame_wall_atlas.py`. Artifact: `wall_atlas.png`.

Reads the WBP grid artifacts and renders the composition wall (formality + sentiment) as a map:
**max residual AR(2) at each model's best layer**, across three models and three token positions.

## Panels
- **A · model × token-position** — heatmap. Cell = max AR(2) and the best layer.
- **B · family aggregation** — mean AR(2) per model. Mistral **0.463**, Qwen-1.5B **0.325**,
  Qwen-7B **0.246**.
- **C · position aggregation** — mean AR(2) per position. `last 0.298`, `all 0.318`,
  **`content 0.418`**.

## Reading

**Family-specific, but position is a hidden axis.**
- **Mistral carries the strongest structure** (~0.4–0.5 at every position, always L19).
- **Qwen-7B looks empty at `last` (0.10) but is structured at `content` (0.37)** — and the best
  layer shifts from L20 to L11. The same is true for Qwen-1.5B (`last 0.30` → `content 0.38`,
  L20 → L14).
- So the "Qwen has no structure" conclusion was **last-token-blind**: the **content span
  reveals** structure hidden at the last token. Position effect = 0.12 (content 0.42 vs last
  0.30).

This is a real map finding: the wall is not simply absent in the Qwen family — it is
**position-dependent**, strongest at the content span, and the site moves earlier. The protocol
therefore says: recurse on **position** (content) as an independent witness, not just on the
model.

## Re-run
```
python llm/tools/frame_wall_atlas.py
```
