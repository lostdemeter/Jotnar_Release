# Length — a constraint, not a direction

`llm/tools/frame_length.py`; MCP `frame_length`. Artifact: `length_mistral-7b-v02.json`.

A decision-site direction estimated from "answer in one short sentence" vs "answer in a long,
detailed paragraph" is applied to neutral explanation prompts; we measure generated token length
and compare to the trivial `max_new` constraint.

## Results (Mistral, `max_new = 120`)

| α | long+ len | long− len | sep | null sep | verdict |
|---:|---:|---:|---:|---:|---|
| 0.5 | 120.5 | 117.0 | +3.5 | −3.6 | length-failed |
| 1.0 | 119.9 | 115.5 | +4.4 | +0.6 | length-failed |

- The model **fills the cap** (baseline 119.7 tokens), so the "long" side cannot grow; the
  direction only **slightly shortens** (−3 to −4 tokens), below the gate.
- At α=1.0 the long side **degenerates into repetition** (`"I am absolutely delighted to…"`).
- **Constraint baseline**: `max_new=8 → 8.7` tokens, `max_new=120 → 119.9` — the cap controls
  length trivially and exactly.

## Reading

**Length is a structural constraint, not a semantic direction.** Unlike sentiment/formality/
realization — where a direction *is* the knob — length is set by the decoder (stop/cap/min-new)
and only weakly nudged by a direction, at the cost of degeneration. This is a clean negative for
"steer length with a direction" and a clean positive for "length is a decoding control."

## Re-run

```
python llm/tools/frame_length.py --model mistral-7b-v02 --samples 5 --max-new 120
```
