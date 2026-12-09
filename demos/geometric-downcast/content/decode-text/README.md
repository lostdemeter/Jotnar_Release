# Decode to text — exact retrieval, approximate generation

`llm/tools/decode_to_text.py`, Qwen2.5-1.5B-Instruct layer 14.

Build the hybrid codebook (64 leaves) on 2,000 natural sentences. For a sampled
leaf, take its medoid sentence and ask the model to rewrite it; re-encode the
rewrite.

| decoder | leaf match | bit match |
|---|---:|---:|
| **retrieval** (medoid) | **1.00** | 1.00 |
| **generative** (paraphrase of medoid) | **0.19** | **0.73** |

The paraphrase preserves ~73% of the bit string and lands in the exact leaf 19%
of the time: the leaf is finer than the generation's stability. Some paraphrases
are exact (`"Broke," said I` → `"I'm broke," I said`); others drift by a bit or
two.

**The decoder is a section.** Retrieval is exact; generation is a *noisy* section —
the text lands near the section, not on it. This is the fiber/section theme in
text form.

Caveat: one paraphrase prompt; a trained conditional decoder may be better.

Re-run:
```
python llm/tools/decode_to_text.py --layer 14 --depth 6 --coarse 3 --n 2000 --samples 32 --out target/decode-text
```
