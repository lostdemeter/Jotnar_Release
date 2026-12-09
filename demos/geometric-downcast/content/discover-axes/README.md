# Discovery — the style basis is declared, not implied (local chords)

`llm/tools/discover_axes.py`, Qwen2.5-1.5B-Instruct layer 14.

Cluster local chord directions (each of 2,500 sentences to its 4 nearest
neighbours; 10k chords) with spherical k-means (k=8). Compare to the declared
frame directions.

| metric | discovered | shuffled-chord baseline |
|---|---:|---:|
| cluster coherence | 0.20–0.25 | **0.20–0.24** |

No better than random. Declared-frame best |cos| to a discovered axis:
sentiment 0.27, formality 0.24, politeness 0.23, tense 0.33, number 0.12.

**The near-orthogonal style basis is not implied by local chord structure.** The
local chords are isotropic, and the discovered clusters do not align with the
declared frames. The style basis is declared — at least by this local-chord
method.

Caveat: a global contrastive/dictionary method may find axes the local method
misses; the negative is method-specific.

Re-run:
```
python llm/tools/discover_axes.py --layer 14 --neighbors 4 --k 8 --n 2500 --out target/discover-axes
```
