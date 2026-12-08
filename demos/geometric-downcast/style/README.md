# Style as frame — paired-style measurement

`llm/tools/style_frame.py` generates plain/Austen/terse texts for 40 topics with
Qwen2.5-1.5B-Instruct, mean-pools layer-14 hidden states, estimates the style
frames on 30 training topics, and tests them on 10 held-out topics.

**Gated result:** the style-identity contrast `v_austen - v_terse` separates the
held-out topics 10/10 (sign 1.00 ≥ 0.90). The *absolute* style frame is shared
(cross-style sign 0.90), the 5-D subspace captures 47% (not 90%), and the
held-out style probe/content cosine are 0.8–0.9. The strong "5-D absolute author
vector" claim is refuted on this setup.

`texts.json` and `metrics.json` are the committed run. Re-run (GPU) with:

```sh
python llm/tools/style_frame.py --topics 40 --train 30
```

The full write-up is in the study workspace (`synthesis/STYLE_AS_FRAME_RESULT.md`).
