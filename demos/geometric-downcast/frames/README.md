# Frame battery v1 — measured, gated

`llm/tools/frame_battery.py` estimates contrast directions
`v = mean(h+ - h-)` on Qwen2.5-1.5B-Instruct (layer 14) and gates them on
held-out pairs: transfer (sign >= 0.90), content (same residual cosine >= 0.90
and > other), and specificity (cross-frame sign <= 0.60) plus a residual test
after removing the first shared direction.

**Result:** the seven word-level EN/ZH axes transfer at 1.00, with cross-lingual
cosines 0.31–0.53 (related, not identical — a rotation is the next test). The
five sentence-template contrasts transfer 1.00 but are **not specific** (cross
1.00, residual cross 0.83–1.00): the fixed template/slot dominates the
difference, so v1 refuses the sentence-frame claim. Style reproduces (0.90) with
content 0.87–0.88.

`atlas.json` (evidence), `pairs.json` (data), `directions.npz` (vectors).
Re-run (GPU): `python llm/tools/frame_battery.py`.

Full write-up: study workspace `synthesis/FRAME_BATTERY_V1.md`.
