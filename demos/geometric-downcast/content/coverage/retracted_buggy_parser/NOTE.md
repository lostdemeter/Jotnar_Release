# Retracted — parser bug

These artifacts were produced with `txt.split(")")[0]`, which truncates any expression containing
parentheses at its first inner `)` (`150*100/(100+50))` -> `150*100/(100+50`).

Effect: 4 of the 6 held-out families (`rev_pct`, `compound`, `sumdiff`, `pct_fee`) were scored
**zero regardless of what the model emitted**. The held-out aggregate and the per-family table built
on these files are invalid.

Kept only so the error is auditable. Corrected run: `../` (v3, fixed parser, 2 seeds).
