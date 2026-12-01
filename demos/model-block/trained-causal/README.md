# Causal tiny checkpoint

> **Status: experimental.** The KV, lease, and serving gates last passed on the
> live fleet on 2026-11-22 and were not re-run when this branch was integrated.

This is the same 2-block, 4-head, 64-wide byte model as
[`../trained`](../trained), retrained with a **causal attention mask** so a
prefix KV cache is exact.

```text
checkpoint   jotnar.model.checkpoint/1, F32, 22 tensors
model        D=64, 2 blocks, H=4, Dh=16, inter=128, vocab=256, context=16
tokenizer    byte-level (identity on 0..255)
objective    next byte from a 16-byte context, cross-entropy at the last position
mask         causal (col <= row), additive -1e9 above the diagonal
corpus       identical to ../trained/corpus.tar.gz
             sha256 eb51498b55d742009b093d9a231e9739df49f80bf48da039949b940b126bf0a7
training     2,500 steps, batch 64, AdamW lr 2e-3 cosine, seed 0, CPU F32, 8 threads
loss         3.13 bits/byte train, 3.25 bits/byte val (uniform = 8.00)
```

Reproduce from the historical corpus snapshot:

```sh
mkdir -p /tmp/jotnar-corpus
tar -xzf demos/model-block/trained/corpus.tar.gz -C /tmp/jotnar-corpus
python3 scripts/train_tiny_model.py --causal \
  --corpus-root /tmp/jotnar-corpus \
  --steps 2500 --threads 8 --seed 0 \
  --out /tmp/trained-causal
```

## Why causal

The non-causal checkpoint cannot use a prefix KV cache. With full (unmasked)
attention, appending a token changes the block output for every earlier row, so
their K/V in the next block also change. A reused prefix cache is not exact.
The proof and the measured divergence are in
[`artifacts/jotnar-wall/KV_BLOCKER.md`](../../../artifacts/jotnar-wall/KV_BLOCKER.md).

With a causal mask, appending a token leaves every earlier row unchanged. The
controller can keep the K/V history and compute only the new row. The cache is
then exact by construction, up to the checkpoint's 16-token context. Once the
window would slide, the learned absolute position embeddings change and the
cache must be recomputed; the gate stops at max context and says so.

This is a tiny next-byte model, not a chat model. The claim is execution,
coexistence, and reproducibility, not language quality.
