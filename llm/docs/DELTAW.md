# ΔW rank-1 contract — Qwen2.5-1.5B, L14_WQKV

The first exact claim about a real model in this lane, plus the measured effect.
The object is a task vector at one stream:

```
ΔW = W_instruct − W_base = Σ_i s_i u_i v_iᵀ
```

Stream: `L14_WQKV.f16`, shape `[1536, 2048]`, 3,145,728 parameters, rank 1536.

## Algebraic contract

| check | result |
|---|---|
| `k=0` bytes equal base | **true** |
| empty thread set is base | **true** |
| full recompose, relative Frobenius error | **2.86e-15** |
| full recompose ≤ 1e-12 | **true** |
| full set cast to f16 equals instruct bytes | **false** |
| naive add-then-subtract is exact | **false** |

Spectrum:

```
sigma_max 4.40e-2   sigma_min 7.59e-5
energy top-8  12.6 %      top-32 30.4 %
k(99 %) = 518            k(99.9 %) = 983   (rank 1536)
```

Three facts follow:

1. **The contract holds where it is algebraic.** The empty set is the base
   byte-for-byte, and the full set recomposes ΔW to f64 precision.
2. **The f16 image is a gap.** The full reconstruction is exact in f64, but
   casting it back to f16 does **not** reproduce the instruct bytes. The thread
   chart does not descend to the bounded representation. This is the
   `Gap_16` object, not an SVD error.
3. **Recomputation is the contract, not subtraction.** Adding all threads and
   subtracting them again is not bit-exact; exactness comes from recomputing
   the matrix from the thread set, matching the prior zero-axis contract.

## Measured effect (one layer, 8 prompts)

The out work dir is base on every stream except `L14_WQKV`; `k=0` is base.

| k | KL(base‖θ) | KL(instr‖θ) | top-1 vs base | top-1 vs instr | top-5 vs base | top-5 vs instr |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 1.231e-1 | 1.00 | 0.88 | 1.00 | 0.85 |
| 8 | 5.11e-6 | 1.226e-1 | 1.00 | 0.88 | 1.00 | 0.85 |
| 32 | 1.25e-5 | 1.224e-1 | 1.00 | 0.88 | 1.00 | 0.85 |
| 128 | 2.11e-5 | 1.222e-1 | 1.00 | 0.88 | 1.00 | 0.85 |
| 1536 | 2.38e-5 | 1.217e-1 | 1.00 | 0.88 | 1.00 | 0.85 |

The full task vector at this one stream moves KL(base) by 2.4e-5 and KL(instr)
by 0.0014 (1.1 %). Top-1 and top-5 do not move. The shift is measurable — well
above the 1e-6 conversion floor — but it is not a steering handle.

## What this says

- **The task vector is not localized in one stream.** ΔW at L14 WQKV is
  high-rank (518 threads for 99 %) and its single-layer effect is marginal.
  The instruct shift is distributed across layers and streams.
- **This is the prior program's lesson on a real model:** geometry chooses the
  chart, but rank is the cost, and no single low-rank strand carries the
  change.
- **The contract is a useful gate even when the effect is small.** It separates
  "the edit is exactly what we said" from "the edit matters." Those are
  different claims and this run answers both.

## Precondition (and a caught baseline drift)

The effect is `base + ΔW_k at one stream`; the out work dir must equal base on
every *other* stream. An earlier run of this experiment silently measured an
out dir left at α=0.25 from the merge study: `k=0` gave `KL(base)=4.18e-3` and
`top-1 vs base=0.88`, matching the α=0.25 row, not base. The tool now asserts
byte equality of all non-target streams and the embedding before measuring, so
the baseline cannot drift again.

A secondary anomaly: `interpolate(α=0)` writes this stream byte-differently
from base even though the arithmetic is exact; the effect path overwrites the
target at `k=0`, so the measurement is valid, but the interpolation's α=0
identity deserves its own check.

## Next

1. **Localization sweep:** run the same contract on every layer/stream and rank
   where ΔW lives. One layer is weak; a profile across the stack is the useful
   object.
2. **Visited-subspace factor:** the prior `SHAPE_UNTANGLE` result says factor
   on `C = U_outᵀ W U_in`, not a global SVD, and expect rank 1024–2048 with
   2–6× better sections. That is the geometry to test next, not more rank-1
   terms at one layer.
3. **Same-boundary / different-interior:** a declared top-1 quotient plus a
   Gram/kernel invariant, using the merge family.

## Reproduce

```sh
python llm/tools/model_threads.py --a BASE --b INSTRUCT \
  --stream L14_WQKV.f16 --contract-only

python llm/tools/model_threads.py --a BASE --b INSTRUCT \
  --stream L14_WQKV.f16 --out OUT --snap SNAPSHOT \
  --ks 0,8,32,128,full
```
