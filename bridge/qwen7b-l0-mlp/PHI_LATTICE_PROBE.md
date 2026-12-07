# φ-lattice probe — closure and fit on Qwen2 weights/activations

Status: 2026-12-04. Measurement, not a certificate. The encoder was checked
against the trusted `jotnar_t2_encode` on four values; the probe uses the same
φ-lattice form.

## Setup

- Samples:
  - `w_q0` — 4,096 weights from layer 0 `q_proj`.
  - `w_down13` — 4,096 weights from layer 13 `down_proj`.
  - `w_o27` — 4,096 weights from layer 27 `o_proj`.
  - `w_mix` — 5,120 weights across layers 0/7/14/21/27.
  - `act_mix` — 5,120 last-token hidden values across layers 0/7/14/21/28
    for the prompt “The capital of France is”.
- Encoding (T2/φ):

  ```text
  value = sign * phi^((e - BIAS)/K) * (1 + m / 2^M)
  K = 512, BIAS = 32768, M = 30
  ```

- Closure: take the quantized `x`, compute `x*φ` and `x/φ`, re-encode, and
  check the level shift (`±K`) and mantissa.
- Fit: compare bases at **matched level spacing**:
  `K_b = K * log(b)/log(φ)`, `m_bits = 0` (the level lattice itself), for
  φ, e, silver (1+√2), 2, and 10.
  At `m_bits=30` all bases reconstruct at ~2e-10 because the mantissa absorbs
  the level choice; the level-only comparison is the meaningful one.

## Closure

| sample | direction | level exact | mantissa exact | within 1 |
|---|---|---:|---:|---:|
| w_q0 | ×φ | 1.0000 | 1.0000 | 1.0000 |
| w_q0 | ÷φ | 1.0000 | 1.0000 | 1.0000 |
| w_down13 | ×φ / ÷φ | 1.0000 | 1.0000 | 1.0000 |
| w_o27 | ×φ / ÷φ | 1.0000 | 1.0000 | 1.0000 |
| w_mix | ×φ / ÷φ | 1.0000 | 1.0000 | 1.0000 |
| act_mix | ×φ / ÷φ | 1.0000 | 1.0000 | 1.0000 |

This is expected: the φ-lattice is automorphic on its own exponent grid. It
validates the lattice, **not** the model data.

## Fit (level lattice, matched spacing)

| sample | φ | e | silver | 2 | 10 | best |
|---|---:|---:|---:|---:|---:|---|
| w_q0 | 2.41e-4 | 2.38e-4 | 2.37e-4 | 2.64e-4 | **2.35e-4** | 10 |
| w_down13 | 2.39e-4 | 2.37e-4 | **2.32e-4** | 2.65e-4 | 2.35e-4 | silver |
| w_o27 | 2.39e-4 | 2.39e-4 | 2.37e-4 | 2.60e-4 | **2.36e-4** | 10 |
| w_mix | 2.34e-4 | **2.34e-4** | 2.34e-4 | 2.62e-4 | 2.35e-4 | e |
| act_mix | 2.34e-4 | 2.34e-4 | **2.31e-4** | 2.46e-4 | 2.34e-4 | silver |

Residual entropy is **5.6–6.0 bits** (64 bins, max 6.0): the residuals are
nearly uniform across the level cells. Level entropy is 4.4–4.9 bits.

## Findings

1. **Closure holds exactly** for ×φ and ÷φ on the quantized values. That is a
   property of the φ-lattice, not evidence that Qwen2 is φ-structured.
2. **φ is competitive but not the best base** on this sample. Base 10, e, and
   silver edge it out by ~1–3%; base 2 is slightly worse in mean error and
   lower in residual entropy. The spread is small.
3. **The residuals are near-uniform**, so there is no visible clustering on a
   φ grid. This is a neutral/negative result for the empirical bridge at this
   resolution.
4. **At 30 mantissa bits the base choice is invisible** (~2e-10); the level
   lattice is the meaningful object. This is why the fit table uses
   `m_bits=0`.
5. **No manipulation claim.** The probe measures representation; it does not
   show how to steer or edit the model.

This is consistent with the yarn-ball boundary: the φ-lattice is automorphic
and extremal for uniformity, but real model data need not respect it. The
empirical bridge remains open; this sample does not support a distinctive
φ-structure.

## Boundary

- Small sample: 4k–5k values per source; one prompt for activations.
- Level-only fit; the residual layer at `m_bits=30` is a separate question.
- The encoder matches `jotnar_t2_encode` on four values; the probe is not a
  Jotnar certificate.
- No activation steering or fine-tuning was performed.

## Next

- Larger/layer-wise samples; a per-layer φ-fit map.
- If model improvement is the goal, a held-out **activation steering /
  fine-tune** experiment on code-task success, with a syntax + task gate.
- The agent-level levers remain templates, repair, and the stdlib preflight;
  the probe does not change that.

## Artifacts

- `phi_lattice_probe.py`
- `/tmp/opencode/jobs/phi_probe/results.json`
