# Geometric downcasting — exact operators, declared frames

Status: research note; the exact laws are reproduced by the demos and the MCP loop (the sealed certificates are study-workspace artifacts and are not shipped here). Every claim names its lane.
This extends `docs/T2_PHI_FLOAT.md` (the numeric model) and `docs/LADDER_OPS.md`.

The recurring result: an **operator** can be made exact, deterministic and
seedless; an **amplitude / frame / distortion** is a declared input, and is
either bounded (acceptance) or measured. Do not let "geometric" quietly become
"exact about the model".

## 1. The T2 → T downcast (4 planes → 3)

```text
value(T2) = s · φ^((e−BIAS)/K) · (1 + m/2^M)
value(T)  = s · φ^((e−BIAS)/K)
```

The downcast is **drop `m` and re-canonicalize `e` to the nearest rung** — not
"delete `m` and stop".

- **Exact** on the φ-lattice (`m = 0`): lossless.
- **Acceptance** off it: `|δ| = |m|/(2^M + m) ≤ φ^(1/1024) − 1 ≈ 4.70e-4`.
- Deleting `m` without re-canonicalizing is unbounded (storage allows `|δ|` up
  to 0.5).

`MUL` is `lattice_closed`, so on lattice points the downcast commutes with it
(`assert_zero` on `MUL(A,B) − MUL(B,A)` and mantissa stays 0). Off the lattice
the downcast is not depth-free while applied every layer; applied once at a
boundary it is carried, not amplified.

## 2. φ-block downcast/upcast round-trip — exact on a declared subspace

`GATHER` is `lattice_closed` (exact). A 3:5 ≈ 1:φ two-scale block:

```text
CONFIG t2 24
IN X AS T2:8x1
IN IDX_D AS I:2        # downcast: representatives {0,3}
IN IDX_U AS I:8        # upcast: broadcast to blocks {0,1,2},{3,4,5,6,7}
D = GATHER(X, IDX_D)
U = GATHER(D, IDX_U)
R = SUB(U, X)
```

On the declared subspace (piecewise-constant on the two blocks)
`upcast(downcast(X)) = X`, so `R` is the canonical zero (`assert_zero`, byte
parity). Off it, `R = SUB(U,X) = block-representative − X`, e.g. `max|R| = φ⁷ − φ³` for
`X = φ⁰…φ⁷` — a certified negative. This is the exact projection skeleton of a
0th-order φ-scale moment; the Gaussian amplitudes sit on top (see §3).

## 3. The φ-scale moment is a homomorphism

`MUL` adds φ exponents exactly:

```text
MUL(MUL(X, φ²), φ³) = MUL(X, φ⁵)     (mantissa stays 0)
```

So the ladder `σ_k = σ_0 φ^k` is **exact** on the φ-lattice. A Gaussian
amplitude `G = φ^k(1 + m/2^M)` is a *declared input*: its off-lattice part is
input quantization, `|m|/2^M ≤` half a rung, and the lane **refuses** to gate it
as a runtime `assert_max_abs` (the B3 tightness rule: a bound that cannot reject
an error above the structural estimate is not a gate). The exact part is the
φ-lattice skeleton; the amplitude is a codec contract.

## 4. Seedless projection — replace random JL with zeros

`riemann_structures` uses `phase_n(K) = γₙ·K mod 2π` and
`digit_n = ⌊B·phase/2π⌋`. With `B=2` the digit is one bit; map it to ±1 for a
seedless Rademacher JL/feature map:

```text
R_{n,j} = +1/√r   if (γₙ·j mod 2π) < π   else −1/√r     (γₙ = n-th Riemann zero)
```

No RNG, no seed, no state. On d=1536 → r=64 over 200 vectors (19,900 pairs) the
squared-distance ratio is statistically indistinguishable from random
(reproduce with `llm/tools/seedless_projection.py --measure`):

| projection | mean | std | p99 \|ratio−1\| |
|---|---:|---:|---:|
| γₙ phases | 1.010 | 0.177 | 0.458 |
| Gaussian | 0.993 | 0.183 | 0.467 |
| Rademacher | 1.001 | 0.184 | 0.492 |

The projection is an **exact integer linear map** in the exact lane
(`R(x1+x2) = R x1 + R x2`, `assert_zero`, byte parity). The *JL distortion* is a
geometric/statistical property — measured against the JL bound and the random
baseline, not runtime-gated (same lesson as §3).

### Orthogonal variant (`--basis hadamard`)

The sign basis is not orthogonal: at full rank `r=d` its rows are only
approximately orthonormal, leaving a ≈`1/√d` distance-distortion floor (measured
9.7% at d=256, 1-NN 0.81 on this activation set). A deterministic orthogonal map
removes it:

```text
D_j = ±1 from one γ₁ phase (deterministic sign diagonal)
H   = normalized Hadamard of n2 = next power of two ≥ d
R   = √(n2/r) · (H D)[:r, :d]
```

`H D` has orthonormal rows, so at `r=n2` the map is an **exact isometry** (0
distortion, 1-NN 1.0). A subsampled block is a Parseval frame. On the Qwen L14
activations (d=256, 16 real vectors) `r=176` is the smallest rank whose p99
distortion (0.107) fits the median neighbour margin (0.128) with 1-NN preserved;
the sign basis never fits that tail (p99 0.336 even at r=256). For d=1536 the
padding is to 2048: a Qwen capture gives `r=512` p99 0.120 ≤ margin 0.172 with
1-NN 1.0, and exactness needs `r=2048`, not `r=1536`.

**The key is part of the frame.** With a consecutive key, a zero whose `γ/(2π)`
is near an integer is near-constant over `j=1..d` (`γ₇₀`, `γ₁₂₄` at d=256), and
rows can duplicate (rank 251/256). The fix is the **golden step** `φ⁻²`
(Hurwitz-optimal, lowest finite-N discrepancy; Echion P1 measured chi² 0.3 vs
9.6 for a raw zero and adopted `GOLDEN_STEP`). `--key golden` is the default;
`seedless_projection.py --check` refuses a rank-deficient basis and warns on
constant rows. Still seedless: γ₁, a fixed Hadamard, the golden step, no RNG.
This is a measurement (`demos/geometric-downcast/qwen/`), not a runtime gate.

## 5. Operator vs frame

The operator can be exact and seedless; the **frame** is input-dependent. On
Qwen2.5-1.5B at L14–L19, an activation-derived SVD frame preserves next-token
top-1 at 0.93, while a weight-only frame (`col(o_proj) ∪ col(down_proj)`) reaches
only 0.75 (random 0.52–0.56; `llm/docs/QWEN_PROTOCOL.md`). So the write subspace is selected by the input, not
by the weights alone: declare the frame, bound the transport, and keep the
operator exact.

## 6. Compiler-level precomposition (`--opt 2`)

`MATMUL(MATMUL(X,R),W)` folds to `MATMUL(X,R·W)` when `R` and `W` are declared
inputs with values in the build payload. The fold deletes the `(m,n)`
intermediate and one matrix multiply, and prunes the now-dead `R`/`W` inputs (and
their `half_inputs`/`ipc_share`/`serve_inputs` entries), so the emitted artifact
really stops loading them.

The lane is explicit: `IMATMUL` is **exact** (i64 wrapping arithmetic is
`Z/2^64`; the fold is still byte-parity gated), while `MATMUL`/`MATMUL_F16` are
**acceptance** rewrites that apply only with a caller-declared
`--precompose-bound`, measured on the supplied payload. `R`/`W` may be F64 or
F32 (mixed kinds are skipped); `MATMUL_F16` adds the folded weight to
`CONFIG half_inputs`, and the CUDA/HIP f16 storage rounding is outside the
interpreter gate. The preconditions are
declared, not proved: `R`/`W` are constant weights (a `STATE` weight is refused
and repeat/break graphs are skipped — the pass is single-run, not loop-aware),
and a float bound measured on one payload is a sample bound, not a uniform one.
An acceptance bound below four ulps of the outputs is refused as not meaningful:
the interpreter realization (or any lowering) can differ by an ulp, so such a
bound would certify rounding noise. A weight named in
`CONFIG serve_input`/`serve_inputs` is not folded; the
`half_inputs`/`ipc_share` lists are scrubbed when their weights are pruned.

**Rank is a resource.** The projection rank `r` is chosen against the consumer's
measured margin, not by a theorem: `demos/geometric-downcast/qwen/` sweeps `r` on
real Qwen2.5-1.5B activations, reports the pairwise-distance distortion (mean,
p99) and 1-NN preservation, and takes the smallest `r` whose *p99* distortion is
inside the median neighbour margin with 1-NN preserved (there, `r=176` of
`d=256`). The tail and 1-NN
columns stay visible; a consumer that needs exact neighbours must refuse the
projection rather than lower the rank. A fixed downstream weight is a different
consumer — JL preserves distances, not an arbitrary linear map, so such a weight
needs to be trained in the projected space.

```sh
jotnar opt chain.asm --payload chain.payload.json --outputs Y --opt 2 \
  --out chain.opt.asm --payload-out chain.opt.payload.json --opt-report
```

A fold adds a generated weight input, so the reduced artifact expects the
**extended** payload (`--payload-out`, or `build`'s
`<workdir>/<name>.payload.json`). See
`demos/geometric-downcast/pipeline/precompose/` for a runnable exact case.

## Examples

`demos/geometric-downcast/` holds runnable listings for §2, §3, §4:
`jotnar check` and `jotnar run --payload …` show the exact residual and the
nonzero off-subspace residual. The exact laws are reproduced by the demo run and
the MCP `scope → declare → certify` loop; the sealed certificates themselves
are study-workspace artifacts.
