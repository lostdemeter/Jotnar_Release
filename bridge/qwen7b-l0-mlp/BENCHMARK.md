# Benchmark — HF Qwen2-7B fp16 vs the exact T2 lane

Status: 2026-12-03. Same hardware (RTX 3090 Ti + Xeon-class CPU), same batch
(p1–p8, 8 sequences), same horizon (8 greedy tokens), p1–p8 all 5 prompt tokens.
The fast lane is HF Qwen2 fp16; the exact lane is the T2 geometric path.

## Measured

| metric | HF fp16 (GPU, KV cache) | HF fp16 (GPU, full-forward) | exact T2 (CPU, B=8) |
|---|---:|---:|---:|
| prefill, 8×5 tokens | **0.024 s** | — | **262.8 s** (+46.3 s heads) |
| decode, 64 tokens | **0.144 s** | 0.214 s | 537.3 s (56 decode tokens) |
| per sequence-token | **2.26 ms** | 3.34 ms | **9.59 s** |
| whole job (64 tokens) | 0.168 s (cache) | **0.214 s** | **927.1 s** |
| peak memory | 15.3 GB VRAM | 15.3 GB VRAM | ~50 GB RAM + shmem (35.6 GB MLP + 9.7 GB tmpfs) |
| p1–p8 match | 7/8 (p5 near-tie) | **8/8** | **8/8** |

Ratios (exact / HF):

| comparison | gap |
|---|---:|
| prefill (40 token-rows) | ~10,950× (prefill only), ~12,900× incl heads |
| decode per token | ~4,240× (vs cache), ~2,870× (vs full-forward) |
| whole job | ~5,500× (vs cache), ~4,330× (vs full-forward) |

**Output quality matches** (8/8, full-forward protocol). **Speed does not.**

## Per-part breakdown

Exact decode, per step (8 sequences, ~76.5 s), from the layer trace:

| part | per step | share |
|---|---:|---:|
| attention (28 layers × ~0.25 s) | ~7.0 s | ~9% |
| MLP (28 layers × ~2.39 s) | ~66.9 s | ~87% |
| head (`head_b8`, 545M params) | ~4.7 s | ~6% |

Exact prefill (8×5 tokens, 262.8 s + 46.3 s heads):

| part | total | share |
|---|---:|---:|
| attention (8 seq × 28 layers × ~0.58 s) | ~130 s | ~42% |
| MLP (`mlp_b40`, 40 rows) | ~133 s | ~43% |
| first-token heads (8 × ~5.8 s) | ~46 s | ~15% |

HF native, profiled prefill + 2-token generate (CUDA time 64.1 ms):

| op | CUDA share |
|---|---:|
| `aten::mm` (GEMM) | 80.7% |
| `aten::addmm` | 7.2% |
| elementwise mul / mean / cat | ~6% |
| rest | ~6% |

The matmuls dominate both lanes. HF runs them on fp16 tensor cores with
resident weights; the exact lane runs integer block-floating on CPU and
unpacks packed weights per layer per call.

## Big-O (per layer unless noted)

`B` batch, `S` prefill rows, `T` decode length, `H` hidden (3584),
`I` intermediate (18944), `V` vocab (152064), `n_h` heads (28), `d` head dim
(128), `P` parameters.

| part | prefill | decode (per token) |
|---|---|---|
| embedding | O(B·S·H) | — |
| RMSNorm | O(B·S·H) | O(B·H) |
| QKV projections | O(B·S·H² + B·S·H·n_kv·d) | O(B·H² + B·H·n_kv·d) |
| RoPE | O(B·S·H) | O(B·H) |
| QKᵀ | O(B·S²·H) | O(B·H·T) |
| softmax | O(B·n_h·S²) | O(B·n_h·T) |
| PV | O(B·S²·H) | O(B·H·T) |
| O projection | O(B·S·H²) | O(B·H²) |
| MLP (gate/up/down) | O(B·S·H·I) | O(B·H·I) |
| head | O(B·S·H·V) (last row in generation) | O(B·H·V) |
| KV-cache append | — | O(B·H·T) |
| **T2 weight unpack** | **O(P_layer)** | **O(P_layer)** |
| **T2 KV re-encode** | — | **O(B·H·T)** |

The transformer asymptotics are **identical**; both are the same architecture.
The exact lane adds two implementation terms:

- **Packed-weight unpack, O(P_layer) per layer per call.** HF keeps fp16
  weights resident in VRAM; the exact lane reads/expands 6.25 B/param of packed
  planes into 10 B/param of `s/e/m/z` working arrays every layer, every token.
  For B=8 the unpack is ~233M elements/layer versus ~1.7G MACs/layer, and on
  CPU it is the larger cost (~1.7 s of the ~2.4 s MLP layer).
- **KV re-encode, O(B·H·T) per token.** HF appends to its KV cache; the exact
  lane encodes the growing cache back to T2 planes each step.

## Constants, not asymptotics

| | HF fp16 | exact T2 |
|---|---|---|
| arithmetic | fp16 tensor cores | integer block-floating, CPU |
| weights | 15.3 GB, resident in VRAM | 42 GB packed; 35.6 GB MLP in RAM + tmpfs |
| matmul rate | ~tens of TFLOP/s | a few GMAC/s |
| attention | fused SDPA/FlashAttention | explicit QKᵀ/softmax/PV |
| per-token weight traffic | none (resident) | O(P) unpack per layer |

The exact representation is **42 GB packed**, larger than the 24 GB of VRAM.
A GPU exact lane could not be fully resident on this card; it would stream
layers or need multiple GPUs. The CPU/42 GB lane is the memory-feasible exact
path. That, plus integer-vs-tensor-core arithmetic, is the ~10³–10⁴ constant
gap.

## Conclusion

- **Quality:** the exact lane and the fp16 full-forward lane both match HF f32
  on all eight prompts. The cached fp16 path flips p5, the near-tie; the
  full-forward protocol resolves it.
- **Asymptotics:** identical Big-O for every model part. There is no algorithmic
  advantage to press; the gap is implementation and hardware.
- **Native performance:** the fast lane **is** HF Qwen2 fp16 and runs at native
  speed. The exact T2 lane is a reference/audit implementation; on CPU it is
  ~3–4 orders of magnitude slower. Claiming the exact lane matches native speed
  would be false with the current implementation.
- **To close the gap for the geometric lane** would require GPU T2 kernels
  (integer/tensor-core block-floating), fused ops, resident or streamed weights,
  and a persistent service. The 42 GB representation against 24 GB VRAM is a
  hard constraint; streaming makes it memory-bound.

The practical architecture is the two-lane split: **fast fp16 for throughput,
exact T2 for the reference and audit**, with every manifest recording its lane.

Artifacts:
- HF benchmark: `/tmp/opencode/jobs/bench/hf_fp16.json`, `hf_profile.txt`
- Exact B=8 split run: `/tmp/opencode/jobs/batch_b8_split/manifest.json`
- Lane gate: `/tmp/opencode/jobs/fast/fp16_full/manifest.json`
- Code: `bench_compare.py`, `qwen_fast.py`, `kv_generate_batch.py`
