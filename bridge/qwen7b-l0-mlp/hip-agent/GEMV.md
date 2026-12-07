# Decode: f16 KV and a gfx1100-tuned GEMV

Status: 2026-12-06, HIP v2.4. Follows `GEMM16.md` (prefill at CUDA parity).

The decode is weight-bound: each frame streams ~14.2 GB of f16 weights.
At v2.3 the HIP decode ran at ~516 GB/s effective (27.6 ms at L=0); the CUDA
v3.2 lane (RTX 3090 Ti) runs the same bytes at ~780 GB/s (18.2 ms). Torch's
f16 GEMV on the same 7900 XTX measures 662 GB/s.

## f16 KV cache

`CONFIG half_inputs` now includes `L{i}_KC/L{i}_VC`; the emitter treats the
cache as `__half` (`k_qwen_layer_f16`, `k_kv_store_h`, `k_kv_append_h`), and
the prefill/decode IPC path shares the half-sized cache. It halves KV memory
(TMAX=4096: 224 MB vs 448 MB) and is a new agreement class (K/V rounded to
f16).

Measured effect on the decode frame is small:

| context | f32 KV (v2.3) | f16 KV | Δ |
|---|---:|---:|---:|
| L=0 | 27.6 ms | 27.5 ms | 0.1 |
| L=2000 | 56.3 ms | 55.3 ms | 1.0 |

The long-context attention is **latency-bound, not KV-bandwidth-bound**:
`d_gqa_attn` runs on only `QNKV=4` blocks and walks the context serially with
two `__syncthreads()` per token. Halving the KV bytes removes ~3% of that
loop; it does not remove the serial dependency. A token-parallel (split-K)
decode attention is the real long-context lever, and it is not in this change.

## GEMV

`scripts/hip_gemv_parts.hip` sweeps 2-wide (`__half2`) vs 8-wide (`uint4`)
loads and split-K per shape on gfx1100. The harness flushes the ~96 MB
Infinity Cache before each run, so the absolute GB/s is pessimistic; the
relative ordering is what the call sites use.

| shape | k | n | best | split | GB/s |
|---|---:|---:|---|---:|---:|
| WQKV | 3584 | 4608 | 2-wide | 32 | 172 |
| WO | 3584 | 3584 | 2-wide | 32 | 141 |
| WGU | 3584 | 37888 | 8-wide | 4–8 | 572 |
| WDOWN | 18944 | 3584 | 8-wide | 48 | 391 |
| HEAD | 3584 | 152064 | 8-wide | 2 | 785 |

Small-n GEMMs want narrow tiles (more blocks); WGU/WDOWN/HEAD want 16-byte
loads. The fused `k_qwen_layer` now calls `d_gemv_part2` for WQKV/WO and
`d_gemv_part8` for WGU/WDOWN; the standalone `k_gemv_h8` handles m=1 (HEAD),
split 2.

End to end (resident decode, no attention weights touched):

| frame | v2.3 | v2.4 | CUDA v3.2 |
|---|---:|---:|---:|
| L=0 | 27.6 ms | **24.8 ms** | 18.2 ms |
| L=2000 | 56.3 ms | **52.7 ms** | 47.8 ms |
| prefill S=1024 | 402 ms | 403 ms | 378 ms |
| prefill S=2048 | 1088 ms | 1088 ms | 1077 ms |

## What is left

- The GEMV base is ~6.6 ms/frame behind CUDA. Our ~570 GB/s is below torch's
  662; reaching 662 would save ~3.3 ms/frame. The remaining difference is the
  gfx1100 cold-read path, not arithmetic.
- Long context: replace the 4-block serial attention with a token-parallel
  decode attention. f16 KV alone is a memory win, not a latency win.
- Host/agent: ~34 s of the v2.3 wall, ~3 ms/frame.

## Agreement

- f16 GEMM output: rounded to f16 then widened (prefill).
- f16 KV: prompt/decoded K/V rounded to f16.
- Decode activations and accumulation stay f32.
- Validated by the H1 token check (12095 → 13) and the 16-task suite; the
  suite checks task outcomes and artifacts, not logits.
