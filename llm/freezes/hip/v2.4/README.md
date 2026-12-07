# HIP agent lane — v2.4 (f16 KV + gfx1100 GEMV)

Status: 2026-12-06. HIP speed baseline; prefill at CUDA parity.

| field | value |
|---|---|
| version | **hip-agent-v2.4** |
| tag | **`qwen7b-agent-jotnar-hip-v2.4`** |
| host | mintsession2, 192.168.1.195 |
| GPU | Radeon RX 7900 XTX (gfx1100) |
| task suite | Qwen agent v9, 16 tasks |
| result | **16/16 passed** |
| total wall | **595.9 s** (9.9 min) |
| aggregate | **18.57 tok/s** |

## What changed from v2.3

1. **f16 KV cache.** `CONFIG half_inputs` includes `L{i}_KC/L{i}_VC`; the
   fused kernel is instantiated as `k_qwen_layer_f16`, the prefill uses
   `k_kv_store_h`, and the decode IPC path shares the half-sized cache.
   TMAX=4096 cache: 224 MB vs 448 MB.
2. **gfx1100-tuned GEMV.** Per-shape split-K and load width:
   `d_gemv_part2` (2-wide, split 32) for WQKV/WO, `d_gemv_part8` (uint4,
   8-wide) for WGU (split 8) and WDOWN (split 48), `k_gemv_h8` (split 2) for
   the HEAD. The fused workspace grew to 390,656 floats.

See `../GEMV.md` for the per-shape sweep and why f16 KV is a memory win but
not a latency win.

## Results

| task | CUDA v3.2 s | HIP v2.3 s | HIP v2.4 s | v2.4/CUDA |
|---|---:|---:|---:|---:|
| plot_explain | 31.0 | 42.0 | 39.6 | 1.28× |
| plot_edges | 34.9 | 45.3 | 43.1 | 1.23× |
| plot_gray_info | 38.8 | 50.1 | 44.2 | 1.14× |
| plot_verify | 29.9 | 39.3 | 37.2 | 1.24× |
| calc_explain | 16.8 | 24.4 | 23.1 | 1.38× |
| remember_recall | 15.0 | 21.7 | 20.5 | 1.37× |
| workspace_notes | 21.3 | 28.5 | 27.2 | 1.28× |
| workspace_python | 29.9 | 40.3 | 38.0 | 1.27× |
| workspace_script | 63.3 | 78.5 | 74.2 | 1.17× |
| csv_stats | 22.9 | 30.4 | 29.0 | 1.27× |
| template_csv_mean | 27.9 | 36.5 | 34.6 | 1.24× |
| template_csv_plot | 36.4 | 47.1 | 44.6 | 1.23× |
| template_csv_filter | 33.2 | 42.9 | 40.6 | 1.22× |
| template_json_count | 27.6 | 35.9 | 34.0 | 1.23× |
| template_text_upper | 24.3 | 32.2 | 30.5 | 1.26× |
| template_sum_numbers | 28.5 | 37.4 | 35.5 | 1.25× |

- **16/16 passed.**
- HIP v2.4: 11,067 tokens / 595.9 s / **18.57 tok/s**.
- HIP v2.3: 11,152 tokens / 632.5 s / 17.63 tok/s.
- CUDA v3.2: 11,152 tokens / 481.7 s / 23.15 tok/s; HIP is
  **1.24×** slower on wall.
- **Token-normalized**: v2.4 generate 46.2 ms/token vs v2.3
  49.1 ms/token (**1.063×**). The wall
  token counts differ (11,067 vs 11,152) because the new numerics move a few
  stop points; the frame bench is the controlled comparison.

## Controlled frame times

| frame | CUDA v3.2 | HIP v2.3 | **HIP v2.4** | v2.4/CUDA |
|---|---:|---:|---:|---:|
| prefill S=1024 | 378 ms | 402 ms | 403 ms | 1.07× |
| prefill S=2048 | 1077 ms | 1088 ms | 1088 ms | 1.01× |
| decode L=0 | 18.2 ms | 27.6 ms | **24.8 ms** | 1.36× |
| decode L=2000 | 47.8 ms | 56.3 ms | **52.7 ms** | 1.10× |

## Agreement classes

- **f16 GEMM output** (prefill): each GEMM result is rounded to f16, then
  widened to f32 (v2.3).
- **f16 KV** (new): prompt and decoded K/V are rounded to f16 before the
  attention reads them.
- **GEMV split order** (new): the decode partial sums use different split-K
  boundaries (32/48/8/2 vs 16/2/16), so f32 accumulation is not bit-identical
  to v2.3 even though each term is the same.
- Decode activations and accumulation remain f32.
- The suite checks task outcomes and artifacts, not logits.

## Correctness

- 16/16 tasks; H1 prefill 12095 → decode 13; 2-task subset 2/2.
- 108 library tests pass (`cargo test --lib`).

## Remaining gap

- Decode base ~6.6 ms/frame behind CUDA (GEMV ~570 GB/s vs ~780; torch on
  this card is 662).
- Long context: the 4-block serial attention is latency-bound; f16 KV removes
  ~3% there. A tiled/prefetched decode attention is the next lever.
- Host/agent: ~34 s of the wall.

## Reproduce

```sh
cd ~/jotnar
export QWEN_BACKEND=jotnar \
       JOTNAR_RUN=$HOME/jotnar/runs/agent-jotnar \
       JOTNAR_IO=$HOME/jotnar_io \
       JOTNAR_EMB=$HOME/jotnar_emb.npy \
       JOTNAR_PREFILL_IO_1024=$HOME/prefill1024_io \
       JOTNAR_PREFILL_IO_2048=$HOME/jotnar_io
~/jotnar-venv/bin/python bridge/qwen7b-l0-mlp/agent_tasks.py
```

## Boundaries

- Task outcomes and artifacts, not logits.
- CUDA v3.2 (RTX 3090 Ti) is the reference; the ROCm HF lane is not (NaN).
- f16 KV and the GEMV split order are new agreement classes.
- The wall/token-count difference is from stop-string movement, not a task
  change.
