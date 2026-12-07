# Fresh-work-dir validation

Three end-to-end runs of the release pipeline. All start from a work directory
with no pre-built artifacts.

## 1. CUDA, local HF snapshot (`cuda-fresh.json`)

Date: 2026-12-07. Target: CUDA (RTX 3090 Ti). Source: local HF safetensors
snapshot.

1. `llm/tools/convert_model.py` converted all 28 layers + HEAD. Against the old
   14 GB runtime cache: `WQ` exact; K/V/O/FFN within 1 f16 ULP (the old T2
   round-trip); biases within 1e-5.
2. `llm/gen/*` generated the decode and S=1024/S=2048 prefill listings with
   `KV_TMAX=4096`.
3. `jotnar build --target cuda` produced the three artifacts.
4. The full v9 suite ran through the resident service.

| metric | value |
|---|---:|
| tasks | **16/16 passed** |
| tokens | 11,088 |
| wall | **441.5 s** |
| aggregate | **25.11 tok/s** |
| generate | 437.6 s (39.47 ms/token) |
| prefill | 51.6 s (73 calls) |
| decode | 381.6 s (34.6 ms/token, avg context 1,158) |
| vs frozen CUDA v3.2 wall | **0.917×** (481.7 s) |

`calc_explain` smoke: PASS, 484 tokens, 14.5 s.

## 2. Clean download (CUDA, fresh `HOME`/`HF_HOME`)

A fresh `HOME=/tmp/opencode/cleanhome` and `HF_HOME=/tmp/opencode/cleanhome/hf`
force the `--download` path. The 15 GB Qwen2-7B-Instruct snapshot was fetched
into the clean cache; the converter ran 28 layers; the three CUDA artifacts
were built; `calc_explain` passed (484 tokens, 18.3 s). Work dir: 15 GB HF +
30 GB streams.

## 3. HIP, fresh `--no-per-layer` work dir (`hip-fresh.json`)

Date: 2026-12-07. Target: HIP (RX 7900 XTX, gfx1100). Release source on
mintsession2; the converter ran with `--no-per-layer` (the agent harness needs
only `decode_io` + `embed_f32.npy`; the 14 GB per-layer tree is skipped to fit
the 64 GB host).

| metric | value |
|---|---:|
| tasks | **16/16 passed** |
| tokens | 11,088 |
| wall | **430.5 s** |
| aggregate | **25.76 tok/s** |
| generate | 424.2 s (38.26 ms/token) |
| prefill | 53.2 s (73 calls) |
| decode | 365.7 s (33.2 ms/token, avg context 1,157) |
| vs release CUDA wall | **0.975×** |

`calc_explain` smoke: PASS, 484 tokens, 16.5 s.

## Summary

| run | tasks | tokens | wall | tok/s |
|---|---|---:|---:|---:|
| CUDA fresh (local snapshot) | 16/16 | 11,088 | 441.5 s | 25.11 |
| CUDA clean download | calc PASS | 484 | 18.3 s | — |
| HIP fresh (`--no-per-layer`) | 16/16 | 11,088 | **430.5 s** | **25.76** |

Artifacts: `cuda-fresh.json`, `hip-fresh.json`, `service-stats.txt`,
`hip-service-stats.txt`.
