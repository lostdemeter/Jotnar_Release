# Fresh-work-dir validation

Date: 2026-12-07. Target: CUDA (RTX 3090 Ti). Source: local HF safetensors
snapshot (the download path is implemented but was not exercised).

Pipeline:

1. `llm/tools/convert_model.py` converted all 28 layers + HEAD. Against the old
   14 GB runtime cache: WQ exact; K/V/O/FFN within 1 f16 ULP (the old T2
   round-trip); biases within 1e-5.
2. `llm/gen/*` generated the decode and S=1024/S=2048 prefill listings with
   `KV_TMAX=4096`.
3. `jotnar build --target cuda` produced the three artifacts from the release
   compiler.
4. `llm/runtime/agent_tasks.py` ran the full v9 suite through the resident
   service.

Result:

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
| v3.2 model generation | 436.7 s (same) |

`calc_explain` smoke on the same work dir: PASS, 484 tokens, 14.5 s.

The wall improvement over the frozen v3.2 is the harness startup fix; model
generation is unchanged. The token count differs by 64 because the converted
weights and timestamped tool outputs move a few stop points.

Artifacts: `cuda-fresh.json`, `service-stats.txt`.
