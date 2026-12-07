# v12.0 baseline artifacts

Frozen 2026-12-05. Tag: `qwen7b-geometric-v12.0`.

- `baseline.json` — machine-readable correctness, hashes, and performance.
- `direct_t2z_4prompts.json` — direct container 4/4, 32/32 vs HF f32.
- `hf_p1p4_bench.json` — HF fp16 p1–p4, cache and full-forward, B=1 and B=4.
- `hf_throughput_baseline.log` — HF fp16 B=8, 32/64/128 tokens.
- `hf_throughput_fp32_resid.log` — HF fp32-residual B=8.

Large artifacts live outside the repo:

- Container: `/home/balrog/models/t2z/qwen2-7b.l2.t2z`
  - sha256 `09c778850a789a1bf8604eff230411d6fe4567e1280f1ee9177b8f8f7d92f102`
- Decoded cache: `/home/balrog/models/t2z/runtime/qwen_cache_t2z`
  - 1,357 files, manifest sha256
    `8a953caa84e246cd79bd61ffb910656b28feb97c3bd9467dca776ad8bc89c7e1`
- Full store: `/home/balrog/models/t2z/baselines/v12.0/`

See `docs/V12_0_BASELINE_FREEZE.md` for the gate, the hard Jotnar-emission
rule, and the Option 1 / Option 2 plan.
