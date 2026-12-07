# Freeze — `qwen7b-agent-v11.3`

Status: 2026-12-04. Tag `qwen7b-agent-v11.3`. Full Rust tool parity: every
v9/v10 tool now has a Rust implementation, `workspace_run` is a Jotnar
listing runner (no Python), and a deterministic 16-task parity check passes.

Extends `FREEZE_AGENT_V11_2.md`; requirements in `REQUIREMENTS_V11.md`;
dependency audit in `agent/DEPENDENCY_AUDIT_V11.md`.

## What is frozen

| layer | implementation |
|---|---|
| plot | `image` crate, 840x540 PNG (line/bar/scatter, expr or x/y) |
| image | info/gray/edges/blur/resize/crop/rotate/threshold |
| verify | file/text/json/value/**image**/all |
| CSV | `csv_stats` (count/sum/mean/min/max/stdev/groups) |
| templates | `csv_mean`, `csv_group_mean`, `csv_plot`, `text_wordcount`, `csv_filter`, `json_summary`, `text_upper`, `sum_numbers` |
| code tool | `workspace_run` executes **Jotnar listings** with a JSON payload |
| runner | Rust `jotnar` binary, installed as `$JOTNAR_HOME/bin/jotnar` |
| parity | `jotnar-agent-rs parity` (16 deterministic tasks) |

There is no Python execution path. `workspace_run` rejects `.py` with a hint
to use a Jotnar listing or a native template.

## Results

| check | CUDA | ROCm |
|---|---|---|
| `parity` (tool-level, 16 tasks) | **16/16** | **16/16** |
| offline bundle install + parity | **16/16** | **16/16** (`--bundle`) |
| llama selftest | calc → 4 | calc → 4 |
| throughput | 144.4 tok/s | 107.9 tok/s |
| audio selftest | pass | pass |
| Rust tests | 15/15 | 15/15 |
| frozen v9 planning suite | **16/16** | — |

The `parity` tasks mirror `agent_tasks.py`:

1. plot + explain
2. plot + edges
3. plot + grayscale + dimensions
4. plot + verify 840x540
5. calc
6. remember/recall
7. workspace notes + verify
8. Jotnar 2+2 (replaces the Python hello.py task)
9. native `csv_mean` → `summary.txt` (replaces the Python script.py task)
10. csv_stats
11. template csv_mean
12. template csv_plot
13. template csv_filter
14. template json_summary
15. template text_upper
16. template sum_numbers

## Dependency footprint

| metric | v11.2 | v11.3 |
|---|---:|---:|
| runtime crates (CUDA+stt+tts) | 42 | **59** |
| total crates incl. build deps | 93 | **108** |
| CUDA binary | 62 MB | **63 MB** |
| ROCm binary | 108 MB | **109 MB** |
| `jotnar` runner | — | **6.8 MB** |
| CUDA bundle | 6.3 GB | **6.4 GB** |
| ROCm bundle | 5.6 GB | **5.6 GB** |
| Python at runtime | none | **none** |

`image` (PNG-only) and `csv` are pure Rust. The runner is a separate Rust
binary; installs and bundles carry it and set `JOTNAR_JOTNAR_BIN`.

## Commands

```sh
jotnar-agent-rs parity
jotnar-agent-rs tool plot '{"expr":"x**2","steps":11}'
jotnar-agent-rs tool image '{"op":"edges"}'
jotnar-agent-rs tool csv_stats '{"path":"data.csv","column":"y"}'
jotnar-agent-rs tool template_run \
  '{"name":"csv_mean","args":{"path":"data.csv","column":"y","out":"summary.txt"}}'
jotnar-agent-rs tool workspace_run \
  '{"listing":"IN A\nIN B\nOUT = IADD(A, B)\n",
    "payload":{"A":{"kind":"I64","shape":[1],"data":[2]},
               "B":{"kind":"I64","shape":[1],"data":[2]}}}'
```

## Not yet / next

- LLM-driven parity on free-form goals: `parity` is deterministic tool-level;
  the v9 Python suite remains the planning oracle.
- Retire `agent/install.sh` and the v10 Python package from the deploy path;
  keep the v9 bridge as the regression oracle.
- Optional: pure-Rust TTS (Kokoro/Candle) instead of ONNX Runtime + espeak.

## Hashes

| file | sha256 |
|---|---|
| `src/media.rs` | `b820af2effe2e732b5cd65cd3d0496d4524375898a990d53778eb91ce8d8fc85` |
| `src/data.rs` | `35ff52b4589b979c24b2df41661301b1718892b7dacd6d80804240fe92b5c8f8` |
| `src/runner.rs` | `d13b149c14faedba3952c2b3a749cc4ff856aba4e3a91995ecdfe004225ac1ef` |
| `src/parity.rs` | `b8e91852f234d8b77cedabd99cf7a0893a594b98863180cedeff95b8b001edfe` |
| `src/tools.rs` | `67e648fee3a1bf86a78685296977229466732a061078cec08b6db1e83646f0f1` |
| `src/prompts.rs` | `c153e968388d3ddc3eae926ab3ea4daff2e859785bc10dcf05880313786836db` |
| `Cargo.toml` | `aee6d3c04e1d523a0d98c4fae87d682d4926d63504c2553a51435f7e27be49e7` |
| `Cargo.lock` | `17614837a033ffc72b3e73eb0dd6bb6482e81156fe57b6ac4f23a1109e88648e` |
| `agent/install_rust.sh` | `3896c6b200a6aede0b33cbdf0bae9b6ec69f7dff39b6e8b7bb985f36688f192e` |
| `agent/install_offline.sh` | `ffc05f5784eefb5ca61b54420e0d2f19823d21928cf1b41dc8d12a78d3edd0d0` |
| `agent/make_bundle.sh` | `f48126c24979ccadab0e6f28ae0fac3ae2cae085a1ac0c6cbce9b1bac994d6ce` |
| `agent/deploy_ssh.sh` | `16027390f45d5589591f2e7070d428ee1c826eb4bd3b01f9fae175475a20df86` |
| `REQUIREMENTS_V11.md` | `a1eac2ca3b5e951f2dbeb74c8fece5eb3d827e849a2b8b5854433f0769a66a63` |
