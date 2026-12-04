# Freeze — `qwen7b-agent-v11.4`

Status: 2026-12-04. Tag `qwen7b-agent-v11.4`. Closes the last parity boundary:
the **LLM-driven 16-task suite** passes through the Rust loop + llama backend
on both CUDA and ROCm, including from the offline bundles.

Extends `FREEZE_AGENT_V11_3.md`; requirements in `REQUIREMENTS_V11.md`;
dependency audit in `agent/DEPENDENCY_AUDIT_V11.md`.

## What is frozen

| layer | implementation |
|---|---|
| task runner | `jotnar-agent-rs tasks --gguf PATH [--only NAME] [--out DIR]` |
| tasks | the 16 v9 goals, with Jotnar/native replacements for the two Python code tasks |
| checks | exit, protocol errors, PNG count, keywords, files, verify usage, memory |
| loop fixes | plot `expr` planning guidance; larger planner/summary token budgets; concrete verify-subgoal replacement |
| backend | llama.cpp GGUF (CUDA / ROCm) |

The two Python code tasks are replaced by:
- `workspace_python` → write `hello.asm` (`IN A`, `IN B`, `OUT = IADD(A, B)`)
  and run it with `workspace_run` + a JSON payload.
- `workspace_script` → native `csv_mean` template writing `summary.txt`.

## Results

| check | CUDA | ROCm |
|---|---|---|
| **LLM-driven `tasks`** | **16/16** | **16/16** |
| **LLM tasks from offline bundle** | **16/16** | **16/16** |
| deterministic `parity` | 16/16 | 16/16 |
| llama selftest | calc → 4 | calc → 4 |
| throughput | 144.6 tok/s | 108.0 tok/s |
| audio selftest | pass | pass |
| Rust tests | 15/15 | 15/15 |
| frozen v9 planning suite (Python oracle) | **16/16** | — |

Task wall times were ~2–5 s each on CUDA and ~3–7 s on ROCm.

## What was fixed to get there

- **Plot planning**: the plan prompt now insists on one `plot` subgoal with
  `expr`/`x_min`/`x_max`/`steps`; it no longer plans separate numpy/x-array
  steps. `plot`'s description says the same.
- **Token budgets**: planner decisions 160 → 512 tokens and summaries
  384 → 512, because the Jotnar payload decision was being truncated mid-JSON.
- **Verify subgoals**: the planner sometimes dropped the final "then verify"
  clause or emitted a vague check. The loop now derives a concrete verify
  instruction from the goal (`verify X contains 'Y'`, `verify X is N pixels
  wide and M pixels high`) and replaces/appends it before execution.
- **Image guidance**: image ops use the last plot by default (`input_path`
  omitted or `"last"`).

## Commands

```sh
jotnar-agent-rs tasks --gguf model.gguf
jotnar-agent-rs tasks --gguf model.gguf --only plot_verify
jotnar-agent-rs parity
```

Results are written to `$JOTNAR_HOME/tasks/results.json`.

## Footprint

Unchanged from v11.3: 59 runtime crates with `cuda,stt,tts` (108 incl. build
deps), 63 MB CUDA / 109 MB ROCm binaries + 6.8 MB `jotnar` runner, 6.4 GB
CUDA / 5.6 GB ROCm offline bundles.

## Remaining

- Retire `agent/install.sh` and the v10 Python package from the deploy path;
  keep the v9 bridge only as the regression oracle.
- Optional: pure-Rust TTS (Kokoro/Candle) instead of ONNX Runtime + espeak.

## Hashes

| file | sha256 |
|---|---|
| `src/tasks.rs` | `bf4d858e2503e2108deb0933b654d54529b71fd2c6fd888ab077df812397e572` |
| `src/prompts.rs` | `ccce0fc8b93777bb0417344262fd6dd08e4b511785401cc91cea44ceaeba1fc6` |
| `src/agent_loop.rs` | `8d0bea968a5f9b0a8739dd8815b166b5dad2ce2130887944275ed80b156209a3` |
| `README.md` | `6931288857de045c0c71e8c7e8569378928fae50ce761e93264d379d69427ee2` |
| `REQUIREMENTS_V11.md` | `3bd3a5ff63c6ee95df19c8f1ffe22e8b7c9b18b71d6f90bfa36c883ffec52d3d` |
| `DEPENDENCY_AUDIT_V11.md` | `a04da0b9bae4824f1b196072730a4487ed454b7a9fd831f407582face2efe76b` |
| `Cargo.lock` | `17614837a033ffc72b3e73eb0dd6bb6482e81156fe57b6ac4f23a1109e88648e` |
| `Cargo.toml` | `aee6d3c04e1d523a0d98c4fae87d682d4926d63504c2553a51435f7e27be49e7` |
