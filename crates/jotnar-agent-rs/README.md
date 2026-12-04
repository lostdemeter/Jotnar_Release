# `jotnar-agent-rs` — v11 slice 1

Rust CLI shell for the Jotnar agent. No Python, no torch, no virtualenv.

This slice deliberately ports the **easy** pieces:

- `doctor`: backend detection (ROCm/CUDA/MPS/CPU), GPU/VRAM, model existence
  and size, model-fit advice, TTS paths, STT status, `bwrap`, audio sinks.
- tools: `calc`, `now`, `echo`, `workspace_list`, `workspace_read`,
  `workspace_write`, `verify` (file/text/json/value), `remember`, `recall`.
- a tool REPL;
- the plan → execute → verify → reflect **agent loop** with memory,
  compaction/prune/metrics, and an `echo` backend;
- a `scripted` backend for tests.

Not yet: real LLM inference (llama.cpp/candle), image/audio/TTS/STT tools,
plot/templates, and the Python execution sandbox. The v10 Python
`jotnar-agent` remains the model front end until the Rust inference backend
lands.

## Build and run

```sh
cargo build --release -p jotnar-agent-rs
./target/release/jotnar-agent-rs doctor
./target/release/jotnar-agent-rs doctor --json
./target/release/jotnar-agent-rs tools
./target/release/jotnar-agent-rs tool calc '{"expression":"(17*3+5)**2"}'
./target/release/jotnar-agent-rs run --goal "Use calc to compute 2+2." \
  --tools calc
./target/release/jotnar-agent-rs repl --tools calc
```

The REPL is a tool shell: `/doctor`, `/tools`, `/tool NAME JSON`, `/calc`,
`/now`, `/echo`, `/workspace`, `/quit`.

## Tests and gates

```sh
cargo test -p jotnar-agent-rs          # 11 unit tests
```

Verified in this slice:

- `calc`, `echo`, `verify value`, and workspace write/read match the Python
  tools exactly.
- The copied release binary runs on `mintsession2`; `doctor --model
  /home/mintsession2/.local/share/jotnar-agent/model` reports
  `backend=rocm`, `Radeon RX 7900 XTX`, `25.75 GB`, model 15.24 GB, TTS ready.
- The echo loop: single goal, a `then` two-step goal (calc once, then actor),
  and forced compaction/prune/metrics (`L0 -> L1`, 2 metrics rows).
- The Rust REPL runs a plain goal through the loop.
- The frozen v9 task suite is re-run after each refactor (see the report).

## Design notes

- Dependencies: `serde_json` + `regex` only. No clap, no tokio, no torch.
- Backend detection uses `nvidia-smi`, `rocminfo`, `/dev/kfd`, and `lspci`;
  it does not import a Python or torch stack.
- Workspace paths are canonicalized and confined to the workspace root.
- Memory is a Rust JSONL at `$JOTNAR_HOME/memory/rust.jsonl`, separate from the
  Python memory file while the two shells coexist.
- `stt` is reported as not ported rather than pretending the Python stack is
  available.

## Next

- Rust inference backend (`llama.cpp-rs` + GGUF on CUDA/HIP) behind a
  `Backend` trait, then the extracted agent loop and the remaining tools.
- Keep v10 as the oracle until a gated parity comparison passes.
