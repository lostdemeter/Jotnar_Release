# GGUF token-parity reference harness

`llama_greedy.c` is a minimal llama.cpp reference used for the T2 parity gate in
`docs/T2_COMPACT_FORMAT.md` §G.2.

Settings:

- CPU execution, greedy sampler
- flash attention disabled
- **f32 KV cache** (`type_k` / `type_v` = `GGML_TYPE_F32`)
- raw prompt text (no chat template), `add_special = false`
- prints prompt token IDs, top-3 logits per step, and the generated token IDs

## Build

Against a llama.cpp checkout with built libraries:

```sh
LLAMA=/home/balrog/Documents/OpenCode/llama.cpp-dory
cc -O2 -I "$LLAMA/include" -I "$LLAMA/ggml/include" \
   -L "$LLAMA/build/bin" -Wl,-rpath,"$LLAMA/build/bin" \
   -o llama_greedy llama_greedy.c -lllama -lggml
```

## Run

```sh
LD_LIBRARY_PATH="$LLAMA/build/bin" \
  ./llama_greedy ~/models/qwen2-7b-instruct-q5_k_m.gguf \
  "The capital of France is" 8
```

## T2 side

The T2 chain uses the GGUF-derived cache (`dequant-gguf`) and the GGUF
`token_embd` for prompt and generated-token embeddings. The parity protocol is
four 5-token prompts × 8 greedy tokens; the result is recorded in the spec.

The default llama.cpp reference (`f16` KV) flips two near-ties; with `f32` KV it
matches T2 exactly on all four prompts. The margins are recorded in the spec.
