/*
 * llama_greedy.c — minimal llama.cpp greedy reference for T2 parity.
 * CPU-only, greedy sampler, no flash attention, f32 KV cache.
 * Build against llama.cpp headers/libs; see ref/README.md.
 */
#include "llama.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>


static void print_top(struct llama_context *ctx, const struct llama_vocab *vocab, const char *tag, int step) {
    const float *lg = llama_get_logits_ith(ctx, -1);
    int n = llama_vocab_n_tokens(vocab);
    int best[3] = {-1, -1, -1};
    for (int i = 0; i < n; i++) {
        float v = lg[i];
        if (best[0] < 0 || v > lg[best[0]]) {
            best[2] = best[1]; best[1] = best[0]; best[0] = i;
        } else if (best[1] < 0 || v > lg[best[1]]) {
            best[2] = best[1]; best[1] = i;
        } else if (best[2] < 0 || v > lg[best[2]]) {
            best[2] = i;
        }
    }
    printf("top %s %d", tag, step);
    for (int j = 0; j < 3; j++) printf(" %d:%.6f", best[j], lg[best[j]]);
    printf("\n");
}

static void die(const char *msg) {
    fprintf(stderr, "llama_greedy: %s\n", msg);
    exit(1);
}

static void log_silent(enum ggml_log_level level, const char *text, void *user_data) {
    (void)level;
    (void)text;
    (void)user_data;
}

int main(int argc, char **argv) {
    if (argc != 4) {
        fprintf(stderr, "usage: %s <model.gguf> <prompt> <n>\n", argv[0]);
        return 2;
    }
    const char *model_path = argv[1];
    const char *prompt = argv[2];
    int n_new = atoi(argv[3]);

    llama_log_set(log_silent, NULL);
    llama_backend_init();

    struct llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;
    struct llama_model *model = llama_model_load_from_file(model_path, mparams);
    if (!model) die("model load failed");
    const struct llama_vocab *vocab = llama_model_get_vocab(model);

    struct llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = 1024;
    cparams.n_batch = 512;
    cparams.n_ubatch = 512;
    cparams.n_threads = 8;
    cparams.n_threads_batch = 8;
    cparams.offload_kqv = false;
    cparams.op_offload = false;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cparams.type_k = GGML_TYPE_F32;
    cparams.type_v = GGML_TYPE_F32;
    struct llama_context *ctx = llama_init_from_model(model, cparams);
    if (!ctx) die("context init failed");

    llama_token tokens[1024];
    int n_prompt = llama_tokenize(vocab, prompt, (int32_t)strlen(prompt),
                                  tokens, 1024, false, false);
    if (n_prompt < 0) die("tokenize failed");
    printf("prompt_tokens");
    for (int i = 0; i < n_prompt; i++) printf(" %d", tokens[i]);
    printf("\n");

    struct llama_batch batch = llama_batch_get_one(tokens, n_prompt);
    if (llama_decode(ctx, batch) != 0) die("prompt decode failed");
    print_top(ctx, vocab, "prompt", -1);

    struct llama_sampler *smpl = llama_sampler_chain_init(
        llama_sampler_chain_default_params());
    llama_sampler_chain_add(smpl, llama_sampler_init_greedy());

    int out_tokens[64];
    int n_gen = 0;
    for (int i = 0; i < n_new; i++) {
        print_top(ctx, vocab, "step", i);
        llama_token id = llama_sampler_sample(smpl, ctx, -1);
        llama_sampler_accept(smpl, id);
        out_tokens[n_gen++] = id;
        fflush(stdout);
        if (llama_vocab_is_eog(vocab, id)) break;
        struct llama_batch one = llama_batch_get_one(&id, 1);
        if (llama_decode(ctx, one) != 0) die("decode step failed");
    }
    printf("generated_tokens");
    for (int i = 0; i < n_gen; i++) printf(" %d", out_tokens[i]);
    printf("\n");

    llama_sampler_free(smpl);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
