//! llama.cpp GGUF inference backend (`--features llama`).

use std::num::NonZeroU32;

use llama_cpp_2::context::params::LlamaContextParams;
use llama_cpp_2::llama_backend::LlamaBackend as LlamaCpp;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::params::LlamaModelParams;
use llama_cpp_2::model::LlamaModel;
use llama_cpp_2::sampling::LlamaSampler;
use serde_json::json;

use crate::backend::Backend;

pub struct LlamaBackend {
    backend: LlamaCpp,
    model: LlamaModel,
    n_ctx: u32,
}

impl LlamaBackend {
    pub fn new(path: &str, n_ctx: u32, n_gpu_layers: u32)
        -> Result<Self, String> {
        let mut backend = LlamaCpp::init()
            .map_err(|e| format!("llama backend init: {e}"))?;
        backend.void_logs();
        let params = LlamaModelParams::default()
            .with_n_gpu_layers(n_gpu_layers);
        let model = LlamaModel::load_from_file(&backend, path, &params)
            .map_err(|e| format!("load {path}: {e}"))?;
        Ok(LlamaBackend { backend, model, n_ctx })
    }

    fn try_generate(&mut self, prompt: &str, max_tokens: usize)
        -> Result<String, String> {
        let mut ctx = self.model
            .new_context(&self.backend, LlamaContextParams::default()
                .with_n_ctx(NonZeroU32::new(self.n_ctx))
                .with_n_batch(self.n_ctx))
            .map_err(|e| format!("context: {e}"))?;

        let mut tokens = self.model.vocab()
            .tokenize(prompt.as_bytes(), true, true);
        let budget = self.n_ctx as usize;
        let want = max_tokens.max(1);
        if tokens.len() + want + 8 > budget {
            let keep = budget.saturating_sub(want + 8).max(1);
            tokens.truncate(keep);
        }

        let mut batch = LlamaBatch::new(budget, 1);
        batch.add_sequence(&tokens, 0, false)
            .map_err(|e| format!("batch: {e}"))?;
        ctx.decode(&mut batch).map_err(|e| format!("decode: {e}"))?;

        let mut sampler = LlamaSampler::greedy();
        let mut out: Vec<u8> = Vec::new();
        let mut n_cur = tokens.len() as i32;
        for _ in 0..want {
            let token = sampler.sample(&ctx, -1);
            if self.model.vocab().is_eog(token) {
                break;
            }
            out.extend_from_slice(
                &self.model.vocab().token_to_piece(token, false, None));
            batch.clear();
            batch.add(token, n_cur, &[0], true)
                .map_err(|e| format!("batch add: {e}"))?;
            ctx.decode(&mut batch).map_err(|e| format!("decode: {e}"))?;
            n_cur += 1;
        }
        Ok(String::from_utf8_lossy(&out).to_string())
    }
}

impl Backend for LlamaBackend {
    fn name(&self) -> &str { "llama" }

    fn generate(&mut self, prompt: &str, max_tokens: usize) -> String {
        match self.try_generate(prompt, max_tokens) {
            Ok(s) => s,
            Err(e) => json!({"error": e}).to_string(),
        }
    }
}
