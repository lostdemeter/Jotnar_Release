//! llama.cpp GGUF inference backend (`--features llama`).

use std::num::NonZeroU32;
use std::time::Instant;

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

/// Steady-state throughput for one prompt.
pub struct Bench {
    pub prompt_tokens: usize,
    pub prompt_s: f64,
    pub generated: usize,
    pub decode_s: f64,
}

impl Bench {
    pub fn prompt_tok_s(&self) -> f64 {
        if self.prompt_s > 0.0 {
            self.prompt_tokens as f64 / self.prompt_s
        } else {
            0.0
        }
    }

    pub fn decode_tok_s(&self) -> f64 {
        if self.decode_s > 0.0 {
            self.generated as f64 / self.decode_s
        } else {
            0.0
        }
    }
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

    /// Measure prompt eval and decode throughput.
    ///
    /// Decode keeps sampling for exactly `n` steps (EOG is not treated as a
    /// stop) so the number reflects steady-state token generation. Sampling
    /// cost is included, which is the realistic per-token cost.
    pub fn bench(&mut self, prompt: &str, n: usize) -> Result<Bench, String> {
        let n = n.max(1);
        let mut ctx = self.model
            .new_context(&self.backend, LlamaContextParams::default()
                .with_n_ctx(NonZeroU32::new(self.n_ctx))
                .with_n_batch(self.n_ctx))
            .map_err(|e| format!("context: {e}"))?;

        let mut tokens = self.model.vocab()
            .tokenize(prompt.as_bytes(), true, true);
        let budget = self.n_ctx as usize;
        if tokens.len() + n + 8 > budget {
            let keep = budget.saturating_sub(n + 8).max(1);
            tokens.truncate(keep);
        }
        let prompt_tokens = tokens.len();

        let mut batch = LlamaBatch::new(budget, 1);
        batch.add_sequence(&tokens, 0, false)
            .map_err(|e| format!("batch: {e}"))?;
        let t0 = Instant::now();
        ctx.decode(&mut batch).map_err(|e| format!("decode: {e}"))?;
        let prompt_s = t0.elapsed().as_secs_f64();

        let mut sampler = LlamaSampler::greedy();
        let mut token = sampler.sample(&ctx, -1);
        let mut n_cur = prompt_tokens as i32;
        let t1 = Instant::now();
        for _ in 0..n {
            batch.clear();
            batch.add(token, n_cur, &[0], true)
                .map_err(|e| format!("batch add: {e}"))?;
            ctx.decode(&mut batch).map_err(|e| format!("decode: {e}"))?;
            token = sampler.sample(&ctx, -1);
            n_cur += 1;
        }
        let decode_s = t1.elapsed().as_secs_f64();

        Ok(Bench { prompt_tokens, prompt_s, generated: n, decode_s })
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
