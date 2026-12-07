//! `jotnar-agent-rs`: the Rust CLI shell for the Jotnar agent.

mod agent_loop;
mod audio;
mod backend;
mod calc;
mod data;
mod doctor;
mod media;
mod parity;
#[cfg(feature = "llama")]
mod llama_backend;
mod memory;
mod prompts;
mod repl;
mod runner;
mod tasks;
mod tools;

use std::env;

use serde_json::Value;

use crate::agent_loop::{run_agent, AgentConfig};
use crate::backend::{Backend, EchoBackend};

fn usage() {
    println!("jotnar-agent-rs <command>");
    println!("  doctor [--json] [--model PATH]  backend/model/audio report");
    println!("  tools [--json]                  tool names or schemas");
    println!("  tool NAME [JSON]                call a tool");
    println!("  run --goal TEXT [options]       agent loop");
    println!("  repl [--tools LIST]             tool + agent REPL");
    println!("  bench --gguf PATH [--tokens N]  measure decode tok/s (llama)");
    println!("  parity                          deterministic 16-task tool check");
    println!("  tasks --gguf PATH [--only NAME] LLM-driven 16-task suite (llama)");
    println!("  version                         print version");
    println!();
    println!("Backends: echo (no model) or llama (GGUF). For llama:");
    println!("  --backend llama --gguf PATH [--ctx N]");
    println!("Build with --features cuda or --features rocm to enable it.");
}

fn flag(args: &[String], name: &str) -> Option<String> {
    args.iter().position(|a| a == name)
        .and_then(|i| args.get(i + 1)).cloned()
}

fn has(args: &[String], name: &str) -> bool {
    args.iter().any(|a| a == name)
}

fn tool_list(args: &[String]) -> Vec<String> {
    let raw = flag(args, "--tools").unwrap_or_else(||
        tools::TOOL_NAMES.join(","));
    raw.split(',').map(str::trim).filter(|s| !s.is_empty())
        .map(str::to_string).collect()
}

fn make_backend(name: &str, gguf: Option<&str>, tools: &[String], n_ctx: u32)
    -> Result<Box<dyn Backend>, String> {
    match name {
        "echo" => Ok(Box::new(EchoBackend::new(tools))),
        "llama" => {
            #[cfg(feature = "llama")]
            {
                let path = gguf.ok_or(
                    "--gguf PATH or JOTNAR_GGUF is required for the llama backend")?;
                let gpu = if cfg!(any(feature = "cuda", feature = "rocm")) {
                    999
                } else {
                    0
                };
                Ok(Box::new(crate::llama_backend::LlamaBackend::new(
                    path, n_ctx, gpu)?))
            }
            #[cfg(not(feature = "llama"))]
            {
                let _ = (gguf, n_ctx);
                Err("built without the llama feature; rebuild with --features cuda or --features rocm".into())
            }
        }
        other => Err(format!("unknown backend {other:?}")),
    }
}

fn cmd_doctor(args: &[String]) -> i32 {
    let json_out = has(args, "--json");
    let model = flag(args, "--model");
    let rep = doctor::report(model.as_deref());
    if json_out {
        println!("{}", serde_json::to_string_pretty(&rep).unwrap());
    } else {
        doctor::render(&rep);
    }
    0
}

fn cmd_tool(args: &[String]) -> i32 {
    let name = match args.first() {
        Some(n) => n.as_str(),
        None => {
            eprintln!("usage: tool NAME [JSON]");
            return 2;
        }
    };
    let body = if args.len() > 1 { args[1..].join(" ") } else { "{}".into() };
    let a: Value = match serde_json::from_str(&body) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("bad JSON: {e}");
            return 2;
        }
    };
    println!("{}", serde_json::to_string_pretty(&tools::call(name, &a)).unwrap());
    0
}

fn cmd_run(args: &[String]) -> i32 {
    let goal = match flag(args, "--goal") {
        Some(g) => g,
        None => {
            eprintln!("usage: run --goal TEXT [options]");
            return 2;
        }
    };
    let backend_name = flag(args, "--backend").unwrap_or_else(|| "echo".into());
    let tools = tool_list(args);
    let gguf = flag(args, "--gguf").or_else(|| env::var("JOTNAR_GGUF").ok());
    let n_ctx: u32 = flag(args, "--ctx").and_then(|v| v.parse().ok())
        .unwrap_or(4096);
    let mut backend = match make_backend(&backend_name, gguf.as_deref(),
                                         &tools, n_ctx) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("{e}");
            return 2;
        }
    };
    let mut cfg = AgentConfig {
        goal,
        tools: tools.clone(),
        ..Default::default()
    };
    if let Some(v) = flag(args, "--rounds") {
        cfg.rounds = v.parse().unwrap_or(cfg.rounds);
    }
    if let Some(v) = flag(args, "--cycles") {
        cfg.cycles = v.parse().unwrap_or(cfg.cycles);
    }
    if let Some(v) = flag(args, "--max-tool-calls") {
        cfg.max_tool_calls = v.parse().unwrap_or(cfg.max_tool_calls);
    }
    if let Some(v) = flag(args, "--max-total-tokens") {
        cfg.max_total_tokens = v.parse().unwrap_or(cfg.max_total_tokens);
    }
    if let Some(v) = flag(args, "--max-seconds") {
        cfg.max_seconds = v.parse().unwrap_or(cfg.max_seconds);
    }
    cfg.workspace = flag(args, "--workspace");
    cfg.memory = flag(args, "--memory");
    cfg.archive = flag(args, "--archive");
    if let Some(v) = flag(args, "--compact-every") {
        cfg.compact_every = v.parse().unwrap_or(cfg.compact_every);
    }
    if let Some(v) = flag(args, "--compact-batch") {
        cfg.compact_batch = v.parse().unwrap_or(cfg.compact_batch);
    }
    if let Some(v) = flag(args, "--max-level") {
        cfg.max_level = v.parse().unwrap_or(cfg.max_level);
    }
    cfg.prune = has(args, "--prune");
    if let Some(v) = flag(args, "--prune-every") {
        cfg.prune_every = v.parse().unwrap_or(cfg.prune_every);
    }
    cfg.no_archive = has(args, "--no-archive");
    if let Some(v) = flag(args, "--archive-max-mb") {
        cfg.archive_max_mb = v.parse().unwrap_or(cfg.archive_max_mb);
    }
    cfg.metrics = flag(args, "--metrics");
    cfg.continue_if_empty = has(args, "--continue-if-empty");

    let mut log = |s: &str| println!("{s}");
    match run_agent(&mut *backend, &cfg, &mut log) {
        Ok(res) => {
            println!("\n[summary] {}", if res.summary.is_empty() {
                res.reason.clone()
            } else {
                res.summary.clone()
            });
            println!("[stopped] {}", res.reason);
            println!("memory: {}", res.memory);
            println!("workspace: {}", res.workspace);
            println!("tokens ~{}  tool calls {}", res.tokens, res.tool_calls);
            0
        }
        Err(e) => {
            eprintln!("[error] {e}");
            1
        }
    }
}

#[cfg(feature = "llama")]
fn cmd_bench(args: &[String]) -> i32 {
    use std::time::Instant;

    let name = flag(args, "--backend").unwrap_or_else(|| "llama".into());
    if name != "llama" {
        eprintln!("bench only supports --backend llama (got {name})");
        return 2;
    }
    let gguf = match flag(args, "--gguf").or_else(|| env::var("JOTNAR_GGUF").ok()) {
        Some(p) => p,
        None => {
            eprintln!("bench needs --gguf PATH or JOTNAR_GGUF");
            return 2;
        }
    };
    let n_ctx: u32 = flag(args, "--ctx").and_then(|v| v.parse().ok())
        .unwrap_or(4096);
    let tokens: usize = flag(args, "--tokens").and_then(|v| v.parse().ok())
        .unwrap_or(128);
    let prompt = flag(args, "--prompt").unwrap_or_else(||
        "The capital of France is".to_string());
    let min_tok_s: f64 = flag(args, "--min-tok-s").and_then(|v| v.parse().ok())
        .unwrap_or(0.0);

    let gpu = if cfg!(any(feature = "cuda", feature = "rocm")) { 999 } else { 0 };
    let t0 = Instant::now();
    let mut backend = match crate::llama_backend::LlamaBackend::new(
        &gguf, n_ctx, gpu)
    {
        Ok(b) => b,
        Err(e) => {
            eprintln!("{e}");
            return 2;
        }
    };
    let load_s = t0.elapsed().as_secs_f64();
    println!("model     {gguf}");
    println!("load      {load_s:.2} s  (ctx {n_ctx}, gpu layers {gpu})");

    let b = match backend.bench(&prompt, tokens) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("bench failed: {e}");
            return 1;
        }
    };
    println!("prompt    {} tokens in {:.2} s  ({:.1} tok/s)",
             b.prompt_tokens, b.prompt_s, b.prompt_tok_s());
    println!("decode    {} tokens in {:.2} s  ({:.1} tok/s)",
             b.generated, b.decode_s, b.decode_tok_s());
    if min_tok_s > 0.0 {
        if b.decode_tok_s() < min_tok_s {
            eprintln!("FAIL: {:.1} tok/s < {:.1} tok/s", b.decode_tok_s(), min_tok_s);
            return 1;
        }
        println!("PASS      {:.1} tok/s >= {:.1} tok/s",
                 b.decode_tok_s(), min_tok_s);
    }
    0
}

#[cfg(not(feature = "llama"))]
fn cmd_bench(_args: &[String]) -> i32 {
    eprintln!("bench needs the llama feature (build with --features cuda or rocm)");
    2
}

fn cmd_tasks(args: &[String]) -> i32 {
    let backend_name = flag(args, "--backend").unwrap_or_else(|| "llama".into());
    let gguf = flag(args, "--gguf").or_else(|| env::var("JOTNAR_GGUF").ok());
    let n_ctx: u32 = flag(args, "--ctx").and_then(|v| v.parse().ok())
        .unwrap_or(4096);
    let tools_all: Vec<String> = tools::TOOL_NAMES.iter()
        .map(|s| s.to_string()).collect();
    let mut backend = match make_backend(&backend_name, gguf.as_deref(),
                                         &tools_all, n_ctx) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("{e}");
            return 2;
        }
    };
    let only = flag(args, "--only");
    let out = flag(args, "--out");
    tasks::run(&mut *backend, only.as_deref(), out.as_deref())
}

fn cmd_repl(args: &[String]) -> i32 {
    let backend_name = flag(args, "--backend").unwrap_or_else(|| "echo".into());
    let tools = tool_list(args);
    let gguf = flag(args, "--gguf").or_else(|| env::var("JOTNAR_GGUF").ok());
    let n_ctx: u32 = flag(args, "--ctx").and_then(|v| v.parse().ok())
        .unwrap_or(4096);
    let mut backend = match make_backend(&backend_name, gguf.as_deref(),
                                         &tools, n_ctx) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("{e}");
            return 2;
        }
    };
    repl::run(&mut *backend, &tools)
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let code = match args.first().map(String::as_str) {
        None | Some("help") | Some("-h") | Some("--help") => {
            usage();
            0
        }
        Some("version") | Some("--version") => {
            println!("jotnar-agent-rs {}", env!("CARGO_PKG_VERSION"));
            0
        }
        Some("doctor") => cmd_doctor(&args[1..]),
        Some("tools") => {
            if args.get(1).map(String::as_str) == Some("--json") {
                println!("{}", serde_json::to_string_pretty(&tools::specs()).unwrap());
            } else {
                println!("{}", tools::TOOL_NAMES.join(", "));
            }
            0
        }
        Some("tool") => cmd_tool(&args[1..]),
        Some("bench") => cmd_bench(&args[1..]),
        Some("parity") => parity::run(),
        Some("tasks") => cmd_tasks(&args[1..]),
        Some("run") => cmd_run(&args[1..]),
        Some("repl") => cmd_repl(&args[1..]),
        Some(other) => {
            eprintln!("unknown command {other}");
            usage();
            2
        }
    };
    std::process::exit(code);
}
