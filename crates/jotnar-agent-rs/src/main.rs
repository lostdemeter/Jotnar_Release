//! `jotnar-agent-rs`: the Rust CLI shell for the Jotnar agent.

mod agent_loop;
mod backend;
mod calc;
mod doctor;
mod memory;
mod prompts;
mod repl;
mod tools;

use std::env;

use serde_json::Value;

use crate::agent_loop::{run_agent, AgentConfig};
use crate::backend::EchoBackend;

fn usage() {
    println!("jotnar-agent-rs <command>");
    println!("  doctor [--json] [--model PATH]  backend/model/audio report");
    println!("  tools [--json]                  tool names or schemas");
    println!("  tool NAME [JSON]                call a tool");
    println!("  run --goal TEXT [options]       agent loop (echo backend)");
    println!("  repl [--tools LIST]             tool + agent REPL");
    println!("  version                         print version");
    println!();
    println!("Inference backends: `echo` only in this slice. The llama.cpp");
    println!("backend and the v10 Python oracle are the next step.");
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
    if backend_name != "echo" {
        eprintln!("only the `echo` backend exists in this slice; got {backend_name}");
        return 2;
    }
    let tools = tool_list(args);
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

    let mut backend = EchoBackend::new(&tools);
    let mut log = |s: &str| println!("{s}");
    match run_agent(&mut backend, &cfg, &mut log) {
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

fn cmd_repl(args: &[String]) -> i32 {
    let backend_name = flag(args, "--backend").unwrap_or_else(|| "echo".into());
    if backend_name != "echo" {
        eprintln!("only the `echo` backend exists in this slice; got {backend_name}");
        return 2;
    }
    let tools = tool_list(args);
    let mut backend = EchoBackend::new(&tools);
    repl::run(&mut backend, &tools)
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
