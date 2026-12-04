//! `jotnar-agent-rs`: the Rust CLI shell for the Jotnar agent.
//!
//! This slice deliberately covers the easy conversions: doctor, the pure
//! tools, and a tool REPL. The LLM inference backend (and the full agent loop)
//! is the next slice; until then the v10 Python `jotnar-agent` remains the
//! model front end.

mod calc;
mod doctor;
mod repl;
mod tools;

use std::env;

use serde_json::Value;

fn usage() {
    println!("jotnar-agent-rs <command>");
    println!("  doctor [--json] [--model PATH]  backend/model/audio report");
    println!("  tools [--json]                  tool names or schemas");
    println!("  tool NAME [JSON]                call a tool");
    println!("  repl                            tool REPL");
    println!("  version                         print version");
    println!();
    println!("Inference (`run`) is the next slice; the v10 Python agent is the");
    println!("model front end until the Rust backend lands.");
}

fn cmd_doctor(args: &[String]) -> i32 {
    let mut json_out = false;
    let mut model: Option<String> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--json" => json_out = true,
            "--model" => {
                i += 1;
                model = args.get(i).cloned();
            }
            "--strict" => {}
            other => {
                eprintln!("unknown doctor option {other}");
                return 2;
            }
        }
        i += 1;
    }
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
        Some("repl") => repl::run(),
        Some(other) => {
            eprintln!("unknown command {other}");
            usage();
            2
        }
    };
    std::process::exit(code);
}
