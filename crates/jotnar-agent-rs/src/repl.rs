//! Tool + agent REPL for the Rust shell.

use std::io::{self, Write};

use serde_json::{json, Value};

use crate::agent_loop::{run_agent, AgentConfig};
use crate::backend::Backend;
use crate::{doctor, tools};

const HELP: &str = "commands:
  /help                 this help
  /quit                 exit
  /doctor               backend/model/audio report
  /backend              active inference backend
  /tools                tool schemas
  /tool NAME JSON       call a tool
  /calc EXPR            arithmetic
  /now                  UTC time
  /echo TEXT            echo
  /say TEXT             text -> WAV (piper-rs)
  /transcribe PATH      WAV -> text (whisper.cpp)
  /audio                audio sinks/sources
  /workspace            workspace root
  /memory               session memory path
  /reset                clear workspace/memory for the next turn
plain text              run one agent cycle (backend: echo)
";

pub fn run(backend: &mut dyn Backend, tool_names: &[String]) -> i32 {
    let mut cfg = AgentConfig {
        goal: String::new(),
        tools: tool_names.to_vec(),
        ..Default::default()
    };
    let stamp = tools::now_utc();
    cfg.memory = Some(tools::state_home().join("memory")
        .join(format!("rust_repl_{stamp}.jsonl"))
        .to_string_lossy().to_string());

    println!("jotnar-agent-rs repl (backend: {})", backend.name());
    println!("/help for commands");
    loop {
        print!("agent-rs> ");
        io::stdout().flush().ok();
        let mut line = String::new();
        if io::stdin().read_line(&mut line).unwrap_or(0) == 0 {
            break;
        }
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        if !line.starts_with('/') {
            cfg.goal = line.to_string();
            let mut log = |s: &str| println!("{s}");
            match run_agent(backend, &cfg, &mut log) {
                Ok(res) => println!("\n[summary] {}", if res.summary.is_empty() {
                    res.reason
                } else {
                    res.summary
                }),
                Err(e) => println!("[error] {e}"),
            }
            continue;
        }
        let body = &line[1..];
        let (cmd, rest) = match body.split_once(' ') {
            Some((c, r)) => (c, r.trim()),
            None => (body, ""),
        };
        match cmd.to_lowercase().as_str() {
            "quit" | "exit" => break,
            "help" => println!("{HELP}"),
            "doctor" => {
                let rep = doctor::report(None);
                doctor::render(&rep);
            }
            "backend" => println!("{}", backend.name()),
            "tools" => {
                println!("{}", serde_json::to_string_pretty(&tools::specs())
                    .unwrap_or_default());
            }
            "tool" => {
                let (name, arg_text) = match rest.split_once(' ') {
                    Some((n, a)) => (n.trim(), a.trim()),
                    None => (rest, ""),
                };
                if name.is_empty() {
                    println!("usage: /tool NAME JSON");
                    continue;
                }
                let args: Value = if arg_text.is_empty() {
                    json!({})
                } else {
                    match serde_json::from_str(arg_text) {
                        Ok(v) => v,
                        Err(e) => {
                            println!("bad JSON: {e}");
                            continue;
                        }
                    }
                };
                println!("{}", serde_json::to_string_pretty(
                    &tools::call(name, &args)).unwrap_or_default());
            }
            "calc" => {
                let args = json!({"expression": rest});
                println!("{}", serde_json::to_string_pretty(
                    &tools::call("calc", &args)).unwrap_or_default());
            }
            "now" => {
                println!("{}", serde_json::to_string_pretty(
                    &tools::call("now", &json!({}))).unwrap_or_default());
            }
            "echo" => {
                println!("{}", serde_json::to_string_pretty(
                    &tools::call("echo", &json!({"text": rest})))
                    .unwrap_or_default());
            }
            "say" => {
                println!("{}", serde_json::to_string_pretty(
                    &tools::call("say", &json!({"text": rest})))
                    .unwrap_or_default());
            }
            "transcribe" => {
                println!("{}", serde_json::to_string_pretty(
                    &tools::call("transcribe", &json!({"path": rest})))
                    .unwrap_or_default());
            }
            "audio" => {
                println!("{}", serde_json::to_string_pretty(
                    &tools::call("audio_devices", &json!({})))
                    .unwrap_or_default());
            }
            "workspace" => {
                println!("{}", tools::workspace_root().to_string_lossy());
            }
            "memory" => {
                println!("{}", cfg.memory.clone().unwrap_or_else(||
                    "(per-run)".into()));
            }
            "reset" => {
                cfg.workspace = None;
                cfg.memory = None;
                println!("reset");
            }
            other => println!("unknown command: {other}; /help"),
        }
    }
    0
}
