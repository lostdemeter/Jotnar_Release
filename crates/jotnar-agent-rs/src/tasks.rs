//! LLM-driven 16-task parity suite.
//!
//! Runs the same goals as the v9 `agent_tasks.py` through the Rust agent loop
//! and llama backend, with the two Python code tasks replaced by Jotnar/
//! template equivalents. Checks mirror v9: exit, protocol errors, PNG count,
//! keywords, files, verify usage, and remembered facts.

use std::path::{Path, PathBuf};

use serde_json::{json, Value};

use crate::agent_loop::{run_agent, AgentConfig};
use crate::backend::Backend;
use crate::tools;

struct Task {
    name: &'static str,
    goal: &'static str,
    tools: &'static [&'static str],
    rounds: usize,
    png: usize,
    keywords: &'static [&'static str],
    files: &'static [&'static str],
    verify_kind: Option<&'static str>,
    memory_contains: Option<&'static str>,
    max_tokens: usize,
}

const TASKS: &[Task] = &[
    Task { name: "plot_explain",
        goal: "Use the plot tool to create a line plot of y = x**2 for x from 0 to 10 with 11 points. Then explain what the plot shows in one sentence.",
        tools: &["plot", "calc"], rounds: 3, png: 1,
        keywords: &["parab", "quadratic", "x**2", "x^2"], files: &[],
        verify_kind: None, memory_contains: None, max_tokens: 4000 },
    Task { name: "plot_edges",
        goal: "Use the plot tool to create a line plot of y = x**2 for x from 0 to 10 with 11 points. Then use the image tool to apply an edge filter to that plot. Then explain what the edge image shows in one sentence.",
        tools: &["plot", "image", "calc"], rounds: 4, png: 2,
        keywords: &["edge", "boundar", "outline"], files: &[],
        verify_kind: None, memory_contains: None, max_tokens: 4000 },
    Task { name: "plot_gray_info",
        goal: "Use the plot tool to plot y = sin(x) for x from 0 to 6.28 with 100 points. Then use the image tool to convert it to grayscale. Then report the image width and height.",
        tools: &["plot", "image"], rounds: 4, png: 2,
        keywords: &["840", "540", "width", "height"], files: &[],
        verify_kind: None, memory_contains: None, max_tokens: 4000 },
    Task { name: "plot_verify",
        goal: "Use the plot tool to create a line plot of y = x**2 for x from 0 to 10 with 11 points. Then use the verify tool to check that the plot image is 840 pixels wide and 540 pixels high.",
        tools: &["plot", "verify"], rounds: 3, png: 1,
        keywords: &["840", "540", "verify"], files: &[],
        verify_kind: Some("image"), memory_contains: None, max_tokens: 4000 },
    Task { name: "calc_explain",
        goal: "Use the calc tool to compute (17*3+5)**2. Then explain the result in one sentence.",
        tools: &["calc"], rounds: 3, png: 0,
        keywords: &["3136"], files: &[],
        verify_kind: None, memory_contains: None, max_tokens: 4000 },
    Task { name: "remember_recall",
        goal: "Use remember to store the fact 'The sky is blue'. Then use recall to retrieve it and state the fact.",
        tools: &["remember", "recall"], rounds: 3, png: 0,
        keywords: &["sky is blue"], files: &[],
        verify_kind: None, memory_contains: Some("sky is blue"), max_tokens: 4000 },
    Task { name: "workspace_notes",
        goal: "Use workspace_write with path notes.txt and lines ['alpha','beta','gamma']. Then use workspace_read with path notes.txt. Then verify notes.txt contains 'beta'.",
        tools: &["workspace_write", "workspace_read", "verify"], rounds: 4, png: 0,
        keywords: &["beta", "ok"], files: &["notes.txt"],
        verify_kind: Some("text"), memory_contains: None, max_tokens: 4000 },
    Task { name: "workspace_python",
        goal: "Use workspace_write with path hello.asm and lines ['IN A','IN B','OUT = IADD(A, B)']. Then use workspace_run with file hello.asm and payload {\"A\":{\"kind\":\"I64\",\"shape\":[1],\"data\":[2]},\"B\":{\"kind\":\"I64\",\"shape\":[1],\"data\":[2]}} and outputs [\"OUT\"]. Then state the output in one sentence.",
        tools: &["workspace_write", "workspace_run"], rounds: 3, png: 0,
        keywords: &["4"], files: &["hello.asm"],
        verify_kind: None, memory_contains: None, max_tokens: 4000 },
    Task { name: "workspace_script",
        goal: "Use workspace_write with path data.csv and lines ['x,y','0,0','1,1','2,4','3,9','4,16']. Then use template_run with name csv_mean and args {\"path\":\"data.csv\",\"column\":\"y\",\"out\":\"summary.txt\"}. Then verify summary.txt contains 'mean: 6'.",
        tools: &["workspace_write", "template_run", "verify"], rounds: 4, png: 0,
        keywords: &["mean: 6", "ok"], files: &["data.csv", "summary.txt"],
        verify_kind: Some("text"), memory_contains: None, max_tokens: 6000 },
    Task { name: "csv_stats",
        goal: "Use workspace_write with path data.csv and lines ['x,y','0,0','1,1','2,4','3,9','4,16']. Then use csv_stats with path data.csv, column y, out summary.txt. Then verify summary.txt contains 'mean: 6'.",
        tools: &["workspace_write", "csv_stats", "verify"], rounds: 4, png: 0,
        keywords: &["mean: 6", "ok"], files: &["data.csv", "summary.txt"],
        verify_kind: Some("text"), memory_contains: None, max_tokens: 4000 },
    Task { name: "template_csv_mean",
        goal: "Use workspace_write with path data.csv and lines ['x,y','0,0','1,1','2,4','3,9','4,16']. Then use template_run with name csv_mean and args {\"path\":\"data.csv\",\"column\":\"y\",\"out\":\"summary.txt\"}. Then verify summary.txt contains 'mean: 6'.",
        tools: &["workspace_write", "template_run", "verify"], rounds: 4, png: 0,
        keywords: &["mean: 6", "ok"], files: &["data.csv", "summary.txt"],
        verify_kind: Some("text"), memory_contains: None, max_tokens: 4000 },
    Task { name: "template_csv_plot",
        goal: "Use workspace_write with path data.csv and lines ['x,y','0,0','1,1','2,4','3,9','4,16']. Then use template_run with name csv_plot and args {\"path\":\"data.csv\",\"x\":\"x\",\"y\":\"y\",\"out\":\"plots/csv_plot.png\",\"title\":\"y vs x\"}. Then verify plots/csv_plot.png is 840 pixels wide and 540 pixels high.",
        tools: &["workspace_write", "template_run", "verify"], rounds: 4, png: 1,
        keywords: &["840", "540", "ok"], files: &["data.csv", "plots/csv_plot.png"],
        verify_kind: Some("image"), memory_contains: None, max_tokens: 4000 },
    Task { name: "template_csv_filter",
        goal: "Use workspace_write with path data.csv and lines ['x,y','0,0','1,1','2,4','3,9','4,16']. Then use template_run with name csv_filter and args {\"path\":\"data.csv\",\"column\":\"y\",\"op\":\">\",\"value\":4,\"out\":\"filtered.csv\"}. Then verify filtered.csv contains '4,16'.",
        tools: &["workspace_write", "template_run", "verify"], rounds: 4, png: 0,
        keywords: &["4,16", "ok"], files: &["data.csv", "filtered.csv"],
        verify_kind: Some("text"), memory_contains: None, max_tokens: 4000 },
    Task { name: "template_json_count",
        goal: "Use workspace_write with path data.json and text '[10, 20, 30]'. Then use template_run with name json_summary and args {\"path\":\"data.json\",\"out\":\"count.txt\"}. Then verify count.txt contains 'count: 3'.",
        tools: &["workspace_write", "template_run", "verify"], rounds: 4, png: 0,
        keywords: &["count: 3", "ok"], files: &["data.json", "count.txt"],
        verify_kind: Some("text"), memory_contains: None, max_tokens: 4000 },
    Task { name: "template_text_upper",
        goal: "Use workspace_write with path input.txt and text 'hello world'. Then use template_run with name text_upper and args {\"path\":\"input.txt\",\"out\":\"output.txt\"}. Then verify output.txt contains 'HELLO WORLD'.",
        tools: &["workspace_write", "template_run", "verify"], rounds: 4, png: 0,
        keywords: &["HELLO WORLD", "ok"], files: &["input.txt", "output.txt"],
        verify_kind: Some("text"), memory_contains: None, max_tokens: 4000 },
    Task { name: "template_sum_numbers",
        goal: "Use workspace_write with path numbers.txt and lines ['1','2','3','4','5']. Then use template_run with name sum_numbers and args {\"path\":\"numbers.txt\",\"out\":\"sum.txt\"}. Then verify sum.txt contains 'sum: 15'.",
        tools: &["workspace_write", "template_run", "verify"], rounds: 4, png: 0,
        keywords: &["sum: 15", "ok"], files: &["numbers.txt", "sum.txt"],
        verify_kind: Some("text"), memory_contains: None, max_tokens: 4000 },
];

fn count_pngs(dir: &Path) -> usize {
    std::fs::read_dir(dir).map(|rd| rd.flatten().filter(|e| {
        e.path().extension().map(|x| x.eq_ignore_ascii_case("png"))
            .unwrap_or(false)
    }).count()).unwrap_or(0)
}

fn check_verify(log: &str, kind: &str) -> bool {
    log.contains(&format!("\"check\":\"{kind}\""))
        || log.contains(&format!("\"check\": \"{kind}\""))
}

struct Result {
    name: String,
    passed: bool,
    pngs: usize,
    checks: Vec<(String, bool)>,
    wall_s: f64,
    log_tail: String,
}

fn run_task(backend: &mut dyn Backend, base: &Path, t: &Task) -> Result {
    let dir = base.join(t.name);
    let _ = std::fs::remove_dir_all(&dir);
    let ws = dir.join("workspace");
    let plots = ws.join("plots");
    let _ = std::fs::create_dir_all(&plots);
    std::env::set_var("JOTNAR_WORKSPACE", &ws);
    std::env::set_var("QWEN_WORKSPACE", &ws);
    std::env::set_var("JOTNAR_PLOT_DIR", &plots);
    std::env::set_var("QWEN_PLOT_DIR", &plots);

    let memory = dir.join("memory.jsonl");
    let cfg = AgentConfig {
        goal: t.goal.to_string(),
        tools: t.tools.iter().map(|s| s.to_string()).collect(),
        rounds: t.rounds,
        cycles: 1,
        max_tool_calls: 6,
        max_total_tokens: t.max_tokens,
        max_seconds: 300.0,
        memory: Some(memory.to_string_lossy().to_string()),
        workspace: Some(ws.to_string_lossy().to_string()),
        compact_every: 100,
        prune: false,
        ..Default::default()
    };

    let t0 = std::time::Instant::now();
    let mut log = String::new();
    let res = run_agent(backend, &cfg, &mut |s| {
        log.push_str(s);
        log.push('\n');
    });
    let wall_s = t0.elapsed().as_secs_f64();
    let out_path = dir.join("out.txt");
    let _ = std::fs::write(&out_path, &log);

    let low = log.to_lowercase();
    let mut checks = Vec::new();
    checks.push(("exit".into(), res.is_ok()));
    checks.push(("no_protocol_error".into(), !low.contains("protocol error")));
    let pngs = count_pngs(&plots);
    checks.push(("png_count".into(), pngs >= t.png));
    if !t.keywords.is_empty() {
        checks.push(("keyword".into(),
            t.keywords.iter().any(|k| low.contains(&k.to_lowercase()))));
    }
    for f in t.files {
        checks.push((format!("file:{f}"),
            ws.join(f).exists()));
    }
    if let Some(kind) = t.verify_kind {
        checks.push(("verify_used".into(), check_verify(&log, kind)));
    }
    if let Some(needle) = t.memory_contains {
        let text = std::fs::read_to_string(&memory).unwrap_or_default()
            .to_lowercase();
        checks.push(("memory".into(), text.contains(&needle.to_lowercase())));
    }
    let passed = checks.iter().all(|(_, ok)| *ok);
    let tail_start = log.char_indices().rev().nth(1200)
        .map(|(i, _)| i).unwrap_or(0);
    Result { name: t.name.to_string(), passed, pngs, checks, wall_s,
             log_tail: log[tail_start..].to_string() }
}

pub fn run(backend: &mut dyn Backend, only: Option<&str>, out_dir: Option<&str>)
    -> i32 {
    let base = out_dir.map(PathBuf::from).unwrap_or_else(||
        tools::state_home().join("tasks"));
    if std::fs::create_dir_all(&base).is_err() {
        eprintln!("cannot create {}", base.display());
        return 2;
    }
    let mut results = Vec::new();
    for t in TASKS {
        if let Some(name) = only {
            if name != t.name { continue; }
        }
        eprintln!("== {} ==", t.name);
        let r = run_task(backend, &base, t);
        results.push(r);
    }
    let total = results.len();
    let passed = results.iter().filter(|r| r.passed).count();

    println!("| task | pass | pngs | checks | wall s |");
    println!("|---|---|---:|---|---:|");
    for r in &results {
        let checks = r.checks.iter().map(|(k, ok)| format!(
            "{k}={}", if *ok { "ok" } else { "FAIL" })).collect::<Vec<_>>()
            .join(", ");
        println!("| {} | {} | {} | {} | {:.1} |", r.name,
                 if r.passed { "PASS" } else { "FAIL" },
                 r.pngs, checks, r.wall_s);
    }
    let rows: Vec<Value> = results.iter().map(|r| json!({
        "name": r.name, "passed": r.passed, "pngs": r.pngs,
        "checks": r.checks.iter().map(|(k, v)| (k.clone(), json!(v)))
            .collect::<serde_json::Map<_, _>>(),
        "wall_s": r.wall_s,
    })).collect();
    let res_path = base.join("results.json");
    let _ = std::fs::write(&res_path,
        serde_json::to_string_pretty(&rows).unwrap_or_default());
    println!("\n{passed}/{total} passed; wrote {}", res_path.display());
    for r in results.iter().filter(|r| !r.passed) {
        println!("\n--- {} tail ---\n{}", r.name, r.log_tail);
    }
    if passed == total { 0 } else { 1 }
}
