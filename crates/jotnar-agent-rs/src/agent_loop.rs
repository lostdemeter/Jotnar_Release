//! Plan → execute → verify → reflect loop for the Rust agent.

use std::env;
use std::fs::OpenOptions;
use std::io::Write;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use serde_json::{json, Value};

use crate::backend::Backend;
use crate::memory::MemoryStore;
use crate::prompts::{self, Decision};
use crate::tools;

#[derive(Clone)]
pub struct AgentConfig {
    pub goal: String,
    pub tools: Vec<String>,
    pub rounds: usize,
    pub cycles: usize,
    pub max_tool_calls: usize,
    pub max_total_tokens: usize,
    pub max_seconds: f64,
    pub memory_chars: usize,
    pub history_chars: usize,
    pub workspace: Option<String>,
    pub memory: Option<String>,
    pub archive: Option<String>,
    pub compact_every: usize,
    pub compact_batch: usize,
    pub max_level: usize,
    pub prune: bool,
    pub prune_every: usize,
    pub no_archive: bool,
    pub archive_max_mb: f64,
    pub metrics: Option<String>,
    pub continue_if_empty: bool,
}

impl Default for AgentConfig {
    fn default() -> Self {
        AgentConfig {
            goal: String::new(),
            tools: tools::TOOL_NAMES.iter().map(|s| s.to_string()).collect(),
            rounds: 5,
            cycles: 1,
            max_tool_calls: 5,
            max_total_tokens: 20_000,
            max_seconds: 300.0,
            memory_chars: 1500,
            history_chars: 2000,
            workspace: None,
            memory: None,
            archive: None,
            compact_every: 6,
            compact_batch: 4,
            max_level: 3,
            prune: false,
            prune_every: 24,
            no_archive: false,
            archive_max_mb: 8.0,
            metrics: None,
            continue_if_empty: false,
        }
    }
}

pub struct AgentResult {
    pub goal: String,
    pub summary: String,
    pub reason: String,
    pub tokens: usize,
    pub tool_calls: usize,
    pub memory: String,
    pub workspace: String,
}

fn est_tokens(s: &str) -> usize { s.len() / 4 + 1 }

fn push_history(history: &mut String, s: &str, max_chars: usize) {
    history.push_str(s);
    let n = history.chars().count();
    if n > max_chars {
        *history = history.chars().skip(n - max_chars).collect();
    }
}

fn then_parts(goal: &str) -> Vec<String> {
    let lower = goal.to_lowercase();
    if let Some(pos) = lower.find(" then ") {
        let a = goal[..pos].trim();
        let b = goal[pos + 6..].trim();
        if !a.is_empty() && !b.is_empty() {
            return vec![a.to_string(), b.to_string()];
        }
    }
    vec![goal.trim().to_string()]
}

fn tool_failed(v: &Value) -> bool {
    v.get("ok").and_then(Value::as_bool) == Some(false)
        || v.get("error").is_some()
        || v.get("syntax_error").and_then(Value::as_bool) == Some(true)
}

fn detail(v: &Value) -> String {
    for k in ["hint", "error", "detail"] {
        if let Some(s) = v.get(k).and_then(Value::as_str) {
            if !s.is_empty() { return s.to_string(); }
        }
    }
    "tool failed".into()
}

pub fn run_agent(backend: &mut dyn Backend, cfg: &AgentConfig,
                 log: &mut dyn FnMut(&str)) -> Result<AgentResult, String> {
    if cfg.goal.trim().is_empty() {
        return Err("goal is empty".into());
    }
    let specs_all = tools::specs();
    let specs: Vec<Value> = specs_all.as_array().cloned().unwrap_or_default()
        .into_iter().filter(|s| {
            s.get("name").and_then(Value::as_str)
                .map(|n| cfg.tools.iter().any(|t| t == n)).unwrap_or(false)
        }).collect();
    if specs.is_empty() {
        return Err("no valid tools".into());
    }
    let specs = json!(specs);

    let nanos = SystemTime::now().duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos()).unwrap_or(0);
    let stamp = format!("{}_{nanos}", tools::now_utc().replace(':', "-"));
    let mem_path = cfg.memory.clone().map(std::path::PathBuf::from)
        .unwrap_or_else(|| tools::state_home().join("memory")
            .join(format!("rust_run_{stamp}.jsonl")));
    let archive = cfg.archive.clone().map(std::path::PathBuf::from);
    let mut store = MemoryStore::new(mem_path.clone(), &cfg.goal, archive);

    let ws = cfg.workspace.clone().map(std::path::PathBuf::from)
        .unwrap_or_else(|| tools::state_home().join("workspace")
            .join(format!("rust_run_{stamp}")));
    std::fs::create_dir_all(&ws).map_err(|e| e.to_string())?;
    env::set_var("JOTNAR_WORKSPACE", &ws);
    log(&format!("[memory] {}", mem_path.display()));
    log(&format!("[workspace] {}", ws.display()));

    let mut total = 0usize; // approximate tokens
    let mut calls = 0usize;
    let t0 = Instant::now();
    let mut goal = cfg.goal.clone();
    let mut reason = format!("cycle cap ({})", cfg.cycles);
    let mut summary = String::new();
    let mut last_artifact: Option<String> = None;

    for cyc in 1..=cfg.cycles {
        if total >= cfg.max_total_tokens {
            reason = format!("token cap ({})", cfg.max_total_tokens);
            break;
        }
        if t0.elapsed().as_secs_f64() >= cfg.max_seconds {
            reason = format!("time cap ({:.0}s)", cfg.max_seconds);
            break;
        }
        let brief = store.brief(cfg.memory_chars, 12);
        let mut history = String::new();
        log(&format!("\n{}", "#".repeat(70)));
        log(&format!("[cycle {cyc}/{}] goal: {goal}", cfg.cycles));

        let plan_p = prompts::plan_prompt(&goal, &specs, &brief, cyc,
                                          cfg.cycles, last_artifact.as_deref());
        let ptext = backend.generate(&plan_p, 256);
        total += est_tokens(&plan_p) + est_tokens(&ptext);
        let mut todo = match prompts::parse_plan(&ptext) {
            Ok(t) => { log(&format!("[plan] {}", json!(t))); t }
            Err(e) => {
                log(&format!("[plan fallback] {e}; using the goal as one step"));
                vec![goal.clone()]
            }
        };
        let parts = then_parts(&goal);
        if parts.len() > 1 && todo.len() < parts.len() {
            for extra in parts.iter().skip(todo.len()) {
                if !extra.is_empty() { todo.push(extra.clone()); }
            }
            log(&format!("[plan split] added {} 'then' clause(s)",
                         parts.len() - 1));
        }
        if let Some(hint) = prompts::goal_verify_hint(&goal) {
            let mut replaced = false;
            for item in todo.iter_mut() {
                let l = item.to_lowercase();
                if l.contains("verify") || l.contains("check that") {
                    if !replaced {
                        log(&format!("[plan verify] concrete: {hint}"));
                        *item = hint.clone();
                        replaced = true;
                    }
                }
            }
            if !replaced {
                log(&format!("[plan verify] appended: {hint}"));
                todo.push(hint);
            }
        }

        let mut cycle_reason = format!("round cap ({})", cfg.rounds);
        let mut cycle_calls = 0usize;
        for r in 1..=cfg.rounds {
            if todo.is_empty() {
                cycle_reason = "todo empty (done)".into();
                break;
            }
            if total >= cfg.max_total_tokens {
                cycle_reason = format!("token cap ({})", cfg.max_total_tokens);
                break;
            }
            if t0.elapsed().as_secs_f64() >= cfg.max_seconds {
                cycle_reason = format!("time cap ({:.0}s)", cfg.max_seconds);
                break;
            }
            let current = todo[0].clone();

            if let Some(check) = prompts::auto_verify_check(
                &current, last_artifact.as_deref())
            {
                let res = tools::call("verify", &check);
                log(&format!("[auto-verify] {} -> {}", check, res));
                push_history(&mut history, &format!(
                    "\n[round {r}] auto-verify -> {res}\n"), cfg.history_chars);
                if res.get("ok").and_then(Value::as_bool) == Some(true) {
                    todo.remove(0);
                    log("(auto-verified)");
                    continue;
                }
                todo[0] = format!("Fix the failed verification: {}",
                                  detail(&res));
                log("(auto-verification failed; repair queued)");
                continue;
            }

            let planner_p = prompts::planner_prompt(
                &goal, &todo, &current, &history, &specs, &brief,
                last_artifact.as_deref());
            let ptext = backend.generate(&planner_p, 512);
            total += est_tokens(&planner_p) + est_tokens(&ptext);
            let dec = match prompts::parse_decision(&ptext, &cfg.tools) {
                Ok(d) => d,
                Err(e) => {
                    log(&format!("\n[planner raw] {ptext:?}"));
                    cycle_reason = format!("protocol error: {e}");
                    break;
                }
            };
            log(&format!("\n{}", "=".repeat(70)));
            log(&format!("[agent {r}/{}] current: {current}", cfg.rounds));
            log(&format!("planner: {dec:?}"));
            log(&"-".repeat(70));

            match dec {
                Decision::Done { reason: why } => {
                    todo.remove(0);
                    log(&format!("(skipped: {why})"));
                }
                Decision::Verify { checks, .. } => {
                    let mut results = Vec::new();
                    for chk in &checks {
                        let res = tools::call("verify", chk);
                        log(&format!("verify {chk} -> {res}"));
                        results.push(res);
                    }
                    let all_ok = results.iter().all(|x| {
                        x.get("ok").and_then(Value::as_bool) == Some(true)
                    });
                    push_history(&mut history, &format!(
                        "\n[round {r}] verify -> {}\n", json!(results)),
                        cfg.history_chars);
                    if all_ok {
                        todo.remove(0);
                        log("(verified)");
                    } else {
                        let fail = results.iter().find(|x| {
                            x.get("ok").and_then(Value::as_bool) != Some(true)
                        }).cloned().unwrap_or_else(|| json!({}));
                        todo[0] = format!("Fix the failed verification: {}",
                                          detail(&fail));
                        log("(verification failed; repair queued)");
                    }
                }
                Decision::Tool { name, args, .. } => {
                    calls += 1;
                    cycle_calls += 1;
                    if cycle_calls > cfg.max_tool_calls {
                        cycle_reason = format!("tool cap ({}/cycle)",
                                               cfg.max_tool_calls);
                        break;
                    }
                    let res = tools::call(&name, &args);
                    if let Some(p) = res.get("path").and_then(Value::as_str) {
                        last_artifact = Some(p.to_string());
                    }
                    log(&format!("tool {name}({args}) -> {res}"));
                    push_history(&mut history, &format!(
                        "\n[round {r}] subgoal: {current}\ntool {name} {args} -> {res}\n"),
                        cfg.history_chars);
                    if tool_failed(&res) {
                        todo[0] = format!("Fix the tool error: {}", detail(&res));
                        log("(tool failed; repair queued)");
                    } else {
                        todo.remove(0);
                    }
                }
                Decision::Next { instruction, .. } => {
                    log(&format!("instruction: {instruction}"));
                    let actor_p = prompts::actor_prompt(&goal, &instruction,
                                                        &history);
                    let out = backend.generate(&actor_p, 96);
                    total += est_tokens(&actor_p) + est_tokens(&out);
                    push_history(&mut history, &format!(
                        "\n[round {r}] subgoal: {current}\ninstruction: {instruction}\noutput: {out}\n"),
                        cfg.history_chars);
                    log(&format!("output: {out}"));
                    todo.remove(0);
                }
            }
        }

        if total >= cfg.max_total_tokens {
            reason = format!("token cap ({})", cfg.max_total_tokens);
            break;
        }
        if t0.elapsed().as_secs_f64() >= cfg.max_seconds {
            reason = format!("time cap ({:.0}s)", cfg.max_seconds);
            break;
        }
        let cycle_p = prompts::cycle_prompt(&goal, &history, &brief, cyc,
                                            cfg.cycles);
        let stext = backend.generate(&cycle_p, 512);
        total += est_tokens(&cycle_p) + est_tokens(&stext);
        let summ = match prompts::parse_cycle_summary(&stext) {
            Ok(s) => s,
            Err(e) => {
                log(&format!("\n[cycle summary parse error] {e}: {stext:?}"));
                store.append("cycle_raw", &stext, None, 0);
                reason = format!("summary parse error: {e}");
                break;
            }
        };
        store.append("cycle_summary", &summ.summary, Some(json!({
            "summary": summ.summary.clone(),
            "completed": summ.completed.clone(),
            "learned": summ.learned.clone(),
            "open": summ.open.clone(),
            "next": summ.next.clone(),
        })), 0);
        summary = summ.summary.clone();
        log(&format!("\n{}", prompts::format_summary(&summ)));
        log(&format!("[memory] wrote cycle {cyc} summary"));

        // hierarchical compaction
        loop {
            let batch_size = cfg.compact_batch.min(cfg.compact_every);
            let item = store.next_compaction(cfg.compact_every, batch_size,
                                             cfg.max_level);
            let (src, tgt, batch) = match item {
                Some(x) => x,
                None => break,
            };
            if total >= cfg.max_total_tokens
                || t0.elapsed().as_secs_f64() >= cfg.max_seconds
            {
                log("[memory compact] skipped (cap)");
                break;
            }
            let cp = prompts::compact_prompt(&batch);
            let ctext = backend.generate(&cp, 320);
            total += est_tokens(&cp) + est_tokens(&ctext);
            let cs = prompts::parse_compact_summary(&ctext)
                .unwrap_or_else(|e| {
                    log(&format!("[memory compact] parse fallback: {e}"));
                    prompts::CompactSummary {
                        summary: batch.iter().map(|r| {
                            r.get("text").and_then(Value::as_str)
                                .unwrap_or("").to_string()
                        }).collect::<Vec<_>>().join(" | ")
                            .chars().take(600).collect(),
                        facts: Vec::new(), open: Vec::new(),
                        next: String::new(),
                    }
                });
            let covers: Vec<Value> = batch.iter().map(|r| {
                r.get("id").cloned().unwrap_or(json!(0))
            }).collect();
            store.append("epoch_summary", &cs.summary, Some(json!({
                "source_level": src, "target_level": tgt,
                "covers": covers, "facts": cs.facts, "open": cs.open,
                "next": cs.next, "count": batch.len(),
            })), tgt);
            let tag = if src == tgt { " (root)" } else { "" };
            log(&format!("[memory compact] L{src} x{} -> L{tgt}{tag}: {}",
                         batch.len(),
                         cs.summary.chars().take(160).collect::<String>()));
        }

        if cfg.prune && store.load().len() >= cfg.prune_every {
            let (dropped, kept) = store.prune(!cfg.no_archive);
            if dropped > 0 {
                log(&format!("[memory prune] {dropped} covered records -> \
                              archive, {kept} active"));
            }
        }
        if cfg.prune && !cfg.no_archive && cfg.archive_max_mb > 0.0 {
            if let Some(rot) = store.rotate_archive(
                (cfg.archive_max_mb * 1024.0 * 1024.0) as u64)
            {
                log(&format!("[memory rotate] archive -> {}",
                             rot.display()));
            }
        }

        if let Some(path) = &cfg.metrics {
            let st = store.stats();
            let mut row = st.as_object().cloned().unwrap_or_default();
            row.insert("cycle".into(), json!(cyc));
            row.insert("goal".into(), json!(goal.clone()));
            row.insert("total_tokens".into(), json!(total));
            row.insert("elapsed_s".into(),
                       json!((t0.elapsed().as_secs_f64() * 100.0).round()
                             / 100.0));
            if let Some(parent) = std::path::Path::new(path).parent() {
                std::fs::create_dir_all(parent).ok();
            }
            if let Ok(mut f) = OpenOptions::new().create(true).append(true)
                .open(path)
            {
                let _ = writeln!(f, "{}", json!(row));
            }
            log(&format!("[metrics] {}", json!(row)));
        }

        if cycle_reason.starts_with("token cap")
            || cycle_reason.starts_with("time cap")
            || cycle_reason.starts_with("tool cap")
            || cycle_reason.starts_with("protocol error")
        {
            reason = cycle_reason;
            break;
        }
        if summ.next.is_empty() {
            if cfg.continue_if_empty && cyc < cfg.cycles {
                goal = format!("Continue the original goal: {}. Take the \
                                next concrete step.", cfg.goal);
                log("[continue] summary had no next; continuing from the \
                     original goal");
                continue;
            }
            reason = "no next goal".into();
            break;
        }
        goal = summ.next;
    }

    log(&format!("\n[agent stopped: {reason}]"));
    Ok(AgentResult {
        goal: cfg.goal.clone(), summary, reason, tokens: total,
        tool_calls: calls, memory: mem_path.to_string_lossy().to_string(),
        workspace: ws.to_string_lossy().to_string(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::ScriptedBackend;
    use std::fs;
    use std::path::PathBuf;

    fn tmp_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH)
            .unwrap().as_nanos();
        let p = std::env::temp_dir().join(format!(
            "jotnar-loop-{tag}-{}-{nanos}", std::process::id()));
        fs::create_dir_all(&p).unwrap();
        p
    }

    #[test]
    fn repairs_tool_error_then_succeeds() {
        let dir = tmp_dir("repair");
        let cfg = AgentConfig {
            goal: "compute".into(),
            tools: vec!["calc".into()],
            workspace: Some(dir.join("ws").to_string_lossy().to_string()),
            memory: Some(dir.join("mem.jsonl").to_string_lossy().to_string()),
            rounds: 3,
            ..Default::default()
        };
        let mut b = ScriptedBackend::new(
            vec!["compute"],
            vec![
                json!({"action":"tool","tool":{"name":"calc",
                    "arguments":{"expression":""}}}),
                json!({"action":"tool","tool":{"name":"calc",
                    "arguments":{"expression":"2+2"}}}),
            ]);
        let mut logs = Vec::new();
        let res = run_agent(&mut b, &cfg, &mut |s| logs.push(s.to_string()))
            .unwrap();
        assert_eq!(res.tool_calls, 2);
        assert_eq!(res.reason, "no next goal");
        assert!(logs.iter().any(|l| l.contains("repair queued")));
    }

    #[test]
    fn runs_verify_decision() {
        let dir = tmp_dir("verify");
        let ws = dir.join("ws");
        fs::create_dir_all(&ws).unwrap();
        fs::write(ws.join("notes.txt"), "mean: 6\n").unwrap();
        let cfg = AgentConfig {
            goal: "check".into(),
            tools: vec!["verify".into()],
            workspace: Some(ws.to_string_lossy().to_string()),
            memory: Some(dir.join("mem.jsonl").to_string_lossy().to_string()),
            rounds: 2,
            ..Default::default()
        };
        let mut b = ScriptedBackend::new(
            vec!["check notes"],
            vec![json!({"action":"verify","checks":[
                {"check":"text","path":"notes.txt","contains":"mean: 6"}]})]);
        let res = run_agent(&mut b, &cfg, &mut |_| {}).unwrap();
        assert_eq!(res.reason, "no next goal");
        assert_eq!(res.summary, "scripted summary");
    }
}
