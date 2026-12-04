//! Inference backends for the Rust agent loop.
//!
//! `EchoBackend` is deterministic and needs no model: it plans one goal,
//! detects arithmetic for `calc`, and writes a canned reflection. It exists so
//! the loop/tools/memory can be tested before the llama.cpp backend lands.
//! `ScriptedBackend` is for unit tests.

use std::collections::VecDeque;

use serde_json::{json, Value};

use crate::calc;

pub trait Backend {
    fn name(&self) -> &str;
    fn generate(&mut self, prompt: &str, max_tokens: usize) -> String;
}

fn line_after<'a>(prompt: &'a str, label: &str) -> Option<&'a str> {
    prompt.lines().find_map(|l| {
        l.strip_prefix(label).map(str::trim)
    })
}

fn check_expr(s: &str) -> Option<String> {
    let t = s.trim().trim_end_matches('.').trim();
    if t.is_empty() || !t.chars().any(|c| "+-*/%".contains(c)) {
        return None;
    }
    if calc::eval(t).is_ok() { Some(t.to_string()) } else { None }
}

fn expr_in(text: &str) -> Option<String> {
    let mut cur = String::new();
    for c in text.chars() {
        if c.is_ascii_digit() || "+-*/%.() ".contains(c) {
            cur.push(c);
        } else {
            if let Some(e) = check_expr(&cur) { return Some(e); }
            cur.clear();
        }
    }
    check_expr(&cur)
}

fn split_then(goal: &str) -> Vec<String> {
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

pub struct EchoBackend {
    pub tools: Vec<String>,
}

impl EchoBackend {
    pub fn new(tools: &[String]) -> Self {
        EchoBackend { tools: tools.to_vec() }
    }
}

impl Backend for EchoBackend {
    fn name(&self) -> &str { "echo" }

    fn generate(&mut self, prompt: &str, _max_tokens: usize) -> String {
        if prompt.contains("Decompose this cycle's portion") {
            let goal = line_after(prompt, "GOAL:").unwrap_or("");
            return json!({"todo": split_then(goal)}).to_string();
        }
        if prompt.contains("CURRENT SUBGOAL:") {
            let current = line_after(prompt, "CURRENT SUBGOAL:").unwrap_or("");
            if self.tools.iter().any(|t| t == "calc") {
                if let Some(e) = expr_in(current) {
                    return json!({"action": "tool",
                        "tool": {"name": "calc",
                                 "arguments": {"expression": e}}}).to_string();
                }
            }
            return json!({"action": "next",
                          "instruction": current}).to_string();
        }
        if prompt.contains("reflective memory writer") {
            let goal = line_after(prompt, "GOAL:").unwrap_or("");
            return json!({
                "summary": format!("echo backend completed: {goal}"),
                "completed": [format!("handled: {goal}")],
                "learned": [], "open": [], "next": ""
            }).to_string();
        }
        if prompt.contains("compacting agent memory") {
            return json!({"summary": "echo compacted records",
                          "facts": [], "open": [], "next": ""}).to_string();
        }
        let instruction = line_after(prompt, "INSTRUCTION:").unwrap_or("");
        format!("echo: {instruction}")
    }
}

pub struct ScriptedBackend {
    pub plan: Vec<String>,
    pub decisions: VecDeque<Value>,
    pub summary: Value,
    pub compact: Value,
    pub actor: String,
}

impl ScriptedBackend {
    pub fn new(plan: Vec<&str>, decisions: Vec<Value>) -> Self {
        ScriptedBackend {
            plan: plan.into_iter().map(str::to_string).collect(),
            decisions: decisions.into(),
            summary: json!({"summary": "scripted summary", "completed": [],
                            "learned": [], "open": [], "next": ""}),
            compact: json!({"summary": "scripted compact", "facts": [],
                            "open": [], "next": ""}),
            actor: "scripted actor".into(),
        }
    }
}

impl Backend for ScriptedBackend {
    fn name(&self) -> &str { "scripted" }

    fn generate(&mut self, prompt: &str, _max_tokens: usize) -> String {
        if prompt.contains("Decompose this cycle's portion") {
            json!({"todo": self.plan}).to_string()
        } else if prompt.contains("CURRENT SUBGOAL:") {
            self.decisions.pop_front()
                .unwrap_or_else(|| json!({"action": "done",
                                          "reason": "script end"}))
                .to_string()
        } else if prompt.contains("reflective memory writer") {
            self.summary.to_string()
        } else if prompt.contains("compacting agent memory") {
            self.compact.to_string()
        } else {
            self.actor.clone()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn echo_finds_arithmetic() {
        let tools = vec!["calc".to_string()];
        let mut b = EchoBackend::new(&tools);
        let plan = b.generate("GOAL: Use calc to compute 2+2.\n\
                               Decompose this cycle's portion", 96);
        assert_eq!(plan, r#"{"todo":["Use calc to compute 2+2."]}"#);
        let d = b.generate("GOAL: Use calc to compute 2+2.\n\
                            CURRENT SUBGOAL: compute 2+2", 96);
        let v: Value = serde_json::from_str(&d).unwrap();
        assert_eq!(v["action"], json!("tool"));
        assert_eq!(v["tool"]["name"], json!("calc"));
        assert_eq!(v["tool"]["arguments"]["expression"], json!("2+2"));
    }

    #[test]
    fn scripted_pops_decisions() {
        let mut b = ScriptedBackend::new(
            vec!["a"],
            vec![json!({"action": "done", "reason": "ok"})]);
        assert!(b.generate("Decompose this cycle's portion", 1).contains("a"));
        assert!(b.generate("CURRENT SUBGOAL: a", 1).contains("done"));
        assert!(b.generate("CURRENT SUBGOAL: a", 1).contains("script end"));
    }
}
