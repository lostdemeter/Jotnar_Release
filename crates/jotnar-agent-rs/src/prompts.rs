//! Prompts, JSON extraction, and parsers for the Rust agent loop.

use regex::Regex;
use serde_json::{json, Value};

#[derive(Debug, Clone)]
pub enum Decision {
    Tool { name: String, args: Value, reason: String },
    Next { instruction: String, reason: String },
    Verify { checks: Vec<Value>, reason: String },
    Done { reason: String },
}

#[derive(Debug, Clone, Default)]
pub struct CycleSummary {
    pub summary: String,
    pub completed: Vec<String>,
    pub learned: Vec<String>,
    pub open: Vec<String>,
    pub next: String,
}

#[derive(Debug, Clone, Default)]
pub struct CompactSummary {
    pub summary: String,
    pub facts: Vec<String>,
    pub open: Vec<String>,
    pub next: String,
}

fn memory_block(brief: &str) -> String {
    if brief.is_empty() { "(empty)".into() } else { brief.into() }
}

pub fn plan_prompt(goal: &str, specs: &Value, brief: &str, cycle: usize,
                   cycles: usize, last_artifact: Option<&str>) -> String {
    let specs = serde_json::to_string_pretty(specs).unwrap_or_default();
    let last = last_artifact.unwrap_or("(none)");
    format!(
"You are the planner in a bounded agent cycle.
GOAL: {goal}

This is cycle {cycle} of {cycles}. Do only this cycle's portion of the goal;
leave later parts for later cycles.

LAST ARTIFACT (use as input_path, or \"last\"): {last}

MEMORY FROM EARLIER CYCLES (compact):
{brief}

Decompose this cycle's portion into 1-5 concrete subgoals, in order. Each
subgoal must be exactly one action: either a single tool call or one short
instruction. Use a tool only if it is in AVAILABLE TOOLS.

Rules:
- Use 1 subgoal for a single action; use more only for distinct parts or a
  \"then\" clause. Do not duplicate the same action.
- Use `lines` arrays for multi-line tool arguments.
- `workspace_run` executes Jotnar listings (.asm) with a JSON payload, not
  Python. For multi-line tool arguments, pass `lines` arrays.
- A computation subgoal should name the tool; a reporting subgoal should say
  to explain or present the result.
- To plot a function, use ONE plot subgoal with expr and x_min/x_max/steps
  (or x/y arrays). Do not plan separate x-array, calc, or numpy steps.
- The last subgoal should present or explain the final answer.

Example (plot):
GOAL: Plot y = x**2 for x from 0 to 10 with 11 points, then explain it.
{{\"todo\": [\"Use plot with expr 'x**2', x_min 0, x_max 10, steps 11\", \"Explain the plot in one sentence\"]}}

Example:
GOAL: Explain how a rainbow forms, then summarize it.
{{\"todo\": [\"Explain how a rainbow forms\", \"Summarize it in one sentence\"]}}

AVAILABLE TOOLS:
{specs}

Reply with EXACTLY ONE JSON object and nothing else:
{{\"todo\": [\"subgoal 1\", \"subgoal 2\"]}}

No prose, no markdown fences. Respond now with the JSON object.
",
        goal = goal, cycle = cycle, cycles = cycles, last = last,
        brief = memory_block(brief), specs = specs)
}

pub fn planner_prompt(goal: &str, todo: &[String], current: &str,
                      history: &str, specs: &Value, brief: &str,
                      last_artifact: Option<&str>) -> String {
    let specs = serde_json::to_string_pretty(specs).unwrap_or_default();
    let todo = serde_json::to_string_pretty(&json!(todo)).unwrap_or_default();
    let last = last_artifact.unwrap_or("(none)");
    format!(
"You are the planner in a bounded agent cycle.
GOAL: {goal}

LAST ARTIFACT (use as input_path, or \"last\"): {last}

MEMORY FROM EARLIER CYCLES (compact):
{brief}

TODO (remaining, in order):
{todo}

CURRENT SUBGOAL: {current}

TRANSCRIPT:
{history}

AVAILABLE TOOLS:
{specs}

Choose ONE action for the CURRENT SUBGOAL. Reply with EXACTLY ONE JSON object:
{{
  \"action\": \"next\" | \"tool\" | \"verify\" | \"done\",
  \"instruction\": \"required when action=next\",
  \"tool\": {{\"name\": \"...\", \"arguments\": {{...}}}},
  \"checks\": [{{\"check\": \"file\", \"path\": \"...\", \"min_bytes\": 1}}],
  \"reason\": \"short\"
}}

Rules:
- action=next: the executor performs the instruction.
- action=tool: run one tool; arguments must match input_schema.
- action=verify: run verification checks (file/image/json/text/value).
- action=done: the current subgoal is already satisfied; skip it.
- Do not repeat an instruction that is already in the transcript.
- If the CURRENT SUBGOAL asks to explain, describe, present, or write, use
  action=next, not a tool.
- If the needed tool result is already in the TRANSCRIPT, do not call the tool
  again; use action=next and refer to the result.
- Use remember when a fact or decision must survive into the next cycle.
- Use workspace_run for Jotnar listings; use template_run/csv_stats/plot/image for data and media; verify checkable artifacts.
- One JSON object only. No prose, no markdown fences.

TOOL TIPS:
- For multi-line file contents, pass a `lines` array.
- If a tool result has ok=false, fix the error; do not repeat the same call.
- Use verify check=text for content, check=image for dimensions, and
  check=file for existence.
- For a plot, call plot with expr/x_min/x_max/steps directly; never build the
  x array with calc or numpy.
- For an image op, omit input_path (it uses the last plot) or pass \"last\".
- workspace_run runs Jotnar listings (.asm), not Python; write the listing with
  workspace_write first, then pass its file and a JSON payload.
- For CSV data, prefer csv_stats or template_run over ad-hoc code.

VERIFY EXAMPLE:
If CURRENT SUBGOAL is \"verify summary.txt contains 'mean: 6'\":
{{\"action\": \"verify\", \"checks\": [{{\"check\": \"text\",
  \"path\": \"summary.txt\", \"contains\": \"mean: 6\"}}]}}

Respond now with the JSON object.
",
        goal = goal, last = last, brief = memory_block(brief), todo = todo,
        current = current, history = history, specs = specs)
}

pub fn actor_prompt(goal: &str, instruction: &str, context: &str) -> String {
    format!(
"You are the executor in a bounded agent cycle.
GOAL: {goal}

CONTEXT (recent actions and tool results):
{context}

INSTRUCTION: {instruction}

Answer directly and concisely. Do not say \"Understood\" or \"I will\", do not
repeat the instruction, and do not use chat role labels such as \"assistant\".
")
}

pub fn cycle_prompt(goal: &str, transcript: &str, brief: &str, cycle: usize,
                    cycles: usize) -> String {
    format!(
"You are the reflective memory writer at the end of an agent cycle.
GOAL: {goal}

This is cycle {cycle} of {cycles}.

MEMORY FROM EARLIER CYCLES (compact):
{brief}

CYCLE TRANSCRIPT:
{transcript}

Write exactly ONE JSON object and nothing else:
{{
  \"summary\": \"one short paragraph on what this cycle did\",
  \"completed\": [\"concrete completed items\"],
  \"learned\": [\"facts or decisions worth keeping\"],
  \"open\": [\"unfinished questions or risks\"],
  \"next\": \"one concrete next goal, or an empty string\"
}}

If {cycle} < {cycles}, set \"next\" to the concrete next goal. If the goal is
complete, set \"next\" to an empty string.

Keep it concrete and short. Do not invent results. No prose, no fences.
Respond now with the JSON object.
",
        goal = goal, cycle = cycle, cycles = cycles,
        brief = memory_block(brief), transcript = transcript)
}

pub fn compact_prompt(records: &[Value]) -> String {
    let lines: Vec<String> = records.iter().map(|r| {
        format!("[{}] ({}) {}", r.get("id").unwrap_or(&json!(0)),
                r.get("kind").and_then(Value::as_str).unwrap_or("?"),
                r.get("text").and_then(Value::as_str).unwrap_or(""))
    }).collect();
    format!(
"You are compacting agent memory.
Summarize the following records into one durable note. Preserve concrete
decisions, facts, open questions, and any next goal. Do not invent results.

RECORDS:
{joined}

Reply with exactly ONE JSON object and nothing else:
{{
  \"summary\": \"compact paragraph\",
  \"facts\": [\"durable facts\"],
  \"open\": [\"unfinished questions\"],
  \"next\": \"one next goal, or an empty string\"
}}

Keep it under 120 words. No prose, no markdown fences.
Respond now with the JSON object.
",
        joined = lines.join("\n"))
}

pub fn extract_json(text: &str) -> Result<Value, String> {
    let bytes = text.as_bytes();
    let mut start: Option<usize> = None;
    let mut depth: i32 = 0;
    let mut in_str = false;
    let mut esc = false;
    for (i, &b) in bytes.iter().enumerate() {
        if in_str {
            if esc {
                esc = false;
            } else if b == b'\\' {
                esc = true;
            } else if b == b'"' {
                in_str = false;
            }
            continue;
        }
        match b {
            b'"' => in_str = true,
            b'{' => {
                if depth == 0 {
                    start = Some(i);
                }
                depth += 1;
            }
            b'}' => {
                depth -= 1;
                if depth == 0 {
                    if let Some(s) = start.take() {
                        if let Ok(v) = serde_json::from_str(&text[s..=i]) {
                            return Ok(v);
                        }
                    }
                }
            }
            _ => {}
        }
    }
    Err("no valid JSON object found".into())
}

/// Derive a concrete verify subgoal from the goal text, so a planner that
/// drops the final "then verify" clause still gets checked.
pub fn goal_verify_hint(goal: &str) -> Option<String> {
    if let Ok(re) = Regex::new(
        r#"(?i)verify\s+(.+?)\s+contains\s+['"](.+?)['"]"#)
    {
        if let Some(c) = re.captures(goal) {
            return Some(format!("Verify {} contains '{}'", &c[1], &c[2]));
        }
    }
    if let Ok(re) = Regex::new(
        r"(?i)(?:verify|check)\s+(?:that\s+)?(.+?)\s+is\s+(\d+)\s*pixels?\s+wide\s+and\s+(\d+)\s*pixels?\s+high")
    {
        if let Some(c) = re.captures(goal) {
            return Some(format!(
                "Verify {} is {} pixels wide and {} pixels high",
                &c[1], &c[2], &c[3]));
        }
    }
    None
}

pub fn parse_plan(text: &str) -> Result<Vec<String>, String> {
    let obj = extract_json(text)?;
    let todo = obj.get("todo").and_then(Value::as_array)
        .ok_or("plan needs a todo list of strings")?;
    let out: Vec<String> = todo.iter().filter_map(Value::as_str)
        .map(str::trim).filter(|s| !s.is_empty())
        .map(str::to_string).collect();
    if out.is_empty() { Err("empty plan".into()) } else { Ok(out) }
}

pub fn parse_decision(text: &str, tool_names: &[String])
    -> Result<Decision, String> {
    let obj = extract_json(text)?;
    let reason = obj.get("reason").and_then(Value::as_str)
        .unwrap_or("").to_string();
    let action = obj.get("action").and_then(Value::as_str)
        .ok_or("missing action")?;
    if tool_names.iter().any(|n| n == action) {
        let mut args = obj.get("arguments").cloned();
        if args.is_none() {
            args = obj.get("tool").and_then(|t| t.get("arguments")).cloned();
        }
        return Ok(Decision::Tool {
            name: action.to_string(),
            args: args.unwrap_or_else(|| json!({})),
            reason,
        });
    }
    match action {
        "verify" => {
            let checks = obj.get("checks").and_then(Value::as_array)
                .ok_or("action=verify needs a checks list")?;
            if checks.is_empty() || !checks.iter().all(Value::is_object) {
                return Err("action=verify needs a non-empty checks list".into());
            }
            Ok(Decision::Verify { checks: checks.clone(), reason })
        }
        "next" => {
            let instruction = obj.get("instruction").and_then(Value::as_str)
                .unwrap_or("").trim();
            if instruction.is_empty() {
                if reason.trim().is_empty() {
                    return Err("action=next needs a non-empty instruction".into());
                }
                return Ok(Decision::Done { reason });
            }
            Ok(Decision::Next { instruction: instruction.to_string(), reason })
        }
        "tool" => {
            let tool = obj.get("tool").and_then(Value::as_object)
                .ok_or("action=tool needs a tool object")?;
            let name = tool.get("name").and_then(Value::as_str)
                .ok_or("tool.name missing")?;
            if !tool_names.iter().any(|n| n == name) {
                return Err(format!("unknown tool {name:?}"));
            }
            let args = tool.get("arguments").cloned().unwrap_or_else(|| json!({}));
            if !args.is_object() {
                return Err("tool.arguments must be an object".into());
            }
            Ok(Decision::Tool { name: name.to_string(), args, reason })
        }
        "done" => Ok(Decision::Done { reason }),
        other => Err(format!("bad action {other:?}")),
    }
}

fn as_list(v: Option<&Value>) -> Vec<String> {
    match v {
        Some(Value::Array(a)) => a.iter().map(|x| {
            x.as_str().map(str::to_string).unwrap_or_else(|| x.to_string())
        }).map(|s| s.trim().to_string()).filter(|s| !s.is_empty())
            .collect(),
        Some(Value::String(s)) if !s.trim().is_empty() => {
            vec![s.trim().to_string()]
        }
        _ => Vec::new(),
    }
}

pub fn parse_cycle_summary(text: &str) -> Result<CycleSummary, String> {
    let obj = extract_json(text)?;
    Ok(CycleSummary {
        summary: obj.get("summary").and_then(Value::as_str)
            .unwrap_or("").trim().to_string(),
        completed: as_list(obj.get("completed")),
        learned: as_list(obj.get("learned")),
        open: as_list(obj.get("open")),
        next: obj.get("next").and_then(Value::as_str)
            .unwrap_or("").trim().to_string(),
    })
}

pub fn parse_compact_summary(text: &str) -> Result<CompactSummary, String> {
    let obj = extract_json(text)?;
    Ok(CompactSummary {
        summary: obj.get("summary").and_then(Value::as_str)
            .unwrap_or("").trim().to_string(),
        facts: as_list(obj.get("facts")),
        open: as_list(obj.get("open")),
        next: obj.get("next").and_then(Value::as_str)
            .unwrap_or("").trim().to_string(),
    })
}

pub fn format_summary(s: &CycleSummary) -> String {
    let mut lines = vec!["[cycle summary]".to_string(),
                         format!("  summary: {}", s.summary)];
    for (key, items) in [("completed", &s.completed), ("learned", &s.learned),
                         ("open", &s.open)] {
        if !items.is_empty() {
            lines.push(format!("  {key}:"));
            for x in items {
                lines.push(format!("    - {x}"));
            }
        }
    }
    if !s.next.is_empty() {
        lines.push(format!("  next: {}", s.next));
    }
    lines.join("\n")
}

fn path_of(p: &str, last_artifact: Option<&str>) -> String {
    let q = p.trim().trim_matches('`').trim_matches('"').trim_matches('\'');
    let lower = q.to_lowercase();
    if ["the image", "the plot", "the plot image", "image", "plot"]
        .contains(&lower.as_str())
    {
        if let Some(l) = last_artifact {
            if !l.is_empty() { return l.to_string(); }
        }
    }
    q.to_string()
}

pub fn auto_verify_check(text: &str, last_artifact: Option<&str>)
    -> Option<Value> {
    let s = text.trim().trim_end_matches('.');
    if let Ok(re) = Regex::new(r#"(?i)verify\s+(.+?)\s+contains\s+['"](.+?)['"]"#) {
        if let Some(c) = re.captures(s) {
            return Some(json!({"check": "text",
                "path": path_of(&c[1], last_artifact),
                "contains": c[2].to_string()}));
        }
    }
    if let Ok(re) = Regex::new(
        r"(?i)verify\s+(.+?)\s+is\s+(\d+)\s*pixels?\s*wide\s+and\s+(\d+)\s*pixels?\s+high")
    {
        if let Some(c) = re.captures(s) {
            return Some(json!({"check": "image",
                "path": path_of(&c[1], last_artifact),
                "width": c[2].parse::<u64>().ok()?,
                "height": c[3].parse::<u64>().ok()?}));
        }
    }
    if let Ok(re) = Regex::new(r"(?i)verify\s+(.+?)\s+is\s+(\d+)\s*x\s*(\d+)") {
        if let Some(c) = re.captures(s) {
            return Some(json!({"check": "image",
                "path": path_of(&c[1], last_artifact),
                "width": c[2].parse::<u64>().ok()?,
                "height": c[3].parse::<u64>().ok()?}));
        }
    }
    if let Ok(re) = Regex::new(r"(?i)verify\s+(.+?)\s+exists") {
        if let Some(c) = re.captures(s) {
            return Some(json!({"check": "file",
                "path": path_of(&c[1], last_artifact)}));
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_fenced_json() {
        let v = extract_json("```json\n{\"todo\": [\"a\"]}\n```").unwrap();
        assert_eq!(v["todo"][0], json!("a"));
    }

    #[test]
    fn parses_decisions() {
        let tools = vec!["calc".to_string()];
        let d = parse_decision(r#"{"action":"tool","tool":{"name":"calc",
            "arguments":{"expression":"2+2"}}}"#, &tools).unwrap();
        match d { Decision::Tool { name, .. } => assert_eq!(name, "calc"),
                  _ => panic!("wrong decision") }
        let d = parse_decision(r#"{"action":"done","reason":"ok"}"#, &tools)
            .unwrap();
        assert!(matches!(d, Decision::Done { .. }));
    }

    #[test]
    fn verify_heuristic() {
        let c = auto_verify_check("verify summary.txt contains 'mean: 6'", None)
            .unwrap();
        assert_eq!(c["check"], json!("text"));
        assert_eq!(c["path"], json!("summary.txt"));
    }
}
