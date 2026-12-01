//! X2/X3: static identifiability and lossy-section refusal.
//!
//! The analysis is graph-level, not a payload sweep. It answers:
//!   - determined: the input has a clean path to an output;
//!   - dropped: the only paths to an output pass through a lossy op;
//!   - free: the input has no path to any declared output.
//!
//! A section/inverse request over a dropped input is refused and names the op.
//! This is a refusal, not a pass.

use std::collections::{BTreeMap, BTreeSet};

use serde_json::{json, Value as Json};

use jotnar::ir::BoundProgram;

use crate::certify::sha256_hex;

/// Ops that destroy information such that an input cannot be recovered from the
/// output. `GATHER` is not here: it selects values, but P4 is about layout
/// inference, not value loss.
const LOSSY: &[&str] = &["ARGMAX", "TOPK", "SORT", "SORT2", "SORT_BY", "T2I", "F2I"];

struct Producer {
    mn: String,
    args: Vec<String>,
    line: String,
}

fn walk(
    name: &str,
    inputs: &BTreeSet<String>,
    producers: &BTreeMap<String, Producer>,
    lossy_path: bool,
    clean: &mut BTreeSet<String>,
    lossy_only: &mut BTreeSet<String>,
    lossy_ops: &mut BTreeSet<(String, String)>,
    seen: &mut BTreeSet<(String, bool)>,
) {
    if !seen.insert((name.to_string(), lossy_path)) {
        return;
    }
    if inputs.contains(name) {
        if lossy_path {
            if !clean.contains(name) {
                lossy_only.insert(name.to_string());
            }
        } else {
            clean.insert(name.to_string());
            lossy_only.remove(name);
        }
        return;
    }
    if let Some(p) = producers.get(name) {
        let is_lossy = LOSSY.contains(&p.mn.as_str());
        if is_lossy {
            lossy_ops.insert((p.mn.clone(), p.line.clone()));
        }
        for arg in &p.args {
            if inputs.contains(arg) || producers.contains_key(arg) {
                walk(
                    arg,
                    inputs,
                    producers,
                    lossy_path || is_lossy,
                    clean,
                    lossy_only,
                    lossy_ops,
                    seen,
                );
            }
        }
    }
}

/// Analyze a bound listing relative to the declared outputs.
pub fn analyze(bound: &BoundProgram, outputs: &[String]) -> Json {
    let inputs: BTreeSet<String> = bound
        .input_names()
        .into_iter()
        .map(|s| s.to_string())
        .collect();
    let mut producers: BTreeMap<String, Producer> = BTreeMap::new();
    for ins in &bound.instrs {
        for out in &ins.outs {
            producers.insert(
                out.clone(),
                Producer {
                    mn: ins.mn.clone(),
                    args: ins.args.clone(),
                    line: ins.line.clone(),
                },
            );
        }
    }

    let mut clean: BTreeSet<String> = BTreeSet::new();
    let mut lossy_only: BTreeSet<String> = BTreeSet::new();
    let mut lossy_ops: BTreeSet<(String, String)> = BTreeSet::new();
    for out in outputs {
        let mut seen: BTreeSet<(String, bool)> = BTreeSet::new();
        walk(
            out,
            &inputs,
            &producers,
            false,
            &mut clean,
            &mut lossy_only,
            &mut lossy_ops,
            &mut seen,
        );
    }

    let free: Vec<String> = inputs
        .iter()
        .filter(|i| !clean.contains(*i) && !lossy_only.contains(*i))
        .cloned()
        .collect();
    let dropped: Vec<String> = lossy_only.difference(&clean).cloned().collect();
    let lossy: Vec<Json> = lossy_ops
        .iter()
        .map(|(op, line)| {
            json!({
                "op": op,
                "line": line,
                "reason": "lossy op; an input on this path cannot be recovered from the output"
            })
        })
        .collect();
    let mut doc = json!({
        "outputs": outputs,
        "inputs": inputs.iter().cloned().collect::<Vec<_>>(),
        "determined": clean.iter().cloned().collect::<Vec<_>>(),
        "free": free,
        "dropped": dropped,
        "lossy_ops": lossy,
        "rule": "determined = clean path to an output; dropped = only lossy paths; free = no path to any output",
    });
    let canonical = serde_json::to_string(&doc).unwrap_or_default();
    doc["analysis_sha256"] = json!(sha256_hex(canonical.as_bytes()));
    doc
}

/// Infer outputs when the caller did not name them: produced streams that no
/// other instruction consumes.
pub fn infer_outputs(bound: &BoundProgram) -> Vec<String> {
    let consumed: BTreeSet<String> = bound
        .instrs
        .iter()
        .flat_map(|i| i.args.iter().cloned())
        .collect();
    let mut out = Vec::new();
    for ins in &bound.instrs {
        for o in &ins.outs {
            if !consumed.contains(o) && !out.contains(o) {
                out.push(o.clone());
            }
        }
    }
    out
}
