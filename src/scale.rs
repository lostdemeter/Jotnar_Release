//! Opt-in fixed-point scale tags (`CONFIG scale_tag 1`).
//!
//! A `SCALE <stream> <s>` line tags a stream with a positive integer scale `s`
//! (`value = q / s`). Tagged streams propagate through the exact arithmetic
//! rules; a mismatch is a `verify` error. The check is static: it does not
//! change the interpreter, the emitters, or the wire format.
//!
//! Rules (v1):
//! - `IMUL`/`MUL`/`MATMUL`/`IMATMUL`: `@a × @b → @(a·b)`. A positive integer
//!   literal is dimensionless (`@1`), so a scalar multiply keeps the tag.
//! - `IADD`/`ISUB`/`SADD`/`ADD`/`SUB`/`IMAX`/`IMIN`: both operands must have
//!   the same tag; the output keeps it.
//! - `SQUARE`: `@a → @(a²)`.
//! - `RESCALE(x, s)`: the only scale-changing op; the output is `@s`.
//! - Exact moves and elementwise maps preserve the tag of their first operand.
//! - Any other op with a tagged operand is refused, never silently dropped.
//!
//! T2/T is not tagged here: T2 is deliberately scaleless. This checker is for
//! the fixed-point bridge, where a missing scale is the recurring bug.

use std::collections::{BTreeSet, HashMap};

use crate::error::{Error, Result};
use crate::ir::BoundProgram;

/// Ops that preserve the tag of their first value operand (exact moves and
/// elementwise maps that do not change the unit).
const PRESERVE: &[&str] = &[
    "GATHER",
    "GATHER3",
    "IGATHER1",
    "IGET",
    "SLICE",
    "RESHAPE2",
    "RESHAPE3",
    "TRANSPOSE",
    "PERMUTE3",
    "IASSEMBLE",
    "IWINDOW",
    "ISCATTER1",
    "ISCATTER_MIN1",
    "ISUM",
    "IREDUCE_SUM",
    "CLIP",
    "RELU",
    "PRELU",
];

/// Binary ops that require equal tags and preserve them.
const SAME_TAG_BINARY: &[&str] = &["IADD", "ISUB", "SADD", "ADD", "SUB", "IMAX", "IMIN"];

/// Ops that compose tags by multiplication.
const MULTIPLICATIVE: &[&str] = &["IMUL", "MUL", "MATMUL", "BATCH_MATMUL", "IMATMUL"];

pub fn check(bound: &BoundProgram) -> Result<()> {
    let enabled = matches!(
        bound.config.get("scale_tag").map(|v| v.trim()),
        Some("1") | Some("true") | Some("TRUE")
    );
    if !enabled {
        return Ok(());
    }

    let inputs: BTreeSet<&str> = bound.input_names().into_iter().collect();
    let states: BTreeSet<&str> = bound.state.iter().map(|s| s.as_str()).collect();
    let mut produced: BTreeSet<&str> = BTreeSet::new();
    for ins in &bound.instrs {
        for out in &ins.outs {
            produced.insert(out.as_str());
        }
    }

    let mut tags: HashMap<String, u64> = HashMap::new();
    let mut assertions: HashMap<String, u64> = HashMap::new();
    for (name, tag) in &bound.scales {
        if inputs.contains(name.as_str()) || states.contains(name.as_str()) {
            tags.insert(name.clone(), *tag);
        } else if produced.contains(name.as_str()) {
            assertions.insert(name.clone(), *tag);
        } else {
            return Err(Error::asm(format!(
                "SCALE {name}: no input, state, or producer with that name"
            )));
        }
    }

    for ins in &bound.instrs {
        if ins.is_repeat() || ins.outs.is_empty() {
            continue;
        }
        let op = ins.mn.as_str();
        let mut out_tag: Option<u64> = None;

        if op == "RESCALE" {
            let target = ins.args.get(1).and_then(|a| a.parse::<u64>().ok());
            let Some(target) = target.filter(|t| *t > 0) else {
                return Err(Error::asm(format!(
                    "SCALE {}: RESCALE needs a positive integer target scale",
                    ins.line
                )));
            };
            out_tag = Some(target);
        } else if op == "SQUARE" {
            if let Some(t) = tag_of(&ins.args, 0, &tags) {
                out_tag = Some(t.checked_mul(t).ok_or_else(|| {
                    Error::asm(format!("SCALE {}: SQUARE tag overflows", ins.line))
                })?);
            }
        } else if MULTIPLICATIVE.contains(&op) {
            let tagged = (0..2)
                .filter(|i| ins.args.get(*i).is_some_and(|a| tags.contains_key(a)))
                .count();
            if tagged > 0 {
                let ts: Vec<u64> = (0..2).filter_map(|i| tag_of(&ins.args, i, &tags)).collect();
                if ts.len() != 2 {
                    return Err(Error::asm(format!(
                        "SCALE {}: {op} has a tagged operand and an untagged stream; both value operands must be tagged",
                        ins.line
                    )));
                }
                out_tag = Some(ts[0].checked_mul(ts[1]).ok_or_else(|| {
                    Error::asm(format!("SCALE {}: {op} tag overflows", ins.line))
                })?);
            }
        } else if SAME_TAG_BINARY.contains(&op) {
            let a = tag_of(&ins.args, 0, &tags);
            let b = tag_of(&ins.args, 1, &tags);
            if a.is_some() || b.is_some() {
                match (a, b) {
                    (Some(x), Some(y)) if x == y => out_tag = Some(x),
                    (Some(x), Some(y)) => {
                        return Err(Error::asm(format!(
                            "SCALE {}: {op} tag mismatch: @{x} vs @{y}",
                            ins.line
                        )))
                    }
                    _ => {
                        return Err(Error::asm(format!(
                            "SCALE {}: {op} has a tagged operand and an untagged stream",
                            ins.line
                        )))
                    }
                }
            }
        } else if op == "CONCAT" {
            let a = tag_of(&ins.args, 0, &tags);
            let b = tag_of(&ins.args, 1, &tags);
            if a.is_some() || b.is_some() {
                match (a, b) {
                    (Some(x), Some(y)) if x == y => out_tag = Some(x),
                    _ => {
                        return Err(Error::asm(format!(
                            "SCALE {}: CONCAT operands must have the same tag",
                            ins.line
                        )))
                    }
                }
            }
        } else if PRESERVE.contains(&op) {
            out_tag = tag_of(&ins.args, 0, &tags);
        } else if ins.args.iter().any(|a| tags.contains_key(a)) {
            return Err(Error::asm(format!(
                "SCALE {}: op {op} has a tagged operand and no scale rule; add one or RESCALE to @1",
                ins.line
            )));
        }

        for out in &ins.outs {
            if let Some(declared) = assertions.get(out) {
                if let Some(found) = out_tag {
                    if found != *declared {
                        return Err(Error::asm(format!(
                            "SCALE {out}: producer is @{found}, declaration says @{declared}"
                        )));
                    }
                }
                tags.insert(out.clone(), *declared);
            } else if let Some(t) = out_tag {
                tags.insert(out.clone(), t);
            }
        }
    }
    Ok(())
}

/// The tag of an argument: a tagged stream, or `@1` for a positive integer
/// literal. An untagged stream has no tag.
fn tag_of(args: &[String], i: usize, tags: &HashMap<String, u64>) -> Option<u64> {
    let arg = args.get(i)?;
    if let Some(t) = tags.get(arg) {
        return Some(*t);
    }
    arg.parse::<u64>().ok().filter(|v| *v > 0).map(|_| 1)
}
