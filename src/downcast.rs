//! Plan-driven geometric downcast rewrites over a Jotnar listing.
//!
//! This is the compiler-side half of `docs/GEOMETRIC_PIPELINE.md`: a planner
//! declares the stages; this module applies only the named, lane-qualified
//! rewrites and returns the reduced text plus provenance. It never edits the
//! canonical listing and never invents arithmetic.
//!
//! Supported groups (each names its `lane`):
//!
//! * `phi_scale`       `MUL(MUL(X,A),B) -> MUL(X,C)` where `C = A*B` on the
//!   φ-lattice (the φ-scale moment is a homomorphism). Exact.
//! * `roundtrip_elide` `SUB(GATHER(GATHER(X,..),..),X) -> SUB(X,X)` on the
//!   declared piecewise-constant subspace. Exact there (`SUB(X,X)` is zero).
//! * `precompose`      `MATMUL(MATMUL(X,R),W) -> MATMUL(X,RW)` where `RW=R*W`
//!   is a declared constant. Exact in the integer lane; an agreement rewrite in
//!   float — the caller re-gates by lane.
//!
//! The reduced text must still assemble; otherwise the pass is a bug.

use std::collections::HashSet;

use serde_json::{json, Value};

use crate::asm::{self, AsmOptions};
use crate::error::{Error, Result};
use crate::ir::BoundProgram;

pub const PASS_VERSION: &str = "downcast-v1";

/// Apply a downcast plan to listing text. Returns the reduced text and a
/// provenance record. The caller re-assembles and re-gates (per lane).
pub fn apply(text: &str, asm_opts: &AsmOptions, plan: &Value) -> Result<(String, Value)> {
    let version = plan
        .get("pass_version")
        .and_then(|v| v.as_str())
        .unwrap_or(PASS_VERSION)
        .to_string();
    let groups = plan
        .get("groups")
        .and_then(|v| v.as_array())
        .ok_or_else(|| Error::asm("downcast plan: missing 'groups' array"))?;
    let outputs: Vec<String> = plan
        .get("outputs")
        .and_then(|v| v.as_array())
        .map(|a| a.iter().filter_map(|s| s.as_str().map(str::to_string)).collect())
        .unwrap_or_default();

    let mut program = asm::assemble(text, asm_opts)?;
    let mut records = Vec::new();
    let mut seen = HashSet::new();

    for group in groups {
        let obj = group
            .as_object()
            .ok_or_else(|| Error::asm("downcast plan: group must be an object"))?;
        let id = obj
            .get("id")
            .and_then(|v| v.as_str())
            .ok_or_else(|| Error::asm("downcast plan: group missing id"))?
            .to_string();
        if !seen.insert(id.clone()) {
            return Err(Error::asm(format!("downcast plan: duplicate group id {id:?}")));
        }
        let kind = obj
            .get("kind")
            .and_then(|v| v.as_str())
            .ok_or_else(|| Error::asm(format!("downcast group {id}: missing kind")))?;
        let lane = obj.get("lane").and_then(|v| v.as_str()).unwrap_or("unspecified");

        match kind {
            "phi_scale" => {
                let x = field(obj, &id, "x")?;
                let a = field(obj, &id, "a")?;
                let b = field(obj, &id, "b")?;
                let c = field(obj, &id, "c")?;
                let ya = find_mul_out(&program, &x, &a)
                    .ok_or_else(|| Error::asm(format!("downcast group {id}: no MUL({x}, {a})")))?;
                let zi = find_mul_arg(&program, &ya, &b)
                    .ok_or_else(|| Error::asm(format!("downcast group {id}: no MUL({ya}, {b})")))?;
                program.instrs[zi].args = vec![x.clone(), c.clone()];
                remove_unused(&mut program, &ya, &outputs);
                records.push(json!({"id": id, "kind": kind, "lane": lane,
                    "rewrite": format!("MUL(MUL({x},{a}),{b}) -> MUL({x},{c})")}));
            }
            "roundtrip_elide" => {
                let x = field(obj, &id, "x")?;
                let d = field(obj, &id, "d")?;
                let u = field(obj, &id, "u")?;
                let r = field(obj, &id, "r")?;
                let ri = find_out(&program, &r)
                    .ok_or_else(|| Error::asm(format!("downcast group {id}: no stream {r}")))?;
                if program.instrs[ri].mn != "SUB"
                    || program.instrs[ri].args.len() != 2
                    || program.instrs[ri].args[0] != u
                    || program.instrs[ri].args[1] != x
                {
                    return Err(Error::asm(format!(
                        "downcast group {id}: {r} is not SUB({u}, {x})"
                    )));
                }
                program.instrs[ri].args = vec![x.clone(), x.clone()];
                remove_unused(&mut program, &u, &outputs);
                remove_unused(&mut program, &d, &outputs);
                records.push(json!({"id": id, "kind": kind, "lane": lane,
                    "rewrite": format!("SUB({u},{x}) -> SUB({x},{x}) on the declared subspace")}));
            }
            "precompose" => {
                let x = field(obj, &id, "x")?;
                let m = field(obj, &id, "m")?;
                let w = field(obj, &id, "w")?;
                let rw = field(obj, &id, "rw")?;
                let yi = find_matmul_arg(&program, &m, &w).ok_or_else(|| {
                    Error::asm(format!("downcast group {id}: no MATMUL({m}, {w})"))
                })?;
                program.instrs[yi].args = vec![x.clone(), rw.clone()];
                remove_unused(&mut program, &m, &outputs);
                records.push(json!({"id": id, "kind": kind, "lane": lane,
                    "rewrite": format!("MATMUL(MATMUL({x},..),{w}) -> MATMUL({x},{rw})")}));
            }
            other => {
                return Err(Error::unimplemented(format!(
                    "downcast group {id}: unsupported kind {other:?}"
                )))
            }
        }
    }

    let reduced = crate::opt::serialize(&program);
    asm::assemble(&reduced, asm_opts)?;
    let provenance = json!({
        "pass_version": version,
        "note": "provenance only; the caller must re-assemble and re-gate per lane",
        "groups": records
    });
    Ok((reduced, provenance))
}

fn field(obj: &serde_json::Map<String, Value>, id: &str, key: &str) -> Result<String> {
    obj.get(key)
        .and_then(|v| v.as_str())
        .map(str::to_string)
        .ok_or_else(|| Error::asm(format!("downcast group {id}: missing '{key}'")))
}

fn find_out(program: &BoundProgram, name: &str) -> Option<usize> {
    program
        .instrs
        .iter()
        .position(|i| i.outs.iter().any(|o| o == name))
}

fn find_mul_out(program: &BoundProgram, x: &str, a: &str) -> Option<String> {
    program
        .instrs
        .iter()
        .find(|i| {
            i.mn == "MUL"
                && i.outs.len() == 1
                && i.args.len() == 2
                && i.args[0] == x
                && i.args[1] == a
        })
        .map(|i| i.outs[0].clone())
}

fn find_mul_arg(program: &BoundProgram, ya: &str, b: &str) -> Option<usize> {
    program.instrs.iter().position(|i| {
        i.mn == "MUL"
            && i.outs.len() == 1
            && i.args.len() == 2
            && i.args[0] == ya
            && i.args[1] == b
    })
}

fn find_matmul_arg(program: &BoundProgram, m: &str, w: &str) -> Option<usize> {
    program.instrs.iter().position(|i| {
        i.mn == "MATMUL"
            && i.outs.len() == 1
            && i.args.len() == 2
            && i.args[0] == m
            && i.args[1] == w
    })
}

/// Remove the instruction defining `name` if nothing consumes it and it is not
/// a declared output.
fn remove_unused(program: &mut BoundProgram, name: &str, outputs: &[String]) {
    let consumed = program.instrs.iter().any(|i| i.args.iter().any(|a| a == name));
    if consumed || outputs.iter().any(|o| o == name) {
        return;
    }
    if let Some(k) = program
        .instrs
        .iter()
        .position(|i| i.outs.iter().any(|o| o == name))
    {
        program.instrs.remove(k);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn opts() -> AsmOptions {
        AsmOptions::new(".")
    }

    #[test]
    fn phi_scale_folds_exactly() {
        let text = "CONFIG t2 24\nIN X AS T2:4\nIN K2 AS T2:4\nIN K3 AS T2:4\nIN K5 AS T2:4\nY1 = MUL(X, K2)\nY2 = MUL(Y1, K3)\n";
        let plan = json!({
            "pass_version": "downcast-v1",
            "outputs": ["Y2"],
            "groups": [{"id":"g","kind":"phi_scale","lane":"exact","x":"X","a":"K2","b":"K3","c":"K5"}]
        });
        let (reduced, prov) = apply(text, &opts(), &plan).unwrap();
        assert!(reduced.contains("Y2 = MUL(X, K5)"), "{reduced}");
        assert!(!reduced.contains("Y1 ="), "{reduced}");
        assert_eq!(prov["groups"][0]["kind"], "phi_scale");
    }

    #[test]
    fn roundtrip_elides_to_sub_x_x() {
        let text = "CONFIG t2 24\nIN X AS T2:8x1\nIN IDX_D AS I:2\nIN IDX_U AS I:8\nD = GATHER(X, IDX_D)\nU = GATHER(D, IDX_U)\nR = SUB(U, X)\n";
        let plan = json!({
            "outputs": ["R"],
            "groups": [{"id":"g","kind":"roundtrip_elide","lane":"exact","x":"X","d":"D","u":"U","r":"R"}]
        });
        let (reduced, _) = apply(text, &opts(), &plan).unwrap();
        assert!(reduced.contains("R = SUB(X, X)"), "{reduced}");
        assert!(!reduced.contains("GATHER"), "{reduced}");
    }

    #[test]
    fn precompose_rewrites_matmul_chain() {
        let text = "IN X AS F:2x3\nIN R AS F:3x4\nIN W AS F:4x5\nIN RW AS F:3x5\nM = MATMUL(X, R)\nY = MATMUL(M, W)\n";
        let plan = json!({
            "outputs": ["Y"],
            "groups": [{"id":"g","kind":"precompose","lane":"acceptance","x":"X","m":"M","w":"W","rw":"RW"}]
        });
        let (reduced, _) = apply(text, &opts(), &plan).unwrap();
        assert!(reduced.contains("Y = MATMUL(X, RW)"), "{reduced}");
        assert!(!reduced.contains("M = MATMUL"), "{reduced}");
    }

    #[test]
    fn unknown_group_is_refused() {
        let text = "IN X AS F:2\n";
        let plan = json!({"groups":[{"id":"g","kind":"nope"}]});
        assert!(apply(text, &opts(), &plan).is_err());
    }
}
