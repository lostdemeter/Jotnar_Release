//! Plan-driven geometric downcast rewrites over a Jotnar listing.
//!
//! This is the compiler-side half of `docs/GEOMETRIC_DOWNCAST.md`: a planner
//! declares the stages; this module applies only the named, lane-qualified
//! rewrites and returns the reduced text plus provenance. It never edits the
//! canonical listing and never invents arithmetic.
//!
//! Supported groups (each must name its `lane`):
//!
//! * `phi_scale`       `MUL(MUL(X,A),B) -> MUL(X,C)`. Exact **if** `C = A*B`
//!   on the φ-lattice. `C` is plan-supplied, so the numeric premise is a
//!   **trusted-plan precondition**: the rewriter checks the shape, not `C`.
//! * `roundtrip_elide` `SUB(GATHER(GATHER(X,..),..),X) -> SUB(X,X)`. Exact
//!   **only on the declared piecewise-constant subspace** (`SUB(X,X)` is the
//!   canonical zero). The subspace is plan-asserted; `D` and `U` must really be
//!   the GATHER chain (checked), but no payload can prove the subspace holds.
//! * `precompose`      `MATMUL(MATMUL(X,R),W) -> MATMUL(X,RW)` where `RW` is a
//!   plan-supplied constant. This is an **acceptance** rewrite: `RW = R*W` is
//!   trusted, and `MATMUL` over `I` promotes to `F64` (there is no exact
//!   integer path here; `IMATMUL` is not matched). Declaring `lane: exact`
//!   marks the group `requires_gate`; the CLI refuses to write it without a
//!   payload gate.
//!
//! Every group names its lane, and the lane domain is enforced here: an unknown
//! lane, a missing lane, or `acceptance` on an exact-only rewrite is refused
//! rather than silently applied. The reduced text must re-assemble; otherwise
//! the pass is a bug.
//!
//! Matching is **order-sensitive**: `MUL(K2, X)` does not match `MUL(X, K2)`.
//! The plan must name the operands in the order the listing writes them.
//!
//! A rewrite is a *proposal*, not a certificate. The caller re-assembles and
//! re-gates: [`gate`] runs the original and reduced listings on one payload and
//! checks byte parity (`exact`) or a declared bound (`acceptance`).

use std::collections::HashSet;

use serde_json::{json, Value};

use crate::asm::{self, AsmOptions};
use crate::error::{Error, Result};
use crate::ir::BoundProgram;
use crate::payload::Feeds;
use crate::runtime;
use crate::value::Value as JValue;

pub const PASS_VERSION: &str = "downcast-v1";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lane {
    Exact,
    Acceptance,
}

impl Lane {
    pub fn as_str(self) -> &'static str {
        match self {
            Lane::Exact => "exact",
            Lane::Acceptance => "acceptance",
        }
    }
}

fn parse_lane(id: &str, v: Option<&Value>) -> Result<Lane> {
    let s = v
        .and_then(Value::as_str)
        .ok_or_else(|| Error::asm(format!("downcast group {id}: missing 'lane' (exact | acceptance)")))?;
    match s {
        "exact" => Ok(Lane::Exact),
        "acceptance" => Ok(Lane::Acceptance),
        other => Err(Error::asm(format!(
            "downcast group {id}: unknown lane {other:?}; use \"exact\" or \"acceptance\""
        ))),
    }
}

/// Apply a downcast plan to listing text. Returns the reduced text and a
/// provenance record. The caller re-assembles and re-gates (see [`gate`]).
pub fn apply(text: &str, asm_opts: &AsmOptions, plan: &Value) -> Result<(String, Value)> {
    let version = plan
        .get("pass_version")
        .and_then(|v| v.as_str())
        .unwrap_or(PASS_VERSION);
    if version != PASS_VERSION {
        return Err(Error::asm(format!(
            "downcast plan: unsupported pass_version {version:?}; this build implements {PASS_VERSION:?}"
        )));
    }
    let groups = plan
        .get("groups")
        .and_then(|v| v.as_array())
        .ok_or_else(|| Error::asm("downcast plan: missing 'groups' array"))?;
    if groups.is_empty() {
        return Err(Error::asm(
            "downcast plan: no groups (a no-op pass is refused)",
        ));
    }
    let declared_outputs: Vec<String> = plan
        .get("outputs")
        .and_then(|v| v.as_array())
        .map(|a| a.iter().filter_map(|s| s.as_str().map(str::to_string)).collect())
        .unwrap_or_default();

    let mut program = asm::assemble(text, asm_opts)?;
    // Protect everything the original listing treats as an output, in addition
    // to the plan's list. A plan that omits `outputs` therefore cannot silently
    // drop a stream the caller can observe.
    let mut outputs = declared_outputs;
    for name in unconsumed(&program) {
        if !outputs.contains(&name) {
            outputs.push(name);
        }
    }

    let source_sha256 = sha256_hex(text.as_bytes());
    let plan_canonical_sha256 = sha256_hex(serde_json::to_string(plan).unwrap_or_default().as_bytes());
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
        let lane = parse_lane(&id, obj.get("lane"))?;

        match kind {
            "phi_scale" => {
                if lane != Lane::Exact {
                    return Err(Error::asm(format!(
                        "downcast group {id}: phi_scale is an exact rewrite; lane {:?} refused",
                        lane.as_str()
                    )));
                }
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
                records.push(json!({
                    "id": id, "kind": kind, "lane": lane.as_str(),
                    "rewrite": format!("MUL(MUL({x},{a}),{b}) -> MUL({x},{c})"),
                    "precondition": format!("{c} = {a}*{b} on the phi-lattice (plan-supplied; not checked by the rewriter)")
                }));
            }
            "roundtrip_elide" => {
                if lane != Lane::Exact {
                    return Err(Error::asm(format!(
                        "downcast group {id}: roundtrip_elide is exact only on the declared subspace; lane {:?} refused",
                        lane.as_str()
                    )));
                }
                let x = field(obj, &id, "x")?;
                let d = field(obj, &id, "d")?;
                let u = field(obj, &id, "u")?;
                let r = field(obj, &id, "r")?;
                // The elision is only the named rewrite if D and U really are
                // the GATHER select/broadcast chain. Check the chain, not just
                // the SUB at the end.
                require_gather_of(&program, &id, &d, &x)?;
                require_gather_of(&program, &id, &u, &d)?;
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
                records.push(json!({
                    "id": id, "kind": kind, "lane": lane.as_str(),
                    "rewrite": format!("SUB({u},{x}) -> SUB({x},{x})"),
                    "precondition": "X is piecewise-constant on the declared 3:5 phi-block subspace (plan-asserted; a payload can refute it)",
                    "condition": {"kind": "subspace", "x": x, "asserted": "piecewise-constant on the declared phi-block subspace"}
                }));
            }
            "precompose" => {
                // `M` must really be `MATMUL(X, R)`; otherwise the rewrite is
                // not the named law (an input `M`, or `MATMUL(Z, R)` with
                // `Z != X`, would silently change the result).
                let x = field(obj, &id, "x")?;
                let m = field(obj, &id, "m")?;
                let w = field(obj, &id, "w")?;
                let rw = field(obj, &id, "rw")?;
                let mi = find_out(&program, &m).ok_or_else(|| {
                    Error::asm(format!(
                        "downcast group {id}: {m} is not produced by the listing (an input is not MATMUL({x}, ..))"
                    ))
                })?;
                {
                    let def = &program.instrs[mi];
                    if def.mn != "MATMUL" || def.args.len() != 2 || def.args[0] != x {
                        return Err(Error::asm(format!(
                            "downcast group {id}: {m} is {}, not MATMUL({x}, ..)",
                            if def.args.is_empty() {
                                def.mn.clone()
                            } else {
                                format!("{} with first argument {}", def.mn, def.args[0])
                            }
                        )));
                    }
                }
                let r = program.instrs[mi].args[1].clone();
                let yi = find_matmul_arg(&program, &m, &w).ok_or_else(|| {
                    Error::asm(format!("downcast group {id}: no MATMUL({m}, {w})"))
                })?;
                let requires_gate = lane == Lane::Exact;
                program.instrs[yi].args = vec![x.clone(), rw.clone()];
                remove_unused(&mut program, &m, &outputs);
                // The inner operand may be a computed constant that only `m`
                // consumed; drop it when it becomes dead.
                remove_unused(&mut program, &r, &outputs);
                records.push(json!({
                    "id": id, "kind": kind, "lane": lane.as_str(),
                    "rewrite": format!("MATMUL(MATMUL({x},{r}),{w}) -> MATMUL({x},{rw})"),
                    "precondition": format!("{rw} = {r}*{w}; MATMUL over I promotes to F64 (acceptance), and RW is plan-supplied"),
                    "requires_gate": requires_gate
                }));
            }
            other => {
                return Err(Error::unimplemented(format!(
                    "downcast group {id}: unsupported kind {other:?}"
                )))
            }
        }
    }

    let reduced = crate::opt::serialize(&program);
    let mut ropts = asm_opts.clone();
    ropts.origin = Some("<reduced listing>".to_string());
    asm::assemble(&reduced, &ropts)?;
    let reduced_sha256 = sha256_hex(reduced.as_bytes());

    let top_lane = if records.iter().any(|r| r["lane"] == "acceptance") {
        "acceptance"
    } else {
        "exact"
    };
    let requires_gate = records.iter().any(|r| r["requires_gate"] == true);
    let provenance = json!({
        "pass_version": PASS_VERSION,
        "note": "provenance only; the caller must re-assemble and re-gate per lane",
        "gate": "caller",
        "verified": false,
        "lane": top_lane,
        "requires_gate": requires_gate,
        "outputs": outputs,
        "source_sha256": source_sha256,
        "plan_canonical_sha256": plan_canonical_sha256,
        "reduced_sha256": reduced_sha256,
        "groups": records
    });
    Ok((reduced, provenance))
}

/// Gate a rewrite on one payload.
///
/// Runs the original and the reduced listing on the same feeds and checks every
/// declared output. `exact` requires byte parity (planes for `T`); `acceptance`
/// requires `max|Δ| <= bound`, with the bound supplied by the plan (`bound` +
/// `bound_source`) or the CLI. A mismatch is an error: the rewrite is refused,
/// not warned about.
/// Gate a rewrite on one payload; a failed check is an error.
pub fn gate(
    original: &str,
    reduced: &str,
    asm_opts: &AsmOptions,
    payload: &Feeds,
    outputs: &[String],
    lane: Lane,
    bound: Option<f64>,
) -> Result<Value> {
    let report = gate_check(original, reduced, asm_opts, payload, outputs, lane, bound)?;
    if report["passed"] != true {
        return Err(Error::runtime(
            report["reason"]
                .as_str()
                .unwrap_or("downcast gate: rewrite refused")
                .to_string(),
        ));
    }
    Ok(report)
}

/// The gate without the error-on-failure wrapper.
///
/// Returns `Ok({passed: false, reason, ...})` when the rewrite does not meet
/// its lane, so a caller (the optimizer) can *decline* a candidate instead of
/// aborting. Structural problems (missing output, kind change) are still `Err`.
pub fn gate_check(
    original: &str,
    reduced: &str,
    asm_opts: &AsmOptions,
    payload: &Feeds,
    outputs: &[String],
    lane: Lane,
    bound: Option<f64>,
) -> Result<Value> {
    if outputs.is_empty() {
        return Err(Error::runtime(
            "downcast gate: no outputs to check (declare outputs in the plan or pass --outputs)",
        ));
    }
    if lane == Lane::Acceptance {
        match bound {
            Some(b) if b.is_finite() && b >= 0.0 => {}
            Some(b) => {
                return Err(Error::runtime(format!(
                    "downcast gate: bound must be finite and >= 0 (got {b})"
                )))
            }
            None => {
                return Err(Error::runtime(
                    "downcast gate: acceptance lane needs a declared bound (plan 'bound'/'bound_source' or --bound)",
                ))
            }
        }
    }
    let original_bound = asm::assemble(original, asm_opts)?;
    let m_bits = original_bound.config.get_i64("t2");
    let before = runtime::run_text(original, asm_opts, payload)?;
    let mut ropts = asm_opts.clone();
    ropts.origin = Some("<reduced listing>".to_string());
    let after = runtime::run_text(reduced, &ropts, payload)?;

    if lane == Lane::Acceptance {
        // A bound below one ulp of the outputs is not a gate: the interpreter
        // realization (and any lowering) can differ by an ulp without changing
        // the numeric claim. Refuse it rather than certify noise.
        let mut scale = 1.0f64;
        for name in outputs {
            if let Some(v) = before.get(name) {
                scale = scale.max(max_abs_value(v, m_bits)?);
            }
        }
        let floor = 4.0 * f64::EPSILON * scale;
        if bound.unwrap_or(0.0) < floor {
            let reason = format!(
                "downcast gate: bound {:.3e} is below four ulps of the outputs ({floor:.3e}); not a meaningful acceptance gate",
                bound.unwrap_or(0.0)
            );
            return Ok(json!({
                "passed": false,
                "reason": reason,
                "lane": lane.as_str(),
                "exact": false,
                "bound": bound,
                "ulp_floor": floor,
                "max_abs": 0.0,
                "outputs": []
            }));
        }
    }

    let mut rows = Vec::new();
    let mut worst = 0.0f64;
    let mut all_exact = true;
    for name in outputs {
        let a = before.get(name).ok_or_else(|| {
            Error::runtime(format!("downcast gate: original listing produced no output {name:?}"))
        })?;
        let b = after.get(name).ok_or_else(|| {
            Error::runtime(format!("downcast gate: reduced listing dropped output {name:?}"))
        })?;
        let exact = values_equal(a, b)?;
        let (max_abs, at) = max_abs_diff(a, b, m_bits)?;
        all_exact &= exact;
        if max_abs > worst {
            worst = max_abs;
        }
        let passed = match lane {
            Lane::Exact => exact,
            Lane::Acceptance => max_abs <= bound.unwrap_or(f64::INFINITY),
        };
        rows.push(json!({
            "output": name,
            "exact": exact,
            "max_abs": max_abs,
            "max_abs_at": at,
            "passed": passed
        }));
        if !passed {
            let reason = format!(
                "downcast gate: {name} {} (max|Δ| = {max_abs:.3e} at element {at}); rewrite refused",
                if lane == Lane::Exact {
                    "is not byte-exact"
                } else {
                    "exceeds the declared bound"
                }
            );
            return Ok(json!({
                "passed": false,
                "reason": reason,
                "lane": lane.as_str(),
                "exact": all_exact,
                "bound": bound,
                "max_abs": worst,
                "outputs": rows
            }));
        }
    }
    Ok(json!({
        "passed": true,
        "lane": lane.as_str(),
        "exact": all_exact,
        "bound": bound,
        "max_abs": worst,
        "outputs": rows
    }))
}

fn field(obj: &serde_json::Map<String, Value>, id: &str, key: &str) -> Result<String> {
    obj.get(key)
        .and_then(|v| v.as_str())
        .map(str::to_string)
        .ok_or_else(|| Error::asm(format!("downcast group {id}: missing '{key}'")))
}

/// Streams the program produces that nothing consumes: the original outputs.
fn unconsumed(program: &BoundProgram) -> Vec<String> {
    let mut out = Vec::new();
    for i in &program.instrs {
        for o in &i.outs {
            if o.starts_with("__") {
                continue;
            }
            let used = program.instrs.iter().any(|j| j.args.iter().any(|a| a == o));
            if !used && !out.contains(o) {
                out.push(o.clone());
            }
        }
    }
    out
}

fn find_out(program: &BoundProgram, name: &str) -> Option<usize> {
    program
        .instrs
        .iter()
        .position(|i| i.outs.iter().any(|o| o == name))
}

/// Require `name` to be defined by `GATHER(source, ..)`.
fn require_gather_of(program: &BoundProgram, id: &str, name: &str, source: &str) -> Result<()> {
    let k = find_out(program, name).ok_or_else(|| {
        Error::asm(format!(
            "downcast group {id}: {name} is not produced by the listing (expected GATHER({source}, ..))"
        ))
    })?;
    let ins = &program.instrs[k];
    let ok = ins.mn == "GATHER" && ins.args.first().map(String::as_str) == Some(source);
    if !ok {
        return Err(Error::asm(format!(
            "downcast group {id}: {name} is {}, not GATHER({source}, ..)",
            if ins.args.is_empty() {
                ins.mn.clone()
            } else {
                format!("{} with first argument {}", ins.mn, ins.args[0])
            }
        )));
    }
    Ok(())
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
        i.mn == "MUL" && i.outs.len() == 1 && i.args.len() == 2 && i.args[0] == ya && i.args[1] == b
    })
}

fn find_matmul_arg(program: &BoundProgram, m: &str, w: &str) -> Option<usize> {
    program.instrs.iter().position(|i| {
        i.mn == "MATMUL" && i.outs.len() == 1 && i.args.len() == 2 && i.args[0] == m && i.args[1] == w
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

fn arr_eq<T: PartialEq>(a: &ndarray::ArrayD<T>, b: &ndarray::ArrayD<T>) -> bool {
    a.shape() == b.shape() && a.iter().zip(b.iter()).all(|(x, y)| x == y)
}

fn f32_bits_eq(a: &ndarray::ArrayD<f32>, b: &ndarray::ArrayD<f32>) -> bool {
    a.shape() == b.shape() && a.iter().zip(b.iter()).all(|(x, y)| x.to_bits() == y.to_bits())
}

fn f64_bits_eq(a: &ndarray::ArrayD<f64>, b: &ndarray::ArrayD<f64>) -> bool {
    a.shape() == b.shape() && a.iter().zip(b.iter()).all(|(x, y)| x.to_bits() == y.to_bits())
}

fn values_equal(a: &JValue, b: &JValue) -> Result<bool> {
    Ok(match (a, b) {
        (JValue::Triple(x), JValue::Triple(y)) => {
            arr_eq(&x.s, &y.s)
                && arr_eq(&x.e, &y.e)
                && arr_eq(&x.z, &y.z)
                && match (&x.m, &y.m) {
                    (None, None) => true,
                    (Some(p), Some(q)) => arr_eq(p, q),
                    _ => false,
                }
        }
        (JValue::F32(x), JValue::F32(y)) => f32_bits_eq(x, y),
        (JValue::F64(x), JValue::F64(y)) => f64_bits_eq(x, y),
        (JValue::I64(x), JValue::I64(y)) => arr_eq(x, y),
        (JValue::U8(x), JValue::U8(y)) => arr_eq(x, y),
        (JValue::Bool(x), JValue::Bool(y)) => arr_eq(x, y),
        _ => {
            return Err(Error::runtime(format!(
                "downcast gate: output kind changed ({} vs {})",
                a.kind().as_str(),
                b.kind().as_str()
            )))
        }
    })
}

fn flat_f64(v: &JValue, m_bits: Option<i64>) -> Result<Vec<f64>> {
    Ok(match v {
        JValue::Triple(t) => {
            let decoded = if t.m.is_some() {
                let m = m_bits.ok_or_else(|| {
                    Error::runtime("downcast gate: T2 value without CONFIG t2; cannot decode")
                })?;
                phi_core::t2::decode_array(t, m)?
            } else {
                phi_core::lattice::decode_triple(t)
            };
            decoded.iter().copied().collect()
        }
        JValue::F32(a) => a.iter().map(|&x| x as f64).collect(),
        JValue::F64(a) => a.iter().copied().collect(),
        JValue::I64(a) => a.iter().map(|&x| x as f64).collect(),
        JValue::U8(a) => a.iter().map(|&x| x as f64).collect(),
        JValue::Bool(a) => a.iter().map(|&x| if x { 1.0 } else { 0.0 }).collect(),
        _ => {
            return Err(Error::runtime(
                "downcast gate: unsupported value kind for a numeric comparison",
            ))
        }
    })
}

/// `max |v|` over the elements (the ulp scale for an acceptance bound).
fn max_abs_value(v: &JValue, m_bits: Option<i64>) -> Result<f64> {
    let x = flat_f64(v, m_bits)?;
    Ok(x.iter().fold(0.0f64, |m, &a| m.max(a.abs())))
}

/// `max |a-b|` and the flat index where it occurs.
fn max_abs_diff(a: &JValue, b: &JValue, m_bits: Option<i64>) -> Result<(f64, usize)> {
    // A gate that only checks length can pass a transposed result. Require the
    // shape to match too (the exact path already compares shapes).
    if let (Some(x), Some(y)) = (a.shape(), b.shape()) {
        if x != y {
            return Err(Error::runtime(format!(
                "downcast gate: output shape changed ({x:?} vs {y:?})"
            )));
        }
    }
    let x = flat_f64(a, m_bits)?;
    let y = flat_f64(b, m_bits)?;
    if x.len() != y.len() {
        return Err(Error::runtime(format!(
            "downcast gate: output length changed ({} vs {})",
            x.len(),
            y.len()
        )));
    }
    let mut worst = 0.0f64;
    let mut at = 0usize;
    for (i, (p, q)) in x.iter().zip(y.iter()).enumerate() {
        let d = (p - q).abs();
        let d = if d.is_nan() { f64::INFINITY } else { d };
        if d > worst {
            worst = d;
            at = i;
        }
    }
    Ok((worst, at))
}

/// Canonical hex SHA-256 of a byte buffer.
pub fn sha256_hex(data: &[u8]) -> String {
    use sha2::Digest;
    let mut h = sha2::Sha256::new();
    h.update(data);
    let d = h.finalize();
    let mut s = String::with_capacity(d.len() * 2);
    for b in d {
        s.push_str(&format!("{b:02x}"));
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    fn opts() -> AsmOptions {
        AsmOptions::new(".")
    }

    fn t2_payload(x: &[i32], k2: &[i32], k3: &[i32], k5: &[i32]) -> Feeds {
        let t = |e: &[i32]| {
            json!({
                "kind": "T",
                "shape": [e.len()],
                "s": vec![1; e.len()],
                "e": e,
                "m": vec![0; e.len()],
                "z": vec![0; e.len()]
            })
        };
        let v = json!({"streams": {
            "X": t(x), "K2": t(k2), "K3": t(k3), "K5": t(k5)
        }});
        crate::payload::feeds_from_json(&v).unwrap()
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
        assert_eq!(prov["lane"], "exact");
        assert_eq!(prov["verified"], false);
        assert!(prov["source_sha256"].as_str().unwrap().len() == 64);
        assert!(prov["reduced_sha256"].as_str().unwrap().len() == 64);
    }

    #[test]
    fn phi_scale_gate_is_byte_exact_and_catches_a_wrong_constant() {
        let text = "CONFIG t2 24\nIN X AS T2:4\nIN K2 AS T2:4\nIN K3 AS T2:4\nIN K5 AS T2:4\nY1 = MUL(X, K2)\nY2 = MUL(Y1, K3)\n";
        let good = json!({
            "outputs": ["Y2"],
            "groups": [{"id":"g","kind":"phi_scale","lane":"exact","x":"X","a":"K2","b":"K3","c":"K5"}]
        });
        let payload = t2_payload(
            &[32768, 33280, 33792, 34304],
            &[33792; 4],
            &[34304; 4],
            &[35328; 4],
        );
        let (reduced, _) = apply(text, &opts(), &good).unwrap();
        let g = gate(text, &reduced, &opts(), &payload, &["Y2".into()], Lane::Exact, None).unwrap();
        assert_eq!(g["passed"], true, "{g}");
        assert_eq!(g["exact"], true, "{g}");

        // A wrong C is undetectable structurally; the gate is what catches it.
        let bad = json!({
            "outputs": ["Y2"],
            "groups": [{"id":"g","kind":"phi_scale","lane":"exact","x":"X","a":"K2","b":"K3","c":"K2"}]
        });
        let (wrong, _) = apply(text, &opts(), &bad).unwrap();
        let e = gate(text, &wrong, &opts(), &payload, &["Y2".into()], Lane::Exact, None).unwrap_err();
        assert!(e.to_string().contains("not byte-exact"), "{e}");
    }

    #[test]
    fn roundtrip_elides_to_sub_x_x() {
        let text = "CONFIG t2 24\nIN X AS T2:8x1\nIN IDX_D AS I:2\nIN IDX_U AS I:8\nD = GATHER(X, IDX_D)\nU = GATHER(D, IDX_U)\nR = SUB(U, X)\n";
        let plan = json!({
            "outputs": ["R"],
            "groups": [{"id":"g","kind":"roundtrip_elide","lane":"exact","x":"X","d":"D","u":"U","r":"R"}]
        });
        let (reduced, prov) = apply(text, &opts(), &plan).unwrap();
        assert!(reduced.contains("R = SUB(X, X)"), "{reduced}");
        assert!(!reduced.contains("GATHER"), "{reduced}");
        assert_eq!(prov["groups"][0]["condition"]["kind"], "subspace");
    }

    #[test]
    fn roundtrip_refuses_a_non_gather_chain() {
        let text = "CONFIG t2 24\nIN X AS T2:8x1\nIN K AS T2:8x1\nD = ADD(X, K)\nU = ADD(D, K)\nR = SUB(U, X)\n";
        let plan = json!({
            "outputs": ["R"],
            "groups": [{"id":"g","kind":"roundtrip_elide","lane":"exact","x":"X","d":"D","u":"U","r":"R"}]
        });
        let e = apply(text, &opts(), &plan).unwrap_err();
        assert!(e.to_string().contains("not GATHER(X"), "{e}");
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
    fn precompose_refuses_an_input_or_a_different_first_operand() {
        let as_input = "IN X AS F:2x3\nIN M AS F:3x4\nIN W AS F:4x5\nIN RW AS F:3x5\nY = MATMUL(M, W)\n";
        let plan = json!({
            "outputs": ["Y"],
            "groups": [{"id":"g","kind":"precompose","lane":"acceptance","x":"X","m":"M","w":"W","rw":"RW"}]
        });
        let e = apply(as_input, &opts(), &plan).unwrap_err();
        assert!(e.to_string().contains("not produced"), "{e}");

        let wrong_x = "IN X AS F:2x3\nIN Z AS F:2x3\nIN R AS F:3x4\nIN W AS F:4x5\nIN RW AS F:3x5\nM = MATMUL(Z, R)\nY = MATMUL(M, W)\n";
        let e = apply(wrong_x, &opts(), &plan).unwrap_err();
        assert!(e.to_string().contains("not MATMUL(X"), "{e}");
    }

    #[test]
    fn lane_is_validated_not_echoed() {
        let text = "CONFIG t2 24\nIN X AS T2:4\nIN K2 AS T2:4\nIN K3 AS T2:4\nIN K5 AS T2:4\nY1 = MUL(X, K2)\nY2 = MUL(Y1, K3)\n";
        let group = |lane: Value| {
            json!({"outputs":["Y2"],"groups":[{"id":"g","kind":"phi_scale","lane":lane,"x":"X","a":"K2","b":"K3","c":"K5"}]})
        };
        assert!(apply(text, &opts(), &group(json!("float"))).is_err());
        assert!(apply(text, &opts(), &group(json!("totally_made_up"))).is_err());
        assert!(apply(text, &opts(), &group(Value::Null)).is_err());
        assert!(apply(text, &opts(), &group(json!("acceptance"))).is_err());
    }

    #[test]
    fn unsupported_pass_version_is_refused() {
        let text = "IN X AS F:2\n";
        let plan = json!({"pass_version":"downcast-v0-WRONG","groups":[]});
        let e = apply(text, &opts(), &plan).unwrap_err();
        assert!(e.to_string().contains("pass_version"), "{e}");
    }

    #[test]
    fn original_outputs_are_protected_without_an_outputs_list() {
        // With no `outputs` list, the protected set is the original listing's
        // observable outputs. A consumed intermediate is still DCE'd.
        let text = "CONFIG t2 24\nIN X AS T2:4\nIN K2 AS T2:4\nIN K3 AS T2:4\nIN K5 AS T2:4\nY1 = MUL(X, K2)\nY2 = MUL(Y1, K3)\n";
        let plan = json!({
            "groups": [{"id":"g","kind":"phi_scale","lane":"exact","x":"X","a":"K2","b":"K3","c":"K5"}]
        });
        let (reduced, prov) = apply(text, &opts(), &plan).unwrap();
        let outs: Vec<&str> = prov["outputs"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|o| o.as_str())
            .collect();
        assert_eq!(outs, vec!["Y2"]);
        assert!(reduced.contains("Y2 = MUL(X, K5)"), "{reduced}");
        assert!(!reduced.contains("Y1 ="), "{reduced}");
    }

    #[test]
    fn declared_outputs_pin_an_intermediate() {
        let text = "CONFIG t2 24\nIN X AS T2:4\nIN K2 AS T2:4\nIN K3 AS T2:4\nIN K5 AS T2:4\nY1 = MUL(X, K2)\nY2 = MUL(Y1, K3)\n";
        let plan = json!({
            "outputs": ["Y1"],
            "groups": [{"id":"g","kind":"phi_scale","lane":"exact","x":"X","a":"K2","b":"K3","c":"K5"}]
        });
        let (reduced, _) = apply(text, &opts(), &plan).unwrap();
        assert!(reduced.contains("Y1 = MUL(X, K2)"), "{reduced}");
        assert!(reduced.contains("Y2 = MUL(X, K5)"), "{reduced}");
    }

    #[test]
    fn unknown_group_is_refused() {
        let text = "IN X AS F:2\n";
        let plan = json!({"groups":[{"id":"g","kind":"nope","lane":"exact"}]});
        assert!(apply(text, &opts(), &plan).is_err());
    }

    #[test]
    fn empty_groups_are_refused() {
        let text = "IN X AS F:2\n";
        let plan = json!({"groups":[]});
        let e = apply(text, &opts(), &plan).unwrap_err();
        assert!(e.to_string().contains("no groups"), "{e}");
    }

    #[test]
    fn gate_rejects_a_bad_bound_and_a_shape_change() {
        let text = "IN X AS F:2\nIN K AS F:2\nY = ADD(X, K)\n";
        let payload = crate::payload::feeds_from_json(&json!({"streams": {
            "X": {"kind": "F", "shape": [2], "data": [1.0, 2.0]},
            "K": {"kind": "F", "shape": [2], "data": [3.0, 4.0]}
        }}))
        .unwrap();
        let e = gate(text, text, &opts(), &payload, &["Y".into()], Lane::Acceptance, Some(-1.0))
            .unwrap_err();
        assert!(e.to_string().contains("finite and >= 0"), "{e}");

        let a = JValue::I64(crate::value::array_from_vec(&[2], vec![1i64, 2]).unwrap());
        let b = JValue::I64(crate::value::array_from_vec(&[1, 2], vec![1i64, 2]).unwrap());
        let e = max_abs_diff(&a, &b, None).unwrap_err();
        assert!(e.to_string().contains("shape changed"), "{e}");
    }
}
