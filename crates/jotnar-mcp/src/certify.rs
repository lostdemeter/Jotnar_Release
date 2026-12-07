//! The trust loop, as a tool.
//!
//! certify(listing, payload, outputs) does:
//!   1. assemble + bind                (Jotnar-LAN)
//!   2. layout unification             (Jotnar-LAN)
//!   3. reference interpreter run      (Jotnar-WIT)
//!   4. emit + build each target       (Jotnar-MAC)
//!   5. differential gate: interpreter vs non-FPU, exact for integer programs
//!   6. falsifier + null control       (a gate that cannot say no is not a gate)
//!   7. seal a certificate and verify it with jotnar-lab
//!
//! The result is a listing, its artifacts, and a certificate whose
//! `does_not_prove` names the boundary.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::{json, Map, Value as Json};

use jotnar::asm;
use jotnar::codegen::{self, CompileOptions, Target};
use jotnar::payload::{self, Feeds};
use jotnar::runtime;
use jotnar::value::{Triple, Value};

use jotnar_lab::model as cert;

use crate::capabilities;

use ndarray::{ArrayD, IxDyn};

pub fn sha256_hex(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    h.update(bytes);
    format!("{:x}", h.finalize())
}

fn sanitize(s: &str) -> String {
    s.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect()
}

#[derive(Clone, Copy, Debug)]
enum Wire {
    I64,
    F64,
    F32,
    U8,
    Bool,
    T2,
}

impl Wire {
    fn of(v: &Value) -> Option<Self> {
        match v {
            Value::I64(_) => Some(Wire::I64),
            Value::F64(_) => Some(Wire::F64),
            Value::F32(_) => Some(Wire::F32),
            Value::U8(_) => Some(Wire::U8),
            Value::Bool(_) => Some(Wire::Bool),
            Value::Triple(t) if t.is_t2() => Some(Wire::T2),
            _ => None,
        }
    }

    /// Exact integer planes can be compared byte-for-byte. Floats carry an
    /// agreement class instead.
    fn exact_capable(self) -> bool {
        matches!(self, Wire::I64 | Wire::U8 | Wire::Bool | Wire::T2)
    }
}

fn shape_of(v: &Value) -> Vec<usize> {
    v.shape().unwrap_or_default()
}

fn encode_single(v: &Value) -> Option<Vec<u8>> {
    match v {
        Value::I64(a) => Some(a.iter().flat_map(|x| x.to_le_bytes()).collect()),
        Value::F64(a) => Some(a.iter().flat_map(|x| x.to_le_bytes()).collect()),
        Value::F32(a) => Some(a.iter().flat_map(|x| x.to_le_bytes()).collect()),
        Value::U8(a) => Some(a.iter().copied().collect()),
        Value::Bool(a) => Some(a.iter().map(|&b| b as u8).collect()),
        _ => None,
    }
}

/// The wire a target actually reads/writes. CUDA/HIP/Vulkan store float
/// streams as f32 even when the interpreter reference is f64. The ASCII
/// backends keep the declared width.
fn target_wire(target: Target, w: Wire, f32_lane: bool) -> Wire {
    match target {
        Target::Cuda | Target::Hip | Target::Vulkan => match w {
            Wire::F64 | Wire::F32 => Wire::F32,
            other => other,
        },
        // `CONFIG accept f32` / `CONFIG f_width 32` narrows the scalar Rust
        // wire. Without this the f32 program is handed f64 bytes and exits
        // before the agreement gate can run.
        Target::Rust if f32_lane => match w {
            Wire::F64 | Wire::F32 => Wire::F32,
            other => other,
        },
        _ => w,
    }
}

fn encode_f32(v: &Value) -> Option<Vec<u8>> {
    match v {
        Value::F64(a) => Some(a.iter().flat_map(|x| (*x as f32).to_le_bytes()).collect()),
        Value::F32(a) => Some(a.iter().flat_map(|x| x.to_le_bytes()).collect()),
        _ => None,
    }
}

/// T2 wire order is `s, e, m, z` with widths 1, 4, 4, 1. This matches the
/// non-FPU emitter's argv contract (see `src/codegen/c.rs`).
fn encode_t2(t: &Triple) -> Option<Vec<(&'static str, Vec<u8>)>> {
    let m = t.m.as_ref()?;
    Some(vec![
        ("s", t.s.iter().map(|x| *x as u8).collect()),
        ("e", t.e.iter().flat_map(|x| x.to_le_bytes()).collect()),
        ("m", m.iter().flat_map(|x| x.to_le_bytes()).collect()),
        ("z", t.z.iter().copied().collect()),
    ])
}

fn decode_single(w: Wire, shape: &[usize], bytes: &[u8]) -> Option<Value> {
    let n: usize = shape.iter().product::<usize>().max(1);
    match w {
        Wire::T2 => None,
        Wire::I64 => {
            let data: Vec<i64> = bytes
                .chunks_exact(8)
                .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
                .collect();
            if data.len() != n {
                return None;
            }
            Some(Value::I64(ArrayD::from_shape_vec(IxDyn(shape), data).ok()?))
        }
        Wire::F64 => {
            let data: Vec<f64> = bytes
                .chunks_exact(8)
                .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
                .collect();
            if data.len() != n {
                return None;
            }
            Some(Value::F64(ArrayD::from_shape_vec(IxDyn(shape), data).ok()?))
        }
        Wire::F32 => {
            let data: Vec<f32> = bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            if data.len() != n {
                return None;
            }
            Some(Value::F32(ArrayD::from_shape_vec(IxDyn(shape), data).ok()?))
        }
        Wire::U8 => {
            if bytes.len() != n {
                return None;
            }
            Some(Value::U8(
                ArrayD::from_shape_vec(IxDyn(shape), bytes.to_vec()).ok()?,
            ))
        }
        Wire::Bool => {
            if bytes.len() != n {
                return None;
            }
            let data: Vec<bool> = bytes.iter().map(|&b| b != 0).collect();
            Some(Value::Bool(
                ArrayD::from_shape_vec(IxDyn(shape), data).ok()?,
            ))
        }
    }
}

fn decode_t2(shape: &[usize], s: &[u8], e: &[u8], m: &[u8], z: &[u8]) -> Option<Value> {
    let n: usize = shape.iter().product::<usize>().max(1);
    if s.len() != n || z.len() != n || e.len() != 4 * n || m.len() != 4 * n {
        return None;
    }
    let sv: Vec<i8> = s.iter().map(|x| *x as i8).collect();
    let ev: Vec<i32> = e
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let mv: Vec<i32> = m
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    Triple::from_vecs_opt(shape, sv, ev, z.to_vec(), Some(mv))
        .ok()
        .map(Value::Triple)
}

pub(crate) fn perturb(v: &Value) -> Option<Value> {
    match v {
        Value::I64(a) => Some(Value::I64(a.mapv(|x| x.wrapping_add(1)))),
        Value::F64(a) => Some(Value::F64(a.mapv(|x| x + 1.0))),
        Value::F32(a) => Some(Value::F32(a.mapv(|x| x + 1.0))),
        Value::U8(a) => Some(Value::U8(a.mapv(|x| x.wrapping_add(1)))),
        Value::Bool(a) => Some(Value::Bool(a.mapv(|x| !x))),
        Value::Triple(t) if t.is_t2() => {
            let shape = t.shape();
            let s: Vec<i8> = t.s.iter().copied().collect();
            let mut e: Vec<i32> = t.e.iter().copied().collect();
            let z: Vec<u8> = t.z.iter().copied().collect();
            let m: Option<Vec<i32>> = t.m.as_ref().map(|a| a.iter().copied().collect());
            if let Some(first) = e.first_mut() {
                *first = first.wrapping_add(1);
            }
            Triple::from_vecs_opt(&shape, s, e, z, m)
                .ok()
                .map(Value::Triple)
        }
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// claims: assertions that can fail a certificate
// ---------------------------------------------------------------------------
//
// A claim is a predicate over a produced stream. Two predicates:
//   - `assert_zero`   — exact-lane: every element is exactly zero.
//   - `assert_max_abs` — acceptance: every element is within a declared bound.
// The bound must be declared with its source before the run; a bound fitted to
// the measured residual is refused. Every claim records whether it ran. A claim
// that was not evaluated is `not_tested`; that is never a pass.

#[derive(Clone, Debug)]
pub(crate) struct ClaimSpec {
    pub(crate) id: String,
    pub(crate) stream: String,
    pub(crate) predicate: String,
    pub(crate) expected: Option<Json>,
    pub(crate) subject: Option<String>,
    pub(crate) bound: Option<f64>,
    pub(crate) bound_source: Option<String>,
    pub(crate) derivation: Option<Json>,
}

pub(crate) fn parse_claims(v: &Json) -> Result<Vec<ClaimSpec>, String> {
    let arr = v
        .as_array()
        .ok_or_else(|| "'claims' must be an array".to_string())?;
    let mut out = Vec::new();
    for (i, c) in arr.iter().enumerate() {
        let obj = c
            .as_object()
            .ok_or_else(|| format!("claims[{i}] must be an object"))?;
        let stream = obj
            .get("stream")
            .and_then(|x| x.as_str())
            .ok_or_else(|| format!("claims[{i}]: missing 'stream'"))?
            .to_string();
        let raw_predicate = obj
            .get("predicate")
            .and_then(|x| x.as_str())
            .unwrap_or("assert_zero")
            .to_string();
        let norm = raw_predicate.to_ascii_lowercase().replace('-', "_");
        let (predicate, bound, bound_source, derivation) = match norm.as_str() {
            "assert_zero" | "assertzero" => ("assert_zero".to_string(), None, None, None),
            "assert_max_abs" | "assertmaxabs" | "max_abs" => {
                let bound = obj
                    .get("bound")
                    .and_then(|x| x.as_f64())
                    .ok_or_else(|| {
                        format!("claims[{i}]: assert_max_abs requires a numeric 'bound'")
                    })?;
                if !bound.is_finite() || bound < 0.0 {
                    return Err(format!(
                        "claims[{i}]: assert_max_abs 'bound' must be finite and >= 0"
                    ));
                }
                let source = obj
                    .get("bound_source")
                    .and_then(|x| x.as_str())
                    .filter(|s| !s.trim().is_empty())
                    .ok_or_else(|| {
                        format!(
                            "claims[{i}]: assert_max_abs requires 'bound_source'; a bound fitted to the measured residual is not admissible"
                        )
                    })?
                    .to_string();
                (
                    "assert_max_abs".to_string(),
                    Some(bound),
                    Some(source),
                    obj.get("derivation").cloned(),
                )
            }
            _ => {
                return Err(format!(
                    "claims[{i}]: unknown predicate '{raw_predicate}'; supported: assert_zero, assert_max_abs"
                ))
            }
        };
        let id = obj
            .get("id")
            .and_then(|x| x.as_str())
            .map(|s| s.to_string())
            .unwrap_or_else(|| format!("claim_{i}"));
        out.push(ClaimSpec {
            id,
            stream,
            predicate,
            expected: obj.get("expected").cloned(),
            subject: obj
                .get("subject")
                .and_then(|x| x.as_str())
                .map(|s| s.to_string()),
            bound,
            bound_source,
            derivation,
        });
    }
    Ok(out)
}

pub(crate) struct ZeroReport {
    pub(crate) total: usize,
    pub(crate) nonzero: usize,
    pub(crate) first_nonzero: Option<Json>,
}

/// Exact zero test. T/T2 zero is the canonical zero flag (`z != 0`); integer
/// kinds test against zero; float bits test against `0.0` (`-0.0` is zero).
pub(crate) fn zero_report(v: &Value, m_bits: i64) -> Option<ZeroReport> {
    let mut total = 0usize;
    let mut nonzero = 0usize;
    let mut first: Option<Json> = None;
    match v {
        Value::Triple(t) => {
            for (i, &z) in t.z.iter().enumerate() {
                total += 1;
                if z == 0 {
                    nonzero += 1;
                    if first.is_none() {
                        let decoded = if t.is_t2() {
                            jotnar::t2::decode_array(t, m_bits)
                                .ok()
                                .and_then(|d| d.iter().nth(i).copied())
                        } else {
                            None
                        };
                        first = Some(json!({
                            "index": i,
                            "plane": null,
                            "raw": {"s": t.s.iter().nth(i), "e": t.e.iter().nth(i),
                                     "m": t.m.as_ref().and_then(|m| m.iter().nth(i)), "z": z},
                            "decoded": decoded,
                        }));
                    }
                }
            }
        }
        Value::I64(a) => {
            for (i, &x) in a.iter().enumerate() {
                total += 1;
                if x != 0 {
                    nonzero += 1;
                    if first.is_none() {
                        first = Some(json!({"index": i, "plane": null, "raw": x, "decoded": x}));
                    }
                }
            }
        }
        Value::U8(a) => {
            for (i, &x) in a.iter().enumerate() {
                total += 1;
                if x != 0 {
                    nonzero += 1;
                    if first.is_none() {
                        first = Some(json!({"index": i, "plane": null, "raw": x, "decoded": x}));
                    }
                }
            }
        }
        Value::Bool(a) => {
            for (i, &x) in a.iter().enumerate() {
                total += 1;
                if x {
                    nonzero += 1;
                    if first.is_none() {
                        first =
                            Some(json!({"index": i, "plane": null, "raw": x, "decoded": x as u8}));
                    }
                }
            }
        }
        Value::F64(a) => {
            for (i, &x) in a.iter().enumerate() {
                total += 1;
                if x != 0.0 {
                    nonzero += 1;
                    if first.is_none() {
                        first = Some(json!({"index": i, "plane": null, "raw": x, "decoded": x}));
                    }
                }
            }
        }
        Value::F32(a) => {
            for (i, &x) in a.iter().enumerate() {
                total += 1;
                if x != 0.0 {
                    nonzero += 1;
                    if first.is_none() {
                        first =
                            Some(json!({"index": i, "plane": null, "raw": x, "decoded": x as f64}));
                    }
                }
            }
        }
        Value::None => return None,
        Value::Shape(_, _) => return None,
    }
    Some(ZeroReport {
        total,
        nonzero,
        first_nonzero: first,
    })
}

pub(crate) struct AbsReport {
    pub(crate) total: usize,
    pub(crate) max_abs: f64,
    pub(crate) over_count: usize,
    pub(crate) first_over: Option<Json>,
}

/// Acceptance measure: the largest absolute element, and how many exceed the
/// declared bound. T2 is decoded with the trusted codec; a frozen `T` stream
/// has no exact bound test here and is `not_tested`.
pub(crate) fn max_abs_report(v: &Value, m_bits: i64, bound: f64) -> Option<AbsReport> {
    let mut total = 0usize;
    let mut max_abs = 0.0f64;
    let mut over = 0usize;
    let mut first: Option<Json> = None;
    let mut visit = |i: usize, x: f64| {
        total += 1;
        let a = if x.is_finite() {
            x.abs()
        } else {
            f64::INFINITY
        };
        if a > max_abs {
            max_abs = a;
        }
        if a > bound {
            over += 1;
            if first.is_none() {
                first = Some(json!({
                    "index": i, "value": x, "abs": a, "bound": bound
                }));
            }
        }
    };
    match v {
        Value::Triple(t) if t.is_t2() => {
            let decoded = jotnar::t2::decode_array(t, m_bits).ok()?;
            for (i, &x) in decoded.iter().enumerate() {
                visit(i, x);
            }
        }
        Value::Triple(_) => return None,
        Value::I64(a) => {
            for (i, &x) in a.iter().enumerate() {
                visit(i, x as f64);
            }
        }
        Value::U8(a) => {
            for (i, &x) in a.iter().enumerate() {
                visit(i, x as f64);
            }
        }
        Value::Bool(a) => {
            for (i, &x) in a.iter().enumerate() {
                visit(i, if x { 1.0 } else { 0.0 });
            }
        }
        Value::F64(a) => {
            for (i, &x) in a.iter().enumerate() {
                visit(i, x);
            }
        }
        Value::F32(a) => {
            for (i, &x) in a.iter().enumerate() {
                visit(i, x as f64);
            }
        }
        Value::None => return None,
        Value::Shape(_, _) => return None,
    }
    Some(AbsReport {
        total,
        max_abs,
        over_count: over,
        first_over: first,
    })
}

/// Evaluate claims against the gated outputs. `source` names where the values
/// came from (the emitted target, or the interpreter when parity was off).
pub(crate) fn evaluate_claims(
    specs: &[ClaimSpec],
    outputs: &Feeds,
    m_bits: i64,
    source: &str,
) -> Vec<Json> {
    let mut rows = Vec::new();
    for spec in specs {
        let mut row = json!({
            "id": spec.id.clone(),
            "stream": spec.stream.clone(),
            "predicate": spec.predicate.clone(),
            "expected": spec.expected.clone().unwrap_or_else(|| json!(0)),
            "subject": spec.subject.clone(),
            "gate": spec.predicate.clone(),
            "can_say_no": true,
            "evaluated_against": source,
        });
        if spec.predicate == "assert_max_abs" {
            let bound = spec.bound.unwrap_or(f64::NAN);
            row["expected"] = json!(bound);
            row["bound"] = json!(bound);
            row["bound_source"] = spec
                .bound_source
                .clone()
                .map(Json::String)
                .unwrap_or(Json::Null);
            row["derivation"] = spec.derivation.clone().unwrap_or(Json::Null);
            match outputs.get(&spec.stream) {
                None => {
                    row["status"] = json!("not_tested");
                    row["reason"] = json!(format!(
                        "stream '{}' was not produced by the evaluated surface ('{}')",
                        spec.stream, source
                    ));
                    row["total"] = Json::Null;
                    row["max_abs"] = Json::Null;
                    row["over_count"] = Json::Null;
                    row["first_over"] = Json::Null;
                }
                Some(value) => match max_abs_report(value, m_bits, bound) {
                    None => {
                        row["status"] = json!("not_tested");
                        row["reason"] =
                            json!("stream is empty or has no absolute-bound test for its kind");
                        row["total"] = Json::Null;
                        row["max_abs"] = Json::Null;
                        row["over_count"] = Json::Null;
                        row["first_over"] = Json::Null;
                    }
                    Some(rep) => {
                        row["status"] = json!(if rep.over_count == 0 { "pass" } else { "fail" });
                        row["total"] = json!(rep.total);
                        row["max_abs"] = json!(rep.max_abs);
                        row["over_count"] = json!(rep.over_count);
                        row["first_over"] = rep.first_over.clone().unwrap_or(Json::Null);
                    }
                },
            }
            rows.push(row);
            continue;
        }
        match outputs.get(&spec.stream) {
            None => {
                row["status"] = json!("not_tested");
                row["reason"] = json!(format!(
                    "stream '{}' was not produced by the evaluated surface ('{}')",
                    spec.stream, source
                ));
                row["total"] = Json::Null;
                row["nonzero"] = Json::Null;
                row["first_nonzero"] = Json::Null;
            }
            Some(value) => match zero_report(value, m_bits) {
                None => {
                    row["status"] = json!("not_tested");
                    row["reason"] = json!("stream is empty or has no exact zero test for its kind");
                    row["total"] = Json::Null;
                    row["nonzero"] = Json::Null;
                    row["first_nonzero"] = Json::Null;
                }
                Some(rep) => {
                    row["status"] = json!(if rep.nonzero == 0 { "pass" } else { "fail" });
                    row["total"] = json!(rep.total);
                    row["nonzero"] = json!(rep.nonzero);
                    row["first_nonzero"] = rep.first_nonzero.clone().unwrap_or(Json::Null);
                }
            },
        }
        rows.push(row);
    }
    rows
}

fn claim_summary(rows: &[Json], source: &str) -> Json {
    let mut ran = Vec::new();
    let mut not_run = Vec::new();
    let mut passed = 0usize;
    let mut failed = 0usize;
    let mut not_tested = 0usize;
    for r in rows {
        let id = r["id"].as_str().unwrap_or("");
        match r["status"].as_str().unwrap_or("") {
            "pass" => {
                passed += 1;
                ran.push(id.to_string());
            }
            "fail" => {
                failed += 1;
                ran.push(id.to_string());
            }
            _ => {
                not_tested += 1;
                not_run.push(id.to_string());
            }
        }
    }
    json!({
        "declared": rows.len(),
        "evaluated": ran.len(),
        "passed": passed,
        "failed": failed,
        "not_tested": not_tested,
        "evaluated_against": source,
        "ran": ran,
        "not_run": not_run,
    })
}

// ---------------------------------------------------------------------------
// B3 structural scale
// ---------------------------------------------------------------------------

fn min_abs_value(v: &Value, m_bits: i64) -> Option<f64> {
    let mut min = f64::INFINITY;
    let mut take = |x: f64| {
        if x.is_finite() && x != 0.0 {
            let a = x.abs();
            if a < min {
                min = a;
            }
        }
    };
    match v {
        Value::Triple(t) if t.is_t2() => {
            let d = jotnar::t2::decode_array(t, m_bits).ok()?;
            for &x in d.iter() {
                take(x);
            }
        }
        Value::Triple(_) => return None,
        Value::F64(a) => {
            for &x in a.iter() {
                take(x);
            }
        }
        Value::F32(a) => {
            for &x in a.iter() {
                take(x as f64);
            }
        }
        Value::I64(a) => {
            for &x in a.iter() {
                take(x as f64);
            }
        }
        Value::U8(a) => {
            for &x in a.iter() {
                take(x as f64);
            }
        }
        Value::Bool(a) => {
            for &x in a.iter() {
                take(if x { 1.0 } else { 0.0 });
            }
        }
        Value::None => return None,
        Value::Shape(_, _) => return None,
    }
    if min.is_finite() && min > 0.0 {
        Some(min)
    } else {
        None
    }
}

pub(crate) fn max_abs_value(v: &Value, m_bits: i64) -> Option<f64> {
    let mut max = 0.0f64;
    let mut take = |x: f64| {
        if x.is_finite() {
            let a = x.abs();
            if a > max {
                max = a;
            }
        }
    };
    match v {
        Value::Triple(t) if t.is_t2() => {
            let d = jotnar::t2::decode_array(t, m_bits).ok()?;
            for &x in d.iter() {
                take(x);
            }
        }
        Value::Triple(_) => return None,
        Value::F64(a) => {
            for &x in a.iter() {
                take(x);
            }
        }
        Value::F32(a) => {
            for &x in a.iter() {
                take(x as f64);
            }
        }
        Value::I64(a) => {
            for &x in a.iter() {
                take(x as f64);
            }
        }
        Value::U8(a) => {
            for &x in a.iter() {
                take(x as f64);
            }
        }
        Value::Bool(a) => {
            for &x in a.iter() {
                take(if x { 1.0 } else { 0.0 });
            }
        }
        Value::None => return None,
        Value::Shape(_, _) => return None,
    }
    Some(max)
}

/// Forward structural estimate: one rung at each bridge-quantized op's own
/// output magnitude, summed. This is tighter than `n * rung * max_output`
/// (which uses the largest scale for every op) and still an upper bound on the
/// per-op rounding contributions before amplification.
fn bridge_error_estimate(
    bound: &jotnar::ir::BoundProgram,
    reference: &Feeds,
    m_bits: i64,
    t2: bool,
) -> f64 {
    if !t2 {
        return 0.0;
    }
    let rung = 1.618033988749895f64.powf(1.0 / 512.0) - 1.0;
    let mut sum = 0.0f64;
    for ins in &bound.instrs {
        if capabilities::residual_class(&ins.mn, capabilities::KindClass::T2) != "bridge_quantized"
        {
            continue;
        }
        let mut op_max = 0.0f64;
        for out in &ins.outs {
            if let Some(v) = reference.get(out) {
                if let Some(m) = max_abs_value(v, m_bits) {
                    if m > op_max {
                        op_max = m;
                    }
                }
            }
        }
        sum += rung * op_max;
    }
    sum
}

/// Add `delta` to the first element of a stream, preserving kind and shape.
/// Used by the chain bound falsifier: the right side is moved by 1.5 x bound so
/// the measured difference crosses the bound without a huge arbitrary error.
pub(crate) fn add_first_abs(v: &Value, delta: f64, m_bits: i64) -> Option<Value> {
    match v {
        Value::Triple(t) if t.is_t2() => {
            let shape = t.shape();
            if t.numel() == 0 {
                return None;
            }
            let decoded = jotnar::t2::decode_array(t, m_bits).ok()?;
            let old = *decoded.iter().next()?;
            let new = old + delta;
            let e_first = t.e.iter().next().copied().unwrap_or(32768);
            let d = jotnar::t2::encode_at(new, m_bits, e_first)
                .unwrap_or_else(|_| jotnar::t2::encode(new, m_bits));
            let mut s: Vec<i8> = t.s.iter().copied().collect();
            let mut e: Vec<i32> = t.e.iter().copied().collect();
            let mut m: Vec<i32> = t.m.as_ref()?.iter().copied().collect();
            let mut z: Vec<u8> = t.z.iter().copied().collect();
            s[0] = d.s;
            e[0] = d.e;
            m[0] = d.m;
            z[0] = d.z;
            Triple::from_vecs_opt(&shape, s, e, z, Some(m))
                .ok()
                .map(Value::Triple)
        }
        Value::I64(a) => {
            let mut v: Vec<i64> = a.iter().copied().collect();
            if v.is_empty() {
                return None;
            }
            v[0] = v[0].wrapping_add(delta as i64);
            ArrayD::from_shape_vec(IxDyn(&a.shape()), v)
                .ok()
                .map(Value::I64)
        }
        Value::U8(a) => {
            let mut v: Vec<u8> = a.iter().copied().collect();
            if v.is_empty() {
                return None;
            }
            v[0] = v[0].saturating_add(delta as u8);
            ArrayD::from_shape_vec(IxDyn(&a.shape()), v)
                .ok()
                .map(Value::U8)
        }
        Value::F64(a) => {
            let mut v: Vec<f64> = a.iter().copied().collect();
            if v.is_empty() {
                return None;
            }
            v[0] += delta;
            ArrayD::from_shape_vec(IxDyn(&a.shape()), v)
                .ok()
                .map(Value::F64)
        }
        Value::F32(a) => {
            let mut v: Vec<f32> = a.iter().copied().collect();
            if v.is_empty() {
                return None;
            }
            v[0] += delta as f32;
            ArrayD::from_shape_vec(IxDyn(&a.shape()), v)
                .ok()
                .map(Value::F32)
        }
        Value::Bool(a) => {
            let mut v: Vec<bool> = a.iter().copied().collect();
            if v.is_empty() {
                return None;
            }
            v[0] = true;
            ArrayD::from_shape_vec(IxDyn(&a.shape()), v)
                .ok()
                .map(Value::Bool)
        }
        _ => None,
    }
}

/// Replace the first element of a stream with `delta`, preserving its kind and
/// shape. Used by the bound falsifier: the corrupted stream must exceed the
/// declared `assert_max_abs` bound.
pub(crate) fn corrupt_first_abs(v: &Value, delta: f64, m_bits: i64) -> Option<Value> {
    match v {
        Value::Triple(t) if t.is_t2() => {
            let shape = t.shape();
            if t.numel() == 0 {
                return None;
            }
            let mut s: Vec<i8> = t.s.iter().copied().collect();
            let mut e: Vec<i32> = t.e.iter().copied().collect();
            let mut m: Vec<i32> = t.m.as_ref()?.iter().copied().collect();
            let mut z: Vec<u8> = t.z.iter().copied().collect();
            let d = jotnar::t2::encode(delta, m_bits);
            s[0] = d.s;
            e[0] = d.e;
            m[0] = d.m;
            z[0] = d.z;
            Triple::from_vecs_opt(&shape, s, e, z, Some(m))
                .ok()
                .map(Value::Triple)
        }
        Value::I64(a) => {
            let mut v: Vec<i64> = a.iter().copied().collect();
            if v.is_empty() {
                return None;
            }
            v[0] = delta as i64;
            ArrayD::from_shape_vec(IxDyn(&a.shape()), v)
                .ok()
                .map(Value::I64)
        }
        Value::U8(a) => {
            let mut v: Vec<u8> = a.iter().copied().collect();
            if v.is_empty() {
                return None;
            }
            v[0] = delta as u8;
            ArrayD::from_shape_vec(IxDyn(&a.shape()), v)
                .ok()
                .map(Value::U8)
        }
        Value::F64(a) => {
            let mut v: Vec<f64> = a.iter().copied().collect();
            if v.is_empty() {
                return None;
            }
            v[0] = delta;
            ArrayD::from_shape_vec(IxDyn(&a.shape()), v)
                .ok()
                .map(Value::F64)
        }
        Value::F32(a) => {
            let mut v: Vec<f32> = a.iter().copied().collect();
            if v.is_empty() {
                return None;
            }
            v[0] = delta as f32;
            ArrayD::from_shape_vec(IxDyn(&a.shape()), v)
                .ok()
                .map(Value::F32)
        }
        Value::Bool(a) => {
            let mut v: Vec<bool> = a.iter().copied().collect();
            if v.is_empty() {
                return None;
            }
            v[0] = true;
            ArrayD::from_shape_vec(IxDyn(&a.shape()), v)
                .ok()
                .map(Value::Bool)
        }
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// agreement: a float claim that is not exactness
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub(crate) struct AgreementSpec {
    pub(crate) output: String,
    pub(crate) label: String,
    pub(crate) corr_min: Option<f64>,
    pub(crate) max_abs: Option<f64>,
    pub(crate) mean_abs: Option<f64>,
}

pub(crate) fn parse_agreement(v: &Json) -> Result<Vec<AgreementSpec>, String> {
    let obj = v
        .as_object()
        .ok_or_else(|| "'agreement' must be an object keyed by output stream".to_string())?;
    let mut out = Vec::new();
    for (name, spec) in obj {
        let corr_min = spec.get("corr_min").and_then(|x| x.as_f64());
        let max_abs = spec.get("max_abs").and_then(|x| x.as_f64());
        let mean_abs = spec.get("mean_abs").and_then(|x| x.as_f64());
        if corr_min.is_none() && max_abs.is_none() && mean_abs.is_none() {
            return Err(format!(
                "agreement '{name}': declare at least one of corr_min, max_abs, mean_abs"
            ));
        }
        out.push(AgreementSpec {
            output: name.clone(),
            label: spec
                .get("label")
                .and_then(|x| x.as_str())
                .unwrap_or("reference")
                .to_string(),
            corr_min,
            max_abs,
            mean_abs,
        });
    }
    if out.is_empty() {
        return Err("'agreement' is empty".into());
    }
    Ok(out)
}

fn as_f64_vec(v: &Value) -> Option<Vec<f64>> {
    match v {
        Value::F64(a) => Some(a.iter().copied().collect()),
        Value::F32(a) => Some(a.iter().map(|x| *x as f64).collect()),
        _ => None,
    }
}

/// Pearson correlation, max absolute error, mean absolute error.
pub(crate) fn stats(got: &[f64], reference: &[f64]) -> Option<(f64, f64, f64)> {
    if got.len() != reference.len() || got.is_empty() {
        return None;
    }
    let n = got.len() as f64;
    let mg = got.iter().sum::<f64>() / n;
    let mr = reference.iter().sum::<f64>() / n;
    let vg: f64 = got.iter().map(|x| (x - mg).powi(2)).sum();
    let vr: f64 = reference.iter().map(|x| (x - mr).powi(2)).sum();
    let corr = if vg == 0.0 || vr == 0.0 {
        if got == reference {
            1.0
        } else {
            0.0
        }
    } else {
        let cov: f64 = got
            .iter()
            .zip(reference)
            .map(|(a, b)| (a - mg) * (b - mr))
            .sum();
        cov / (vg.sqrt() * vr.sqrt())
    };
    let max_abs = got
        .iter()
        .zip(reference)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    let mean_abs = got
        .iter()
        .zip(reference)
        .map(|(a, b)| (a - b).abs())
        .sum::<f64>()
        / n;
    Some((corr, max_abs, mean_abs))
}

pub(crate) fn agreement_ok(spec: &AgreementSpec, corr: f64, max_abs: f64, mean_abs: f64) -> bool {
    spec.corr_min.map(|b| corr >= b).unwrap_or(true)
        && spec.max_abs.map(|b| max_abs <= b).unwrap_or(true)
        && spec.mean_abs.map(|b| mean_abs <= b).unwrap_or(true)
}

struct AgreementResult {
    target: Target,
    rows: Vec<Json>,
    samples: Vec<(String, Vec<f64>, Vec<f64>)>,
    all_pass: bool,
    proves: Vec<String>,
    trace: String,
    output_files: Vec<PathBuf>,
    /// The executed artifact's outputs, used to evaluate claims against the
    /// realized computation rather than a restatement of it.
    got: Feeds,
}

fn agreement_gate(
    emitted: &[Emitted],
    feeds: &Feeds,
    reference: &Feeds,
    specs: &[AgreementSpec],
    dir: &Path,
) -> Result<AgreementResult, String> {
    let has_float_output = |e: &Emitted| {
        e.art.source_outputs.iter().any(|n| {
            reference
                .get(n)
                .map(|v| matches!(Wire::of(v), Some(Wire::F64 | Wire::F32)))
                .unwrap_or(false)
        })
    };
    // Prefer CUDA when it was emitted: the point of the target-aware gate is
    // to execute the GPU artifact, not a fallback C build.
    let target = emitted
        .iter()
        .find(|e| e.target == Target::Cuda && has_float_output(e))
        .or_else(|| emitted.iter().find(|e| has_float_output(e)))
        .ok_or_else(|| "agreement: no emitted target has a float output".to_string())?;

    let (got, output_files) = run_emitted(target, feeds, reference, dir, "agreement")?;
    let mut rows = Vec::new();
    let mut samples = Vec::new();
    let mut all_pass = true;
    let mut proves = Vec::new();

    for spec in specs {
        let g = got
            .get(&spec.output)
            .ok_or_else(|| format!("agreement: output '{}' was not produced", spec.output))?;
        let r = reference
            .get(&spec.output)
            .ok_or_else(|| format!("agreement: reference is missing '{}'", spec.output))?;
        let gv = as_f64_vec(g)
            .ok_or_else(|| format!("agreement: '{}' is not a float stream", spec.output))?;
        let rv = as_f64_vec(r).ok_or_else(|| {
            format!(
                "agreement: reference '{}' is not a float stream",
                spec.output
            )
        })?;
        let (corr, max_abs, mean_abs) = stats(&gv, &rv).ok_or_else(|| {
            format!(
                "agreement: '{}' has a different length from the reference",
                spec.output
            )
        })?;
        let pass = agreement_ok(spec, corr, max_abs, mean_abs);
        if !pass {
            all_pass = false;
        }
        proves.push(format!(
            "the {} artifact '{}' agrees with {} within the declared bounds (corr={corr:.6}, max_abs={max_abs:.3e}, mean_abs={mean_abs:.3e})",
            target.target.as_str(), spec.output, spec.label
        ));
        rows.push(json!({
            "stream": spec.output,
            "target": target.target.as_str(),
            "label": spec.label,
            "corr": corr,
            "max_abs": max_abs,
            "mean_abs": mean_abs,
            "bounds": {
                "corr_min": spec.corr_min,
                "max_abs": spec.max_abs,
                "mean_abs": spec.mean_abs
            },
            "pass": pass
        }));
        samples.push((spec.output.clone(), gv, rv));
    }

    let trace = rows
        .iter()
        .map(|r| {
            format!(
                "{}: corr={:.6} max_abs={:.3e} mean_abs={:.3e} pass={}",
                r["stream"].as_str().unwrap_or(""),
                r["corr"].as_f64().unwrap_or(f64::NAN),
                r["max_abs"].as_f64().unwrap_or(f64::NAN),
                r["mean_abs"].as_f64().unwrap_or(f64::NAN),
                r["pass"].as_bool().unwrap_or(false)
            )
        })
        .collect::<Vec<_>>()
        .join("; ");

    Ok(AgreementResult {
        target: target.target,
        rows,
        samples,
        all_pass,
        proves,
        trace,
        output_files,
        got,
    })
}

fn agreement_falsifier(
    spec: &AgreementSpec,
    sample: &(String, Vec<f64>, Vec<f64>),
) -> cert::Falsifier {
    let (name, got, reference) = sample;
    let only_corr = spec.max_abs.is_none() && spec.mean_abs.is_none();
    let corrupt: Vec<f64> = if only_corr {
        got.iter().rev().copied().collect()
    } else {
        let delta = spec.max_abs.unwrap_or(1.0) * 2.0 + 1.0;
        got.iter().map(|x| x + delta).collect()
    };
    let (corr, max_abs, mean_abs) =
        stats(&corrupt, reference).unwrap_or((0.0, f64::INFINITY, f64::INFINITY));
    let caught = !agreement_ok(spec, corr, max_abs, mean_abs);
    cert::Falsifier {
        corruption: if only_corr {
            format!("output '{name}' reversed")
        } else {
            format!("output '{name}' shifted beyond max_abs")
        },
        expected: "fail".into(),
        actual: if caught { "fail".into() } else { "pass".into() },
        caught_by: "agreement bounds".into(),
        not_caught: !caught,
    }
}

struct Emitted {
    target: Target,
    source: PathBuf,
    exe: PathBuf,
    manifest: PathBuf,
    art: codegen::Artifact,
}

/// Emit a listing to one target and compile it. Never hand-edit the result.
fn emit_target(
    stem: &str,
    text: &str,
    feeds: &Feeds,
    outputs: &[String],
    target: Target,
    dir: &Path,
) -> Result<Emitted, String> {
    let opts = CompileOptions {
        target,
        outputs: outputs.to_vec(),
        asm: crate::asm_opts(dir),
        use_fp16: false,
    };
    let art = codegen::compile_program(text, &opts, feeds.clone()).map_err(|e| e.to_string())?;
    let exe = codegen::build(&art.source, dir, stem, target).map_err(|e| e.to_string())?;
    let ext = match target {
        Target::Rust => "rs",
        Target::Cuda => "cu",
        Target::Hip => "hip",
        _ => "c",
    };
    let source = dir.join(format!("{stem}.{ext}"));
    let manifest = dir.join(format!("{stem}.manifest.json"));

    let mut shapes = Map::new();
    for (src, san) in art.source_inputs.iter().zip(&art.inputs) {
        if let Some(si) = art.streams.get(san) {
            shapes.insert(src.clone(), json!(si.shape));
        }
    }
    for (src, san) in art.source_outputs.iter().zip(&art.outputs) {
        if let Some(si) = art.streams.get(san) {
            shapes.insert(src.clone(), json!(si.shape));
        }
    }
    let manifest_json = json!({
        "target": target.as_str(),
        "dtype": if art.config.get_i64("t2").is_some() {
            "t2"
        } else if target == Target::Rust && art.config.get("accept") == Some("f32") {
            "f32"
        } else {
            target.dtype()
        },
        "inputs": art.source_inputs,
        "outputs": art.source_outputs,
        "shapes": shapes,
        "argv": art.n_argv,
        "warm_frame": art.warm_frame,
        "executable": exe.file_name().map(|x| x.to_string_lossy().into_owned()).unwrap_or_default(),
    });
    std::fs::write(
        &manifest,
        serde_json::to_string_pretty(&manifest_json).unwrap_or_default(),
    )
    .map_err(|e| format!("cannot write {}: {e}", manifest.display()))?;

    Ok(Emitted {
        target,
        source,
        exe,
        manifest,
        art,
    })
}

/// Write one input stream. T2 expands to four plane files in `s, e, m, z`
/// order; every other kind is one file.
fn write_input(
    dir: &Path,
    tag: &str,
    name: &str,
    v: &Value,
    w: Wire,
) -> Result<Vec<PathBuf>, String> {
    match w {
        Wire::T2 => {
            let Value::Triple(t) = v else {
                return Err(format!("input '{name}': not a triple"));
            };
            let planes =
                encode_t2(t).ok_or_else(|| format!("input '{name}': T2 stream has no m plane"))?;
            let mut paths = Vec::new();
            for (comp, bytes) in planes {
                let p = dir.join(format!("{tag}.in.{}.{}.bin", sanitize(name), comp));
                std::fs::write(&p, &bytes)
                    .map_err(|e| format!("cannot write {}: {e}", p.display()))?;
                paths.push(p);
            }
            Ok(paths)
        }
        Wire::F32 => {
            let bytes = encode_f32(v).ok_or_else(|| {
                format!("input '{name}': kind is not supported by the f32 target")
            })?;
            let p = dir.join(format!("{tag}.in.{}.bin", sanitize(name)));
            std::fs::write(&p, &bytes).map_err(|e| format!("cannot write {}: {e}", p.display()))?;
            Ok(vec![p])
        }
        _ => {
            let bytes = encode_single(v).ok_or_else(|| {
                format!("input '{name}': kind is not supported by the parity gate")
            })?;
            let p = dir.join(format!("{tag}.in.{}.bin", sanitize(name)));
            std::fs::write(&p, &bytes).map_err(|e| format!("cannot write {}: {e}", p.display()))?;
            Ok(vec![p])
        }
    }
}

fn output_paths(dir: &Path, tag: &str, name: &str, w: Wire) -> Vec<PathBuf> {
    match w {
        Wire::T2 => ["s", "e", "m", "z"]
            .iter()
            .map(|c| dir.join(format!("{tag}.out.{}.{}.bin", sanitize(name), c)))
            .collect(),
        _ => vec![dir.join(format!("{tag}.out.{}.bin", sanitize(name)))],
    }
}

fn read_output(paths: &[PathBuf], name: &str, w: Wire, shape: &[usize]) -> Result<Value, String> {
    let read = |p: &Path| std::fs::read(p).map_err(|e| format!("read {}: {e}", p.display()));
    match w {
        Wire::T2 => {
            if paths.len() != 4 {
                return Err(format!("output '{name}': T2 needs four plane files"));
            }
            let s = read(&paths[0])?;
            let e = read(&paths[1])?;
            let m = read(&paths[2])?;
            let z = read(&paths[3])?;
            decode_t2(shape, &s, &e, &m, &z).ok_or_else(|| {
                format!("output '{name}': emitted T2 planes do not decode to {shape:?}")
            })
        }
        _ => {
            let bytes = read(&paths[0])?;
            decode_single(w, shape, &bytes)
                .ok_or_else(|| format!("output '{name}': emitted bytes do not decode to {shape:?}"))
        }
    }
}

/// Run an emitted artifact using the argv contract: inputs in order, then
/// outputs. Decode the output files against the interpreter's kinds and shapes.
fn run_emitted(
    e: &Emitted,
    feeds: &Feeds,
    reference: &Feeds,
    dir: &Path,
    tag: &str,
) -> Result<(Feeds, Vec<PathBuf>), String> {
    let mut argv: Vec<PathBuf> = Vec::new();
    let f32_lane = e.target == Target::Rust && e.art.config.get("accept") == Some("f32");
    for name in &e.art.source_inputs {
        let v = feeds
            .get(name)
            .ok_or_else(|| format!("payload missing input '{name}'"))?;
        let w = Wire::of(v).ok_or_else(|| {
            format!(
                "input '{name}': kind is not supported by the {} target",
                e.target.as_str()
            )
        })?;
        argv.extend(write_input(
            dir,
            tag,
            name,
            v,
            target_wire(e.target, w, f32_lane),
        )?);
    }

    let mut out_specs = Vec::new();
    for name in &e.art.source_outputs {
        let refv = reference
            .get(name)
            .ok_or_else(|| format!("no interpreter reference for output '{name}'"))?;
        let w = Wire::of(refv).ok_or_else(|| {
            format!("output '{name}': kind is not supported by the binary parity gate")
        })?;
        let w = target_wire(e.target, w, f32_lane);
        let shape = shape_of(refv);
        let paths = output_paths(dir, tag, name, w);
        argv.extend(paths.iter().cloned());
        out_specs.push((name.clone(), w, shape, paths));
    }

    let status = Command::new(&e.exe)
        .args(&argv)
        .status()
        .map_err(|err| format!("run {}: {err}", e.exe.display()))?;
    if !status.success() {
        return Err(format!(
            "emitted {} program exited with {status}",
            e.target.as_str()
        ));
    }

    let mut got = BTreeMap::new();
    let mut files = Vec::new();
    for (name, w, shape, paths) in out_specs {
        let v = read_output(&paths, &name, w, &shape)?;
        got.insert(name, v);
        files.extend(paths);
    }
    Ok((got, files))
}

struct Parity {
    target: Target,
    exact: bool,
    exact_capable: bool,
    rows: Vec<Json>,
    output_files: Vec<PathBuf>,
    /// The executed artifact's outputs, used to evaluate claims against the
    /// realized computation.
    got: Feeds,
    /// First output stream/element that differs, when parity fails.
    first_mismatch: Option<Json>,
    /// First instruction whose output diverges, found by re-emitting every
    /// intermediate stream. Optional: the trace build can fail independently.
    first_divergence: Option<Json>,
}

/// Compare two streams element-by-element and name the first difference.
fn first_mismatch(a: &Value, b: &Value, m_bits: i64) -> Option<Json> {
    if shape_of(a) != shape_of(b) {
        return Some(json!({
            "index": null,
            "plane": null,
            "detail": format!("shape {:?} vs {:?}", shape_of(a), shape_of(b)),
        }));
    }
    match (a, b) {
        (Value::Triple(ta), Value::Triple(tb)) if ta.is_t2() && tb.is_t2() => {
            let planes: [(&str, Vec<i64>, Vec<i64>); 4] = [
                (
                    "s",
                    ta.s.iter().map(|x| *x as i64).collect(),
                    tb.s.iter().map(|x| *x as i64).collect(),
                ),
                (
                    "e",
                    ta.e.iter().map(|x| *x as i64).collect(),
                    tb.e.iter().map(|x| *x as i64).collect(),
                ),
                (
                    "m",
                    ta.m.as_ref()?.iter().map(|x| *x as i64).collect(),
                    tb.m.as_ref()?.iter().map(|x| *x as i64).collect(),
                ),
                (
                    "z",
                    ta.z.iter().map(|x| *x as i64).collect(),
                    tb.z.iter().map(|x| *x as i64).collect(),
                ),
            ];
            for (plane, av, bv) in planes {
                for (i, (x, y)) in av.iter().zip(bv.iter()).enumerate() {
                    if x != y {
                        let da = jotnar::t2::decode_array(ta, m_bits).ok();
                        let db = jotnar::t2::decode_array(tb, m_bits).ok();
                        return Some(json!({
                            "index": i,
                            "plane": plane,
                            "interpreter": da.as_ref().map(|v| v.iter().nth(i).copied()),
                            "artifact": db.as_ref().map(|v| v.iter().nth(i).copied()),
                            "interpreter_plane": x,
                            "artifact_plane": y,
                        }));
                    }
                }
            }
            None
        }
        (Value::F64(x), Value::F64(y)) => {
            for (i, (a, b)) in x.iter().zip(y.iter()).enumerate() {
                if a.to_bits() != b.to_bits() {
                    return Some(
                        json!({"index": i, "plane": null, "interpreter": a, "artifact": b}),
                    );
                }
            }
            None
        }
        (Value::F32(x), Value::F32(y)) => {
            for (i, (a, b)) in x.iter().zip(y.iter()).enumerate() {
                if a.to_bits() != b.to_bits() {
                    return Some(
                        json!({"index": i, "plane": null, "interpreter": a, "artifact": b}),
                    );
                }
            }
            None
        }
        (Value::I64(x), Value::I64(y)) => {
            for (i, (a, b)) in x.iter().zip(y.iter()).enumerate() {
                if a != b {
                    return Some(
                        json!({"index": i, "plane": null, "interpreter": a, "artifact": b}),
                    );
                }
            }
            None
        }
        (Value::U8(x), Value::U8(y)) => {
            for (i, (a, b)) in x.iter().zip(y.iter()).enumerate() {
                if a != b {
                    return Some(
                        json!({"index": i, "plane": null, "interpreter": a, "artifact": b}),
                    );
                }
            }
            None
        }
        (Value::Bool(x), Value::Bool(y)) => {
            for (i, (a, b)) in x.iter().zip(y.iter()).enumerate() {
                if a != b {
                    return Some(
                        json!({"index": i, "plane": null, "interpreter": a, "artifact": b}),
                    );
                }
            }
            None
        }
        _ => Some(json!({"index": null, "plane": null, "detail": "kind mismatch"})),
    }
}

/// Re-emit every intermediate stream and find the first instruction whose
/// output bytes differ from the interpreter. One extra build, only on a
/// failing parity gate. Returns `None` if the diagnostic build cannot run;
/// the certificate still records the first mismatching output stream.
fn first_divergent_op(
    name: &str,
    text: &str,
    feeds: &Feeds,
    reference: &Feeds,
    dir: &Path,
    bound: &jotnar::ir::BoundProgram,
    m_bits: i64,
) -> Option<Json> {
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut all_outputs: Vec<String> = Vec::new();
    for ins in &bound.instrs {
        for o in &ins.outs {
            *counts.entry(o.clone()).or_insert(0) += 1;
            if !all_outputs.contains(o) {
                all_outputs.push(o.clone());
            }
        }
    }
    let stem = format!("{name}-trace-nonfpu");
    let art = emit_target(&stem, text, feeds, &all_outputs, Target::NonFpu, dir).ok()?;
    let (got, _) = run_emitted(&art, feeds, reference, dir, "trace").ok()?;
    for ins in &bound.instrs {
        for o in &ins.outs {
            if counts.get(o).copied().unwrap_or(0) != 1 {
                continue;
            }
            let (Some(r), Some(g)) = (reference.get(o), got.get(o)) else {
                continue;
            };
            if r.exact_hash() != g.exact_hash() {
                let detail = first_mismatch(r, g, m_bits);
                return Some(json!({
                    "stream": o,
                    "op": ins.mn,
                    "line": ins.line,
                    "first_mismatch": detail,
                }));
            }
        }
    }
    None
}

/// Diagnostic: re-emit every intermediate stream and report the first
/// instruction whose output differs from the interpreter. This is not a
/// certificate; it is the microscope for a failing parity gate.
pub fn trace(args: &Json) -> Result<Json, String> {
    let name = args.get("name").and_then(|v| v.as_str()).unwrap_or("trace");
    if !valid_name(name) {
        return Err("invalid 'name': use letters, digits, '-', '_' or '.'".into());
    }
    let text = crate::listing_arg(args)?;
    let payload_json = crate::payload_json_arg(args)?;
    let feeds = crate::parse_payload(&payload_json)?;
    let opts = crate::asm_opts(&crate::ctx().out);
    let bound = asm::assemble(&text, &opts).map_err(|e| e.to_string())?;
    let reference = runtime::run(&bound, &feeds).map_err(|e| e.to_string())?;
    let dir = crate::ctx().out.join(name);
    std::fs::create_dir_all(&dir).map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
    let m_bits = bound.config.get_i64("t2").unwrap_or(jotnar::t2::DEFAULT_M);
    let divergence = first_divergent_op(name, &text, &feeds, &reference, &dir, &bound, m_bits);
    Ok(json!({
        "ok": true,
        "name": name,
        "m_bits": m_bits,
        "instructions": bound.instrs.len(),
        "first_divergence": divergence,
        "exact": divergence.is_none(),
        "dir": dir.display().to_string(),
        "proves": [],
        "does_not_prove": [
            "anything at all: this is a diagnostic trace, not a certificate"
        ],
    }))
}

fn parity_gate(
    feeds: &Feeds,
    reference: &Feeds,
    outputs: &[String],
    target: &Emitted,
    dir: &Path,
    text: &str,
    bound: &jotnar::ir::BoundProgram,
    name: &str,
) -> Result<Parity, String> {
    let (got, output_files) = run_emitted(target, feeds, reference, dir, "parity")?;
    let m_bits = bound.config.get_i64("t2").unwrap_or(jotnar::t2::DEFAULT_M);
    let mut exact = true;
    let mut exact_capable = true;
    let mut rows = Vec::new();
    let mut first_bad: Option<Json> = None;
    for name in outputs {
        let a = reference[name].exact_hash();
        let b = got[name].exact_hash();
        if a != b {
            exact = false;
            if first_bad.is_none() {
                first_bad = Some(json!({
                    "stream": name,
                    "first_mismatch": first_mismatch(&reference[name], &got[name], m_bits),
                }));
            }
        }
        match Wire::of(&reference[name]) {
            Some(w) if w.exact_capable() => {}
            _ => exact_capable = false,
        }
        rows.push(json!({
            "stream": name,
            "target": target.target.as_str(),
            "interpreter": format!("{:016x}", a),
            "artifact": format!("{:016x}", b),
            "nonfpu": if target.target == Target::NonFpu {
                json!(format!("{:016x}", b))
            } else {
                Json::Null
            },
            "equal": a == b,
        }));
    }
    let first_divergence = if exact || target.target != Target::NonFpu {
        None
    } else {
        first_divergent_op(name, text, feeds, reference, dir, bound, m_bits)
    };
    Ok(Parity {
        target: target.target,
        exact,
        exact_capable,
        rows,
        output_files,
        got,
        first_mismatch: first_bad,
        first_divergence,
    })
}

fn falsifier(reference: &Feeds, outputs: &[String]) -> cert::Falsifier {
    for name in outputs {
        if let Some(wrong) = perturb(&reference[name]) {
            let caught = wrong.exact_hash() != reference[name].exact_hash();
            return cert::Falsifier {
                corruption: format!("reference output '{name}' changed by +1"),
                expected: "fail".into(),
                actual: if caught { "fail".into() } else { "pass".into() },
                caught_by: "exact_hash".into(),
                not_caught: !caught,
            };
        }
    }
    cert::Falsifier {
        corruption: "no integer/float output available to corrupt".into(),
        expected: "fail".into(),
        actual: "not_tested".into(),
        caught_by: "none".into(),
        not_caught: true,
    }
}

fn null_control(
    feeds: &Feeds,
    reference: &Feeds,
    outputs: &[String],
    nonfpu: &Emitted,
    dir: &Path,
) -> cert::NullCheck {
    for (input, value) in feeds {
        if Wire::of(value).is_none() {
            continue;
        }
        let Some(alt_value) = perturb(value) else {
            continue;
        };
        let mut alt = feeds.clone();
        alt.insert(input.clone(), alt_value);
        match run_emitted(nonfpu, &alt, reference, dir, "null") {
            Ok((got, _)) => {
                let changed = outputs.iter().any(|o| {
                    got.get(o)
                        .map(|v| v.exact_hash() != reference[o].exact_hash())
                        .unwrap_or(false)
                });
                if changed {
                    return cert::NullCheck {
                        name: "perturbed_input".into(),
                        control: format!("input '{input}' changed by +1"),
                        expected: "reject".into(),
                        actual: "reject".into(),
                        effect: "output differs from the reference".into(),
                        status: "pass".into(),
                    };
                }
            }
            Err(e) => {
                return cert::NullCheck {
                    name: "perturbed_input".into(),
                    control: format!("input '{input}' changed by +1"),
                    expected: "reject".into(),
                    actual: "error".into(),
                    effect: format!("perturbed run failed: {e}"),
                    status: "not_tested".into(),
                };
            }
        }
    }
    cert::NullCheck {
        name: "perturbed_input".into(),
        control: "each input changed by +1".into(),
        expected: "reject".into(),
        actual: "same output".into(),
        effect: "no perturbation changed the output; the control is not informative".into(),
        status: "not_tested".into(),
    }
}

pub(crate) fn file_artifact(role: &str, path: &Path, rel: &str) -> Result<cert::Artifact, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(cert::Artifact {
        role: role.to_string(),
        path: rel.to_string(),
        sha256: sha256_hex(&bytes),
        bytes: bytes.len() as u64,
    })
}

pub(crate) fn valid_name(name: &str) -> bool {
    !name.is_empty()
        && !name.starts_with('.')
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
}

/// Streams that are declared as inputs and also written as outputs.
///
/// The interpreter rebinds names; the emitter resolves one shape per name.
/// A listing with an IN/OUT alias can pass `check` and then fail parity with
/// hashes that look like an arithmetic bug.
pub(crate) fn shadowed_io(bound: &jotnar::ir::BoundProgram) -> Vec<String> {
    use std::collections::BTreeSet;
    let inputs: BTreeSet<&str> = bound.inputs.iter().map(|i| i.name.as_str()).collect();
    let mut out = BTreeSet::new();
    for ins in &bound.instrs {
        for o in &ins.outs {
            if inputs.contains(o.as_str()) {
                out.insert(o.clone());
            }
        }
    }
    out.into_iter().collect()
}

fn acquire_run(
    requested: &str,
    on_collision: &str,
    text: &str,
    payload: &Json,
) -> Result<(String, crate::runlock::RunLock), String> {
    if !matches!(on_collision, "fail" | "suffix") {
        return Err(format!(
            "on_collision must be \"fail\" or \"suffix\", got \"{on_collision}\""
        ));
    }
    let base = crate::ctx().out.join(requested);
    match crate::runlock::acquire(&base, "certify") {
        Ok(lock) => Ok((requested.to_string(), lock)),
        Err(_e) if on_collision == "suffix" => {
            let digest = sha256_hex(
                format!(
                    "{text}\n{}",
                    serde_json::to_string(payload).unwrap_or_default()
                )
                .as_bytes(),
            );
            for i in 0..100 {
                let candidate = if i == 0 {
                    format!("{requested}-{}", &digest[..8])
                } else {
                    format!("{requested}-{}-{i}", &digest[..8])
                };
                let dir = crate::ctx().out.join(&candidate);
                if let Ok(lock) = crate::runlock::acquire(&dir, "certify") {
                    return Ok((candidate, lock));
                }
            }
            Err(format!(
                "certify: could not acquire a unique run name for '{requested}'"
            ))
        }
        Err(e) => Err(e),
    }
}

pub fn certify(args: &Json) -> Result<Json, String> {
    let requested_name = args
        .get("name")
        .and_then(|v| v.as_str())
        .ok_or_else(|| "missing 'name'".to_string())?
        .to_string();
    if !valid_name(&requested_name) {
        return Err(
            "invalid 'name': use letters, digits, '-', '_' or '.' (no path separators)".into(),
        );
    }
    let text = crate::listing_arg(args)?;
    let payload_json = crate::payload_json_arg(args)?;
    let feeds = crate::parse_payload(&payload_json)?;
    let mut outputs = crate::str_list(args, "outputs")?;
    let host_assets = crate::str_list(args, "host_assets").unwrap_or_default();
    let claims = match args.get("claims") {
        Some(v) => parse_claims(v)?,
        None => Vec::new(),
    };
    // A claim's stream is part of the gated surface: declaring a claim on a
    // stream makes that stream an output, so it is emitted and parity-gated.
    for claim in &claims {
        if !outputs.contains(&claim.stream) {
            outputs.push(claim.stream.clone());
        }
    }
    if outputs.is_empty() {
        return Err("'outputs' must name at least one stream".into());
    }
    // C2: proves are derived from gates, not authored. Caller prose is refused
    // rather than silently admitted as a claim.
    if args
        .get("proves")
        .and_then(|v| v.as_array())
        .map(|a| !a.is_empty())
        .unwrap_or(false)
    {
        return Err(
            "'proves' prose is no longer accepted: declare a machine-checkable 'claims' entry; \
             a claim without a gate is unverified"
                .into(),
        );
    }
    let extra_does_not_prove: Vec<String> = args
        .get("does_not_prove")
        .and_then(|v| v.as_array())
        .map(|_| crate::str_list(args, "does_not_prove").unwrap_or_default())
        .unwrap_or_default();
    let parity_on = args.get("parity").and_then(|v| v.as_bool()).unwrap_or(true);
    let targets_explicit = args.get("targets").is_some();
    let mut targets = if targets_explicit {
        crate::str_list(args, "targets")?
    } else {
        crate::ctx().targets.clone()
    };
    let agreement_specs = match args.get("agreement") {
        Some(v) => Some(parse_agreement(v)?),
        None => None,
    };
    let agreement_reference = if agreement_specs.is_some() {
        let r = crate::reference_json_arg(args)
            .map_err(|_| "'agreement' requires 'reference' or 'reference_path'".to_string())?;
        Some(crate::parse_payload(&r)?)
    } else {
        None
    };

    let on_collision = args
        .get("on_collision")
        .and_then(|v| v.as_str())
        .unwrap_or("fail");
    let (name, _lock) = acquire_run(&requested_name, on_collision, &text, &payload_json)?;
    let dir = crate::ctx().out.join(&name);

    let listing_path = dir.join("listing.asm");
    let payload_path = dir.join("payload.json");
    let outputs_path = dir.join("outputs.json");
    std::fs::write(&listing_path, &text)
        .map_err(|e| format!("cannot write {}: {e}", listing_path.display()))?;
    std::fs::write(
        &payload_path,
        serde_json::to_string_pretty(&payload_json).unwrap_or_default(),
    )
    .map_err(|e| format!("cannot write {}: {e}", payload_path.display()))?;

    let opts = crate::asm_opts(&dir);

    // 1. assemble + bind
    let bound = match asm::assemble(&text, &opts) {
        Ok(b) => b,
        Err(e) => {
            return Ok(json!({
                "ok": false,
                "stage": "check",
                "error": e.to_string(),
                "hint": "fix the listing; nothing was certified"
            }))
        }
    };
    let shadow = shadowed_io(&bound);
    let m_bits = bound.config.get_i64("t2").unwrap_or(jotnar::t2::DEFAULT_M);

    // B1a common-exponent guard and precision contract. A common_e stream must
    // not pass through an op that re-canonicalizes the exponent, and the
    // declared range must carry enough significant steps at the smallest
    // payload value. Both are MCP-side checks over the listing and payload.
    const MIN_SIGNIFICANT_STEPS: f64 = 16.0;
    let common_precision = if let Some(e) = bound.config.get_i64("common_e") {
        if !(0..=65535).contains(&e) {
            return Ok(json!({
                "ok": false,
                "stage": "common_e_guard",
                "error": format!("CONFIG common_e must be 0..=65535 (got {e})")
            }));
        }
        let mut bad = Vec::new();
        for ins in &bound.instrs {
            match capabilities::preserves_common_e(&ins.mn) {
                Some(true) => {}
                Some(false) => bad.push(format!(
                    "line {} ({}): does not preserve common_e",
                    ins.line, ins.mn
                )),
                None => bad.push(format!(
                    "line {} ({}): unknown common_e behaviour; refusing",
                    ins.line, ins.mn
                )),
            }
        }
        if !bad.is_empty() {
            return Ok(json!({
                "ok": false,
                "stage": "common_e_guard",
                "error": "the listing uses ops that do not preserve the common exponent",
                "ops": bad,
                "hint": "restructure with ADD/SUB/structural ops, or remove CONFIG common_e"
            }));
        }
        let unit = 1.618033988749895f64.powf((e as f64 - 32768.0) / 512.0);
        let step = unit / (1u64 << m_bits) as f64;
        let mut min_abs = f64::INFINITY;
        for v in feeds.values() {
            if let Some(m) = min_abs_value(v, m_bits) {
                if m < min_abs {
                    min_abs = m;
                }
            }
        }
        let min_steps = if min_abs.is_finite() {
            min_abs / step
        } else {
            f64::INFINITY
        };
        if min_steps < MIN_SIGNIFICANT_STEPS {
            return Ok(json!({
                "ok": false,
                "stage": "precision",
                "error": format!(
                    "common_e {e} gives only {min_steps:.2} significant steps at the smallest payload value; the declared floor is {MIN_SIGNIFICANT_STEPS}"
                ),
                "common_e": e,
                "step": step,
                "min_abs": min_abs,
                "min_significant_steps": min_steps,
                "hint": "choose a lower common_e or a wider t2 mantissa"
            }));
        }
        Some(json!({
            "E": e,
            "m_bits": m_bits,
            "unit": unit,
            "step": step,
            "min_abs": min_abs,
            "min_significant_steps": min_steps,
            "policy_min_steps": MIN_SIGNIFICANT_STEPS,
            "off_grid": "snap",
            "note": "off-grid input values snap to the nearest step; the encoded value, not the real value, is what the arithmetic covers",
        }))
    } else {
        None
    };

    let identifiability = crate::identify::analyze(&bound, &outputs);
    let input_names = bound.input_names();
    if let Some(claim) = claims
        .iter()
        .find(|c| input_names.iter().any(|n| n == &c.stream))
    {
        return Ok(json!({
            "ok": false,
            "stage": "claims",
            "error": format!(
                "claim '{}' targets input stream '{}'; a claim must read a computed check stream, not an input",
                claim.id, claim.stream
            ),
            "hint": "bind the law to a produced stream (for example CHECK = SUB(U, U0))"
        }));
    }
    if !shadow.is_empty() {
        return Ok(json!({
            "ok": false,
            "stage": "io-shadow",
            "error": format!(
                "stream(s) {} are both IN and OUT; rename the output",
                shadow.join(", ")
            ),
            "hint": "the interpreter rebinds names; the emitter resolves one shape per name"
        }));
    }

    // 2. layout unification
    let report = match asm::verify(&text, &opts) {
        Ok(r) => r,
        Err(e) => {
            return Ok(json!({
                "ok": false,
                "stage": "verify",
                "error": e.to_string(),
                "hint": "fix the layout declarations; nothing was certified"
            }))
        }
    };
    if !report.errors.is_empty() {
        return Ok(json!({
            "ok": false,
            "stage": "verify",
            "errors": report.errors,
            "resolved": report.resolved,
            "total": report.total,
            "hint": "layout unification failed; nothing was certified"
        }));
    }
    // Early failure: an op/kind/target with no reference, or an input
    // rebound to a different layout. Do not let `run` discover it.
    let t2 = capabilities::has_t2_config(&text);
    // T2 lowers on the non-FPU exact target and, in this build, on Vulkan
    // (four integer planes, no float staging). A default target list such as
    // `nonfpu,rust` must not turn a valid T2 listing into a target-capability
    // failure; skip the targets that cannot represent T2 and record that they
    // were skipped. An explicit request still refuses.
    let t2_supported = |t: &str| t == "nonfpu" || t == "vulkan";
    let mut skipped_targets: Vec<String> = Vec::new();
    if t2 {
        let unsupported: Vec<String> = targets
            .iter()
            .filter(|t| !t2_supported(t))
            .cloned()
            .collect();
        if !unsupported.is_empty() {
            if targets_explicit {
                return Ok(json!({
                    "ok": false,
                    "stage": "capability",
                    "target": unsupported[0],
                    "error": format!(
                        "T2 lowers only on targets 'nonfpu' and 'vulkan'; requested target(s) {} cannot carry the mantissa plane",
                        unsupported.join(", ")
                    ),
                    "hint": "drop 'targets', or pass targets: [\"nonfpu\"] or [\"vulkan\"] for a T2 listing"
                }));
            }
            targets.retain(|t| t2_supported(t));
            skipped_targets = unsupported;
            if targets.is_empty() {
                targets.push("nonfpu".into());
            }
        }
    }
    // A declared width must be realizable by every target that can carry the
    // listing's kind. This is a pre-run refusal, not a late emitter error. The
    // non-FPU target is the exact oracle for float listings and legitimately
    // refuses F, so it is skipped here when the listing has float streams.
    let lane_float = jotnar::lane::has_float(&bound, Some(&feeds));
    for t in &targets {
        if lane_float && t == "nonfpu" {
            continue;
        }
        if let Err(e) = jotnar::lane::resolve(&bound.config, t2, lane_float, t) {
            return Ok(json!({
                "ok": false,
                "stage": "lane",
                "target": t,
                "error": e.to_string(),
                "hint": "declare a width the target can realize, or change the target"
            }));
        }
    }
    let cap_errors =
        capabilities::preflight(&bound, &report.layouts, "interpreter", t2, lane_float);
    if !cap_errors.is_empty() {
        return Ok(json!({
            "ok": false,
            "stage": "capability",
            "errors": cap_errors,
            "resolved": report.resolved,
            "total": report.total,
            "hint": "the listing uses an op/kind/target with no reference, or rebinds an input; nothing was certified"
        }));
    }

    // Target-specific early failure: a T2 listing cannot lower on rust/c/cuda,
    // and a float listing cannot lower on nonfpu. Fail before the emit stage.
    for t in &targets {
        let target_errors = capabilities::preflight(&bound, &report.layouts, t, t2, lane_float);
        if !target_errors.is_empty() {
            return Ok(json!({
                "ok": false,
                "stage": "capability",
                "target": t,
                "errors": target_errors,
                "resolved": report.resolved,
                "total": report.total,
                "hint": "the requested target has no reference/emitter for this op/kind; nothing was certified"
            }));
        }
    }

    // 3. reference interpreter
    let reference = match runtime::run_text(&text, &opts, &feeds) {
        Ok(r) => r,
        Err(e) => {
            return Ok(json!({
                "ok": false,
                "stage": "run",
                "error": e.to_string(),
                "hint": "the interpreter rejected the payload; fix inputs or shapes"
            }))
        }
    };
    for o in &outputs {
        if !reference.contains_key(o) {
            let have: Vec<&String> = reference.keys().collect();
            return Ok(json!({
                "ok": false,
                "stage": "run",
                "error": format!("output '{o}' was not produced"),
                "produced": have,
            }));
        }
    }
    let outputs_json =
        payload::feeds_to_json(&reference, Some(&outputs)).map_err(|e| e.to_string())?;
    std::fs::write(
        &outputs_path,
        serde_json::to_string_pretty(&outputs_json).unwrap_or_default(),
    )
    .map_err(|e| format!("cannot write {}: {e}", outputs_path.display()))?;

    // 4. emit + build each target
    let mut emitted: Vec<Emitted> = Vec::new();
    let mut emit_errors: Vec<Json> = Vec::new();
    for t in &targets {
        let target = match Target::parse(t) {
            Ok(t) => t,
            Err(e) => {
                emit_errors.push(json!({"target": t, "error": e.to_string()}));
                continue;
            }
        };
        let stem = format!("{name}-{}", target.as_str());
        match emit_target(&stem, &text, &feeds, &outputs, target, &dir) {
            Ok(e) => emitted.push(e),
            Err(e) => emit_errors.push(json!({"target": t, "error": e})),
        }
    }

    // 5. gate: exact differential, or a declared agreement class
    let nonfpu = emitted.iter().find(|e| e.target == Target::NonFpu);
    // An exact output can also be gated on CUDA (for example ARGMAX/TOPK
    // indices). Float outputs still need an agreement block.
    let exact_target = emitted.iter().find(|e| {
        e.target != Target::NonFpu
            && !e.art.source_outputs.is_empty()
            && e.art.source_outputs.iter().all(|n| {
                reference
                    .get(n)
                    .and_then(Wire::of)
                    .is_some_and(|w| w.exact_capable())
            })
    });
    let (parity, agreement_result) = if let Some(specs) = &agreement_specs {
        let r = agreement_reference.as_ref().expect("checked above");
        match agreement_gate(&emitted, &feeds, r, specs, &dir) {
            Ok(a) => (None, Some(a)),
            Err(e) => {
                return Ok(json!({
                    "ok": false,
                    "stage": "agreement",
                    "error": e,
                    "emit_errors": emit_errors,
                    "hint": "the agreement gate needs a float target and a reference for every output"
                }))
            }
        }
    } else if !parity_on {
        return Ok(json!({
            "ok": false,
            "stage": "parity",
            "error": "parity is disabled and no agreement block was supplied; refusing to seal an ungated certificate",
            "hint": "leave parity at the default, or supply an 'agreement' block and a 'reference' so the agreement gate can decide"
        }));
    } else if let Some(nf) = nonfpu {
        match parity_gate(&feeds, &reference, &outputs, nf, &dir, &text, &bound, &name) {
            Ok(p) => (Some(p), None),
            Err(e) => {
                return Ok(json!({
                    "ok": false,
                    "stage": "parity",
                    "error": e,
                    "hint": "the listing assembled and ran, but the differential gate could not decide"
                }))
            }
        }
    } else if let Some(t) = exact_target {
        match parity_gate(&feeds, &reference, &outputs, t, &dir, &text, &bound, &name) {
            Ok(p) => (Some(p), None),
            Err(e) => {
                return Ok(json!({
                    "ok": false,
                    "stage": "parity",
                    "error": e,
                    "target": t.target.as_str(),
                    "hint": "the exact target built but could not be executed; fix the target build/run"
                }))
            }
        }
    } else {
        let unrun_targets: Vec<&str> = emitted
            .iter()
            .filter(|e| {
                matches!(
                    e.target,
                    Target::Cuda | Target::C | Target::Rust | Target::Hip | Target::Vulkan
                )
            })
            .map(|e| e.target.as_str())
            .collect();
        return Ok(json!({
            "ok": false,
            "stage": "parity",
            "error": "no exact artifact was built and no agreement was declared",
            "unrun_targets": unrun_targets,
            "emit_errors": emit_errors,
            "hint": "non-FPU is the exactness target; for a float/CUDA target supply an 'agreement' block and a 'reference' so the gate can execute it"
        }));
    };

    let (verdict, gate_name, gate_level, exact) = if let Some(a) = &agreement_result {
        (
            if a.all_pass {
                cert::Verdict::Pass
            } else {
                cert::Verdict::Fail
            },
            "agreement:corr_max_mean".to_string(),
            "agreement_class",
            false,
        )
    } else {
        match &parity {
            Some(p) if p.exact_capable => (
                if p.exact {
                    cert::Verdict::Pass
                } else {
                    cert::Verdict::Fail
                },
                format!("interpreter_vs_{}_exact", p.target.as_str()),
                "exact_bytes",
                p.exact,
            ),
            Some(p) => (
                if p.exact {
                    cert::Verdict::Pass
                } else {
                    cert::Verdict::Bottom
                },
                format!("interpreter_vs_{}_agreement", p.target.as_str()),
                "agreement_class",
                p.exact,
            ),
            None => {
                return Ok(json!({
                    "ok": false,
                    "stage": "parity",
                    "error": "no gate was run; refusing to seal an ungated certificate",
                    "hint": "fix the target build or supply an agreement gate"
                }));
            }
        }
    };

    // 5b. claims: evaluate the declared assertions against the gated outputs.
    // A claim that cannot be evaluated is not_tested, never a pass. A failing
    // claim fails the certificate even when parity passes.
    let (claim_source, claim_outputs) = if let Some(p) = &parity {
        (p.target.as_str().to_string(), &p.got)
    } else if let Some(a) = &agreement_result {
        (a.target.as_str().to_string(), &a.got)
    } else {
        ("interpreter".to_string(), &reference)
    };
    let mut claim_rows = evaluate_claims(&claims, claim_outputs, m_bits, &claim_source);

    // Honest description of the arithmetic, separate from emission parity.
    // `exact` here is the parity gate's result: the artifact matched the
    // interpreter byte-for-byte. It is not a statement that the evaluation was
    // rounding-free; the bridge ops in this report can each lose a rung.
    let mut evaluation = capabilities::evaluation_report(&bound, &report.layouts, t2);
    let toolchain = crate::toolchain::identity();
    evaluation["parity_exact"] = json!(exact);
    evaluation["gate"] = json!(gate_name.clone());
    evaluation["common_exponent"] = common_precision.clone().unwrap_or(Json::Null);
    evaluation["identifiability"] = identifiability.clone();

    // B3 tightness policy. A predicted bound is necessary, not sufficient.
    // Use the smallest operand magnitude that a bridge-quantized op actually
    // consumes; the worst case is one rung per bridge op at that scale. A
    // bound above K times that structural estimate cannot say no, so it fails.
    const BOUND_K: f64 = 2.0;
    let rung_rel = 1.618033988749895f64.powf(1.0 / 512.0) - 1.0;
    let bridge_count = evaluation["bridge_op_count"].as_u64().unwrap_or(0);
    let structural = bridge_error_estimate(&bound, &reference, m_bits, t2);
    for row in claim_rows.iter_mut() {
        if row["predicate"].as_str() == Some("assert_max_abs") {
            let bound_val = row["bound"].as_f64().unwrap_or(f64::INFINITY);
            let measured = row["max_abs"].as_f64().unwrap_or(f64::NAN);
            let ok = structural > 0.0 && bound_val <= BOUND_K * structural;
            row["bound_policy"] = json!({
                "K": BOUND_K,
                "bridge_ops": bridge_count,
                "rung_rel": rung_rel,
                "output_scale_sum": if rung_rel > 0.0 { structural / rung_rel } else { 0.0 },
                "structural": structural,
                "bound": bound_val,
                "measured": measured,
                "ratio": if structural > 0.0 { json!(bound_val / structural) } else { Json::Null },
                "ok": ok,
            });
            if !ok {
                row["status"] = json!("fail");
                row["reason"] = json!(
                    "bound exceeds K x structural estimate (B3 tightness gate); tighten the bound or the structural scale"
                );
            }
        }
    }
    evaluation["bound_policy"] = json!({
        "K": BOUND_K,
        "rung_rel": rung_rel,
        "bridge_ops": bridge_count,
        "output_scale_sum": if rung_rel > 0.0 { structural / rung_rel } else { 0.0 },
        "structural": structural,
        "rule": "bound <= K * sum(one rung at each bridge op's output magnitude)",
        "note": "a bound that cannot reject an error above the structural estimate is not a gate",
    });

    // Bound falsifier: corrupt the first element to 1.5 x the bound. A bound
    // that cannot reject this is decorative. 1.5 x is near the bound, not the
    // old loose value.
    let mut claim_falsifiers = Vec::new();
    for spec in &claims {
        if spec.predicate != "assert_max_abs" {
            continue;
        }
        let bound = spec.bound.unwrap_or(0.0);
        let delta = if bound > 0.0 { bound * 1.5 } else { 1.0 };
        let caught = claim_outputs
            .get(&spec.stream)
            .and_then(|v| corrupt_first_abs(v, delta, m_bits))
            .and_then(|cv| max_abs_report(&cv, m_bits, bound))
            .map(|r| r.over_count > 0)
            .unwrap_or(false);
        claim_falsifiers.push(cert::Falsifier {
            corruption: format!(
                "claim '{}': first element of '{}' set to {:.6} (1.5 x bound)",
                spec.id, spec.stream, delta
            ),
            expected: "fail".into(),
            actual: if caught {
                "fail".into()
            } else {
                "not_tested".into()
            },
            caught_by: "assert_max_abs bound".into(),
            not_caught: !caught,
        });
    }

    let claim_assertions = claim_summary(&claim_rows, &claim_source);
    let claims_failed = claim_rows.iter().any(|r| r["status"] == "fail");
    let claims_not_tested = claim_rows.iter().any(|r| r["status"] == "not_tested");
    let mut verdict = verdict;
    if claims_failed {
        verdict = cert::Verdict::Fail;
    } else if claims_not_tested && verdict != cert::Verdict::Fail {
        // The gate could not decide; bottom is never a pass.
        verdict = cert::Verdict::Bottom;
    }
    let outcome = if verdict == cert::Verdict::Bottom {
        // The gate could not decide; a bottom verdict is never a pass.
        cert::Outcome::NotTested
    } else {
        cert::Outcome::Solved
    };
    evaluation["verdict"] = json!(format!("{:?}", verdict).to_lowercase());

    // 6. falsifier + null control
    let fals = if let Some(a) = &agreement_result {
        let spec = &agreement_specs.as_ref().expect("checked above")[0];
        agreement_falsifier(spec, &a.samples[0])
    } else {
        falsifier(&reference, &outputs)
    };
    let null_row = if let Some(a) = &agreement_result {
        let t = emitted
            .iter()
            .find(|e| e.target == a.target)
            .expect("agreement target was emitted");
        null_control(
            &feeds,
            agreement_reference.as_ref().expect("checked above"),
            &outputs,
            t,
            &dir,
        )
    } else {
        match &parity {
            Some(_) => {
                let t = nonfpu
                    .or(exact_target)
                    .expect("parity has an executed target");
                null_control(&feeds, &reference, &outputs, t, &dir)
            }
            None => cert::NullCheck {
                name: "perturbed_input".into(),
                control: "not run".into(),
                expected: "reject".into(),
                actual: "not_tested".into(),
                effect: "parity was disabled".into(),
                status: "not_tested".into(),
            },
        }
    };

    // 7. assemble the certificate
    let listing_bytes = std::fs::read(&listing_path).map_err(|e| e.to_string())?;
    let payload_bytes = std::fs::read(&payload_path).map_err(|e| e.to_string())?;
    let listing_hash = sha256_hex(&listing_bytes);
    let payload_hash = sha256_hex(&payload_bytes);

    let mut space_hashes = BTreeMap::new();
    space_hashes.insert("listing.asm".to_string(), listing_hash.clone());
    space_hashes.insert("payload.json".to_string(), payload_hash.clone());
    for o in &outputs {
        space_hashes.insert(
            format!("output/{o}"),
            format!("{:016x}", reference[o].exact_hash()),
        );
    }

    let claim_gate_note = if claims.is_empty() {
        String::new()
    } else {
        let ids: Vec<&str> = claims.iter().map(|c| c.id.as_str()).collect();
        format!(
            "; claims [{}] evaluated against {claim_source}",
            ids.join(", ")
        )
    };
    let gate_desc = if let Some(a) = &agreement_result {
        format!(
            "{gate_name}: agreement bounds on payload sha256 {payload_hash}; measured {}{claim_gate_note}",
            a.trace
        )
    } else {
        format!(
            "{gate_name}: exact_hash(interpreter[{outputs:?}]) == exact_hash(nonfpu[{outputs:?}]) on payload sha256 {payload_hash}{claim_gate_note}"
        )
    };

    let mut artifacts = Vec::new();
    artifacts.push(file_artifact("listing", &listing_path, "listing.asm")?);
    artifacts.push(file_artifact("payload", &payload_path, "payload.json")?);
    artifacts.push(file_artifact("outputs", &outputs_path, "outputs.json")?);
    for (i, asset) in host_assets.iter().enumerate() {
        let path = Path::new(asset);
        let bytes =
            std::fs::read(path).map_err(|e| format!("host asset {}: {e}", path.display()))?;
        let sha = sha256_hex(&bytes);
        let name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("asset")
            .to_string();
        space_hashes.insert(format!("host/{name}"), sha.clone());
        // Cite an asset inside the run directory relative to the certificate;
        // an external asset keeps its path.
        let canon = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        let dir_canon = std::fs::canonicalize(&dir).unwrap_or_else(|_| dir.clone());
        let artifact_path = canon
            .strip_prefix(&dir_canon)
            .map(|p| p.display().to_string())
            .unwrap_or_else(|_| asset.clone());
        artifacts.push(cert::Artifact {
            role: format!("host-asset:{i}"),
            path: artifact_path,
            sha256: sha,
            bytes: bytes.len() as u64,
        });
    }
    for e in &emitted {
        artifacts.push(file_artifact(
            &format!("source:{}", e.target.as_str()),
            &e.source,
            &e.source.file_name().unwrap_or_default().to_string_lossy(),
        )?);
        artifacts.push(file_artifact(
            &format!("executable:{}", e.target.as_str()),
            &e.exe,
            &e.exe.file_name().unwrap_or_default().to_string_lossy(),
        )?);
        artifacts.push(file_artifact(
            &format!("manifest:{}", e.target.as_str()),
            &e.manifest,
            &e.manifest.file_name().unwrap_or_default().to_string_lossy(),
        )?);
    }
    if let Some(p) = &parity {
        for f in &p.output_files {
            artifacts.push(file_artifact(
                "nonfpu-output",
                f,
                &f.file_name().unwrap_or_default().to_string_lossy(),
            )?);
        }
    }
    if let Some(a) = &agreement_result {
        for f in &a.output_files {
            artifacts.push(file_artifact(
                "agreement-output",
                f,
                &f.file_name().unwrap_or_default().to_string_lossy(),
            )?);
        }
    }

    let mut proves = vec![
        format!("the listing assembles and binds ({} instructions)", bound.instrs.len()),
        format!(
            "layout unification produced 0 errors ({} of {} patterns bound; undeclared inputs stay implicit)",
            report.resolved, report.total
        ),
        format!(
            "the reference interpreter produced {} output stream(s) on the payload",
            outputs.len()
        ),
    ];
    if let Some(p) = &parity {
        if p.exact {
            proves.push(format!(
                "the {} emitted program produced byte-identical outputs to the interpreter on this payload",
                p.target.as_str()
            ));
        }
    }
    if let Some(a) = &agreement_result {
        proves.extend(a.proves.clone());
    }

    let executed = agreement_result
        .as_ref()
        .map(|a| a.target.as_str())
        .or_else(|| parity.as_ref().map(|p| p.target.as_str()))
        .unwrap_or("none");
    // Lane record: what this run actually did, not what the listing hoped for.
    let lane_target = if executed == "none" {
        targets.first().map(String::as_str).unwrap_or("interpreter")
    } else {
        executed
    };
    let lane_has_float = jotnar::lane::has_float(&bound, Some(&feeds));
    let lane_t2 = bound.config.get("t2").is_some();
    let lane_spec = jotnar::lane::resolve(&bound.config, lane_t2, lane_has_float, lane_target)
        .map_err(|e| format!("lane: {e}"))?;
    let bridge_op_count = evaluation["bridge_op_count"].as_u64().unwrap_or(0) as usize;
    let lane_boundaries = jotnar::lane::residual_boundaries(&lane_spec, bridge_op_count);
    let lane_record = cert::LaneRecord {
        lane: lane_spec.lane.as_str().to_string(),
        width: lane_spec.representation.clone(),
        target: lane_spec.target.clone(),
        m_bits: lane_spec.m_bits,
        residuals: lane_spec
            .residuals
            .iter()
            .map(|s| s.to_string())
            .collect(),
        bridge_op_count,
        note: "resolved from CONFIG lane/f_width/accept/t2 and the executed target; does_not_prove is derived from residuals".to_string(),
    };
    let mut does_not_prove = vec![
        "any input outside the supplied payload".to_string(),
        "timing, memory, or portability claims".to_string(),
        format!(
            "execution of emitted targets other than {executed} (only the gated target is run)"
        ),
    ];
    // Residual-derived boundary. These lines come from the resolved lane, not
    // from the caller's prose.
    does_not_prove.extend(lane_boundaries.clone());
    if let Some(p) = &parity {
        if !p.exact_capable {
            does_not_prove.push(
                "exact arithmetic for float streams: agreement is an agreement class, not equality"
                    .to_string(),
            );
        }
        if !p.exact {
            does_not_prove
                .push("byte equality between interpreter and nonfpu on this payload".to_string());
        }
    }
    if agreement_result.is_some() {
        does_not_prove.push(
            "bit equality between the artifact and the reference; this is an agreement class"
                .to_string(),
        );
    }

    // C2/C3: claims are evaluated, and the boundary is derived. Every output
    // not named by a claim is named here automatically; a free stream with an
    // empty boundary is rejected rather than shipped.
    let claimed: BTreeSet<String> = claims.iter().map(|c| c.stream.clone()).collect();
    let unclaimed: Vec<String> = outputs
        .iter()
        .filter(|o| !claimed.contains(*o))
        .cloned()
        .collect();
    let mut derived_boundary: Vec<String> = Vec::new();
    let mut claim_unknowns: Vec<String> = Vec::new();
    for o in &unclaimed {
        derived_boundary.push(format!(
            "stream '{o}' is not covered by any claim; its exact value is gated by parity only, not by an asserted law"
        ));
    }
    // A bound's derivation is tied to the graph: if the claim says it came from
    // N bridge ops, the listing must actually contain N bridge ops. This stops
    // a fabricated derivation from dressing up a fitted bound.
    let bridge_count = evaluation["bridge_op_count"].as_u64().unwrap_or(0);
    for spec in &claims {
        if let Some(d) = &spec.derivation {
            if let Some(n) = d.get("bridge_ops").and_then(|v| v.as_u64()) {
                if n != bridge_count {
                    return Err(format!(
                        "claim '{}': derivation.bridge_ops={} does not match the listing's {} bridge-op occurrences; the bound is not derived from this graph",
                        spec.id, n, bridge_count
                    ));
                }
            }
        }
    }
    for row in &claim_rows {
        let id = row["id"].as_str().unwrap_or("");
        let stream = row["stream"].as_str().unwrap_or("");
        let is_bound = row["predicate"].as_str() == Some("assert_max_abs");
        match row["status"].as_str().unwrap_or("") {
            "pass" => {
                if is_bound {
                    proves.push(format!(
                        "assert_max_abs({stream}) held on the {claim_source} outputs (max_abs={} <= bound={}) [claim '{id}']",
                        row["max_abs"], row["bound"]
                    ));
                } else {
                    proves.push(format!(
                        "assert_zero({stream}) held on the {claim_source} outputs (0 of {} elements nonzero) [claim '{id}']",
                        row["total"]
                    ));
                }
            }
            "fail" => {
                if is_bound {
                    does_not_prove.push(format!(
                        "the asserted bound '{id}' on '{stream}': it failed on this payload (max_abs={} > bound={})",
                        row["max_abs"], row["bound"]
                    ));
                } else {
                    does_not_prove.push(format!(
                        "the asserted law '{id}' on '{stream}': it failed on this payload ({} of {} elements nonzero)",
                        row["nonzero"], row["total"]
                    ));
                }
            }
            _ => {
                let reason = row["reason"].as_str().unwrap_or("not evaluated");
                let line = format!("assertion '{id}' on '{stream}' was not tested: {reason}");
                claim_unknowns.push(line.clone());
                does_not_prove.push(line);
            }
        }
    }
    if claims.iter().any(|c| c.predicate == "assert_max_abs") {
        does_not_prove.push(
            "exact equality of the bounded stream: an assert_max_abs claim is an acceptance bound, not a zero claim"
                .to_string(),
        );
    }
    if !unclaimed.is_empty() && derived_boundary.is_empty() {
        return Err(
            "boundary is empty but the run has unclaimed output streams; refusing to seal an overclaim"
                .into(),
        );
    }
    does_not_prove.extend(derived_boundary.clone());
    // Caller-supplied lines are kept, but named as such so they cannot be
    // mistaken for residual-derived boundary.
    does_not_prove.extend(
        extra_does_not_prove
            .into_iter()
            .map(|l| format!("caller-supplied boundary: {l}")),
    );
    does_not_prove.push(
        "the free/dropped input analysis is graph-level (X2), not a payload sweep; a free input is not recoverable from the declared outputs"
            .to_string(),
    );

    let boundary = json!({
        "derived": true,
        "claimed_streams": claimed.iter().cloned().collect::<Vec<_>>(),
        "unclaimed_streams": unclaimed,
        "statements": derived_boundary,
        "inputs": {
            "declared": input_names,
            "determined": identifiability["determined"],
            "free": identifiability["free"],
            "dropped": identifiability["dropped"],
            "lossy_ops": identifiability["lossy_ops"],
            "analysis_sha256": identifiability["analysis_sha256"],
            "status": "computed",
            "note": "X2 static identifiability; free/dropped inputs are not recoverable from the declared outputs"
        },
        "rule": "every output stream not named by a claim is listed here automatically; the input side is computed by X2",
    });
    let claims_body = Json::Array(claim_rows.clone());
    let claims_doc = json!({
        "schema": "jotnar.claims",
        "schema_version": 1,
        "listing_sha256": listing_hash,
        "payload_sha256": payload_hash,
        "claims": claims_body.clone(),
        "assertions": claim_assertions.clone(),
        "boundary": boundary.clone(),
        "evaluation": evaluation.clone(),
    });
    let claims_path = dir.join("claims.json");
    std::fs::write(
        &claims_path,
        serde_json::to_string_pretty(&claims_doc).unwrap_or_default(),
    )
    .map_err(|e| format!("cannot write {}: {e}", claims_path.display()))?;
    artifacts.push(file_artifact("claims", &claims_path, "claims.json")?);
    space_hashes.insert(
        "claims.json".to_string(),
        sha256_hex(&std::fs::read(&claims_path).map_err(|e| e.to_string())?),
    );

    // The arithmetic record is an artifact, not a gate. It makes the word
    // "exact" mean one thing: emission parity, not a rounding-free evaluation.
    let evaluation_path = dir.join("evaluation.json");
    std::fs::write(
        &evaluation_path,
        serde_json::to_string_pretty(&evaluation).unwrap_or_default(),
    )
    .map_err(|e| format!("cannot write {}: {e}", evaluation_path.display()))?;
    artifacts.push(file_artifact(
        "evaluation",
        &evaluation_path,
        "evaluation.json",
    )?);
    space_hashes.insert(
        "evaluation.json".to_string(),
        sha256_hex(&std::fs::read(&evaluation_path).map_err(|e| e.to_string())?),
    );
    // Do not hash a re-serialized evaluation: serde_json's default float
    // parser is not bit-round-trip stable for every decimal. The file hash
    // below and the claims.json value comparison bind it instead.

    // Toolchain identity: the commit, registry hash, and applied-ops ledger
    // that produced this certificate. Without it, a semantic change to an op
    // would keep the listing hash and silently change the meaning.
    let toolchain_path = dir.join("toolchain.json");
    std::fs::write(
        &toolchain_path,
        serde_json::to_string_pretty(&toolchain).unwrap_or_default(),
    )
    .map_err(|e| format!("cannot write {}: {e}", toolchain_path.display()))?;
    artifacts.push(file_artifact(
        "toolchain",
        &toolchain_path,
        "toolchain.json",
    )?);
    space_hashes.insert(
        "toolchain.json".to_string(),
        sha256_hex(&std::fs::read(&toolchain_path).map_err(|e| e.to_string())?),
    );

    // v2: the declaration is intent, sealed beside the claims and the
    // toolchain. v1 never passes it, so v1 certificates are unchanged.
    let declaration = args.get("declaration").cloned();
    if let Some(decl) = &declaration {
        let decl_path = dir.join("declaration.json");
        std::fs::write(
            &decl_path,
            serde_json::to_string_pretty(decl).unwrap_or_default(),
        )
        .map_err(|e| format!("cannot write {}: {e}", decl_path.display()))?;
        artifacts.push(file_artifact(
            "declaration",
            &decl_path,
            "declaration.json",
        )?);
        space_hashes.insert(
            "declaration.json".to_string(),
            sha256_hex(&std::fs::read(&decl_path).map_err(|e| e.to_string())?),
        );
    }

    let mut assumptions = vec![
        "the payload streams match the listing's declared inputs".to_string(),
        "the host's cc/rustc are deterministic for this run".to_string(),
    ];
    if !host_assets.is_empty() {
        assumptions.push(
            "host assets are supplied out of band and hashed into this certificate".to_string(),
        );
    }
    if !skipped_targets.is_empty() {
        assumptions.push(format!(
            "T2 listing: skipped target(s) {}; T2 lowers only on 'nonfpu' and 'vulkan' in this build",
            skipped_targets.join(", ")
        ));
        does_not_prove.push(format!(
            "execution on skipped target(s) {} (no T2 representation there)",
            skipped_targets.join(", ")
        ));
    }
    if let Some(e) = bound.config.get_i64("common_e") {
        assumptions.push(format!(
            "every operand in the exact path is encoded at common_e {e}; the declared common-exponent range is [0,2)"
        ));
        if let Some(cp) = &common_precision {
            let step = cp["step"].as_f64().unwrap_or(f64::NAN);
            let min_steps = cp["min_significant_steps"].as_f64().unwrap_or(f64::NAN);
            assumptions.push(format!(
                "the common_e precision step is {step:.3e}; the smallest payload value has {min_steps:.0} significant steps"
            ));
        }
        does_not_prove.push(
            "exactness outside the declared common-exponent range: operands not at common_e, or results outside [0,2), are refused"
                .to_string(),
        );
        does_not_prove.push(
            "off-grid input values snap to the common_e step; the encoded value, not the real value, is what the arithmetic covers"
                .to_string(),
        );
    }
    if let Some(specs) = &agreement_specs {
        let labels: Vec<&str> = specs.iter().map(|s| s.label.as_str()).collect();
        assumptions.push(format!(
            "the supplied reference is independent and was produced by {}",
            labels.join(", ")
        ));
    }

    let other_gpu_parity = match executed {
        "vulkan" => "CUDA/HIP parity was not tested here",
        "cuda" => "HIP/Vulkan parity was not tested here",
        "hip" => "CUDA/Vulkan parity was not tested here",
        _ => "CUDA/HIP/Vulkan parity was not tested here",
    };
    let mut unknowns = vec![
        "the behaviour of this listing on inputs the payload did not include".to_string(),
        other_gpu_parity.to_string(),
    ];
    unknowns.extend(claim_unknowns);
    if !emit_errors.is_empty() {
        unknowns.push(format!(
            "{} target(s) failed to emit or build; see emit_errors",
            emit_errors.len()
        ));
    }
    if null_row.status != "pass" {
        let note = "the null control did not distinguish a perturbed input";
        unknowns.push(note.to_string());
        does_not_prove.push(note.to_string());
    }

    let reference_label = if let Some(specs) = &agreement_specs {
        format!(
            "{} agreement with {}",
            executed,
            specs
                .iter()
                .map(|s| s.label.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        )
    } else {
        "interpreter exact_hash vs the non-FPU emitted artifact".to_string()
    };

    let mut c = cert::Certificate {
        schema: "jotnar.certificate".into(),
        schema_version: 2,
        id: format!("agent/{name}"),
        status: cert::Status::Current,
        outcome: outcome.clone(),
        verdict: verdict.clone(),
        space: cert::Space {
            label: format!("{name} listing"),
            map: "listing.asm".into(),
            family: "agent-listing".into(),
            primitive: "typed-stream dataflow".into(),
            sample: cert::Sample {
                seed: 0,
                size: format!("{} stream(s) in the payload", feeds.len()),
                domain: "agent-supplied payload".into(),
                forced_corners: outputs.clone(),
            },
            reference: format!("{reference_label} on {}", outputs.join(",")),
            bounds: vec![
                "one payload; no property sweep".into(),
                "no timing claim".into(),
            ],
            hashes: space_hashes,
        },
        proposal: cert::Proposal {
            kind: "jotnar-listing".into(),
            candidate: format!("listing sha256 {listing_hash}"),
            provenance: {
                let mut p = BTreeMap::new();
                p.insert("proposer".to_string(), "jotnar-mcp".to_string());
                p.insert("name".to_string(), name.to_string());
                p
            },
        },
        gate: cert::Gate {
            name: gate_name.clone().into(),
            level: gate_level.into(),
            reference: if agreement_result.is_some() {
                reference_label.clone()
            } else {
                "canonical FNV-1a over exact arithmetic bytes; equality is emission parity, not a rounding-free evaluation".into()
            },
            frozen_at: "pre-registered".into(),
            gate_sha256: sha256_hex(gate_desc.as_bytes()),
            can_say_no: true,
        },
        witness: cert::Witness {
            map: "listing.asm".into(),
            input: "payload.json".into(),
            output: "outputs.json".into(),
            trace: if let Some(a) = &agreement_result {
                a.trace.clone()
            } else {
                parity
                    .as_ref()
                    .map(|p| {
                        let mut trace = p
                            .rows
                            .iter()
                            .map(|r| {
                                format!(
                                    "{}: target={} interpreter={} artifact={} equal={}",
                                    r["stream"],
                                    r["target"],
                                    r["interpreter"],
                                    r["artifact"],
                                    r["equal"]
                                )
                            })
                            .collect::<Vec<_>>()
                            .join("; ");
                        if let Some(d) = &p.first_divergence {
                            trace.push_str(&format!(
                                "; first divergent op: line {} ({}) stream {}",
                                d["line"], d["op"], d["stream"]
                            ));
                            if let Some(m) = d.get("first_mismatch") {
                                if !m.is_null() {
                                    trace.push_str(&format!(
                                        " element {} plane {} (interpreter={} artifact={})",
                                        m["index"], m["plane"], m["interpreter"], m["artifact"]
                                    ));
                                }
                            }
                        } else if let Some(m) = &p.first_mismatch {
                            trace.push_str(&format!(
                                "; first mismatch: stream {} element {} plane {} \
                                 (interpreter={} artifact={})",
                                m["stream"],
                                m["first_mismatch"]["index"],
                                m["first_mismatch"]["plane"],
                                m["first_mismatch"]["interpreter"],
                                m["first_mismatch"]["artifact"]
                            ));
                        }
                        trace
                    })
                    .unwrap_or_else(|| "parity disabled".into())
            },
        },
        proof: cert::Proof {
            gate: gate_name.clone(),
            contract: {
                let base = if agreement_result.is_some() {
                    format!(
                        "for outputs {:?}, the {} artifact is within the declared agreement bounds of the reference",
                        outputs, executed
                    )
                } else {
                    format!(
                        "for outputs {:?}, exact_hash(interpreter) equals exact_hash({}) on this payload",
                        outputs, executed
                    )
                };
                if claims.is_empty() {
                    base
                } else {
                    let ids: Vec<&str> = claims.iter().map(|c| c.id.as_str()).collect();
                    format!(
                        "{base}; claims [{}] are evaluated against {claim_source} and can fail this certificate",
                        ids.join(", ")
                    )
                }
            },
        },
        derivation: cert::Derivation {
            trace: format!(
                "check -> verify ({}/{}) -> run -> emit [{}] -> {}",
                report.resolved,
                report.total,
                emitted
                    .iter()
                    .map(|e| e.target.as_str())
                    .collect::<Vec<_>>()
                    .join(", "),
                if agreement_result.is_some() {
                    "agreement"
                } else {
                    "parity"
                }
            ),
        },
        lane: Some(lane_record),
        assumptions,
        unknowns,
        proves,
        does_not_prove,
        falsifiers: {
            let mut rows = vec![fals.clone()];
            rows.extend(claim_falsifiers);
            rows
        },
        nulls: vec![null_row.clone()],
        bench: cert::Bench {
            clock: "none".into(),
            scope: "not_tested".into(),
            kind: "not_tested".into(),
            runs: 0,
            p50_ms: None,
            p99_ms: None,
            max_ms: None,
            units: "ms".into(),
            note: "no timing claim".into(),
        },
        refusal: None,
        provenance: cert::Provenance {
            command: format!("jotnar-mcp certify {name}"),
            cwd: dir.display().to_string(),
            commit: jotnar::BUILD_GIT_HASH.to_string(),
            host: cert::hostname(),
            environment: {
                let mut env = BTreeMap::new();
                env.insert("targets".to_string(), targets.join(","));
                env.insert(
                    "jotnar_version".to_string(),
                    jotnar::BUILD_GIT_HASH.to_string(),
                );
                for key in [
                    "jotnar_commit",
                    "mcp_version",
                    "registry_sha256",
                    "registry_count",
                    "ops_ledger_sha256",
                    "ops_ledger_entries",
                ] {
                    if let Some(v) = toolchain.get(key) {
                        let text = v
                            .as_str()
                            .map(|s| s.to_string())
                            .unwrap_or_else(|| v.to_string());
                        env.insert(key.to_string(), text);
                    }
                }
                env
            },
        },
        artifacts,
        supersedes: None,
        superseded_by: None,
        certificate_sha256: None,
    };
    c.seal();

    let errs = c.validate();
    if !errs.is_empty() {
        return Err(format!(
            "generated certificate is invalid: {}",
            errs.join("; ")
        ));
    }

    let cert_path = dir.join("certificate.json");
    // The jotnar-lab model is the sealed core. Claims are an MCP-side layer:
    // they are written alongside the certificate, bound into `space.hashes`,
    // and also carried as a hash-checked `claims.json` artifact so the seal
    // covers them. `jotnar-lab verify` ignores unknown keys; the MCP verifier
    // re-evaluates them (`--verify-claims`).
    let mut cert_value = serde_json::to_value(&c).map_err(|e| e.to_string())?;
    if let Some(obj) = cert_value.as_object_mut() {
        obj.insert("claims".to_string(), claims_body.clone());
        obj.insert("assertions".to_string(), claim_assertions.clone());
        obj.insert("boundary".to_string(), boundary.clone());
        obj.insert("evaluation".to_string(), evaluation.clone());
        obj.insert("toolchain".to_string(), toolchain.clone());
    }
    let mut cert_text = serde_json::to_string_pretty(&cert_value).map_err(|e| e.to_string())?;
    cert_text.push('\n');
    std::fs::write(&cert_path, cert_text)
        .map_err(|e| format!("cannot write {}: {e}", cert_path.display()))?;

    if let Some(a) = &agreement_result {
        let mut map = Map::new();
        for row in &a.rows {
            let name = row["stream"].as_str().unwrap_or("").to_string();
            map.insert(
                name,
                json!({
                    "label": row["label"],
                    "corr_min": row["bounds"]["corr_min"],
                    "max_abs": row["bounds"]["max_abs"],
                    "mean_abs": row["bounds"]["mean_abs"],
                    "measured": {
                        "corr": row["corr"],
                        "max_abs": row["max_abs"],
                        "mean_abs": row["mean_abs"]
                    },
                    "pass": row["pass"]
                }),
            );
        }
        std::fs::write(
            dir.join("agreement.json"),
            serde_json::to_string_pretty(&json!({"outputs": map})).unwrap_or_default(),
        )
        .map_err(|e| format!("write agreement.json: {e}"))?;
    }

    let verify = jotnar_lab::doom::verify(&cert_path, true).map_err(|e| e.to_string())?;
    // A sealed negative (the gate said no) is a successful certification of a
    // negative, not a tool failure. The verdict is reported separately.
    let certified_negative = verify.starts_with("FAIL");
    let ok = verify.starts_with("PASS") || verify.starts_with("REFUSED") || certified_negative;

    Ok(json!({
        "ok": ok,
        "name": name,
        "requested_name": requested_name,
        "certificate": cert_path.display().to_string(),
        "certificate_sha256": c.certificate_sha256.clone().unwrap_or_default(),
        "listing_sha256": listing_hash,
        "payload_sha256": payload_hash,
        "verify": verify,
        "verdict": format!("{:?}", verdict).to_lowercase(),
        "status": format!("{:?}", c.status).to_lowercase(),
        "certified_negative": certified_negative,
        "claims": claims_body,
        "assertions": claim_assertions,
        "boundary": boundary,
        "evaluation": evaluation,
        "toolchain": toolchain,
        "stages": {
            "check": {"instructions": bound.instrs.len(), "inputs": bound.input_names()},
            "verify": {"resolved": report.resolved, "total": report.total, "errors": report.errors},
            "run": parity.as_ref().map(|p| p.rows.clone()).unwrap_or_default(),
            "targets": emitted.iter().map(|e| {
                let sha = std::fs::read(&e.source).map(|b| sha256_hex(&b)).unwrap_or_default();
                json!({
                    "target": e.target.as_str(),
                    "source": e.source.file_name().map(|x| x.to_string_lossy().into_owned()),
                    "source_sha256": sha
                })
            }).collect::<Vec<_>>(),
            "parity": parity.as_ref().map(|p| json!({
                "target": p.target.as_str(),
                "exact_capable": p.exact_capable,
                "exact": p.exact,
                "first_mismatch": p.first_mismatch,
                "first_divergence": p.first_divergence
            })),
            "agreement": agreement_result.as_ref().map(|a| json!({
                "pass": a.all_pass,
                "rows": a.rows
            })),
            "claims": claim_assertions,
            "emit_errors": emit_errors,
            "falsifier": if fals.not_caught { "not_caught" } else { "caught" },
            "null": null_row.status,
        },
        "artifacts": {
            "listing": "listing.asm",
            "payload": "payload.json",
            "outputs": "outputs.json",
        },
        "dir": dir.display().to_string(),
    }))
}

/// Re-evaluate a certificate's `claims[]` against the certified artifact
/// outputs. This is the verifier half of C2: it never trusts the stored
/// status, and it checks that the inline claims match the hash-bound
/// `claims.json` artifact.
pub fn verify_claims_at(cert_path: &Path) -> Result<Json, String> {
    let text =
        std::fs::read_to_string(cert_path).map_err(|e| format!("{}: {e}", cert_path.display()))?;
    let cert: Json = serde_json::from_str(&text).map_err(|e| e.to_string())?;
    let dir = cert_path.parent().unwrap_or(Path::new("."));
    let claims = cert
        .get("claims")
        .and_then(|v| v.as_array())
        .ok_or_else(|| {
            "certificate has no claims[]; it is not a claim-bearing certificate".to_string()
        })?;
    if claims.is_empty() {
        return Err("certificate has an empty claims[]; nothing to re-evaluate".into());
    }

    // The inline claims must match the hash-bound claims.json artifact, and the
    // seal must cover the canonical claims hash in space.hashes.
    let claims_path = dir.join("claims.json");
    let claims_doc: Json = serde_json::from_str(
        &std::fs::read_to_string(&claims_path)
            .map_err(|e| format!("{}: {e}", claims_path.display()))?,
    )
    .map_err(|e| e.to_string())?;
    if claims_doc.get("claims") != Some(&Json::Array(claims.clone())) {
        return Err("certificate claims[] does not match claims.json".into());
    }
    if claims_doc.get("boundary") != cert.get("boundary") {
        return Err("certificate boundary does not match claims.json".into());
    }
    if claims_doc.get("assertions") != cert.get("assertions") {
        return Err("certificate assertions do not match claims.json".into());
    }
    if claims_doc.get("evaluation") != cert.get("evaluation") {
        return Err("certificate evaluation does not match claims.json".into());
    }
    // The evaluation is bound by the hash-checked evaluation.json artifact and
    // the claims.json value comparison; a canonical hash of re-serialized
    // floats is not stable across serde_json's default parser.
    // Inline claims are compared by value to the hash-checked claims.json
    // artifact. We do not re-serialize them for a hash: serde_json's default
    // float parser is not bit-round-trip stable for every decimal, so a
    // canonical-string hash can disagree with the file for a legitimate claim.

    // C3: the derived boundary must account for every output not named by a
    // claim, and every unclaimed stream must appear in does_not_prove.
    let claimed: std::collections::BTreeSet<String> = claims
        .iter()
        .filter_map(|c| {
            c.get("stream")
                .and_then(|v| v.as_str())
                .map(|s| s.to_string())
        })
        .collect();
    let boundary = cert
        .get("boundary")
        .ok_or_else(|| "certificate has claims but no derived boundary".to_string())?;
    let b_claimed: std::collections::BTreeSet<String> = boundary
        .get("claimed_streams")
        .and_then(|v| v.as_array())
        .map(|a| {
            a.iter()
                .filter_map(|x| x.as_str().map(|s| s.to_string()))
                .collect()
        })
        .unwrap_or_default();
    if claimed != b_claimed {
        return Err(format!(
            "boundary.claimed_streams {:?} does not match claims[] streams {:?}",
            b_claimed, claimed
        ));
    }
    let outputs: std::collections::BTreeSet<String> = cert
        .get("space")
        .and_then(|s| s.get("sample"))
        .and_then(|s| s.get("forced_corners"))
        .and_then(|v| v.as_array())
        .map(|a| {
            a.iter()
                .filter_map(|x| x.as_str().map(|s| s.to_string()))
                .collect()
        })
        .unwrap_or_default();
    let expected_unclaimed: std::collections::BTreeSet<String> =
        outputs.difference(&claimed).cloned().collect();
    let b_unclaimed: std::collections::BTreeSet<String> = boundary
        .get("unclaimed_streams")
        .and_then(|v| v.as_array())
        .map(|a| {
            a.iter()
                .filter_map(|x| x.as_str().map(|s| s.to_string()))
                .collect()
        })
        .unwrap_or_default();
    if expected_unclaimed != b_unclaimed {
        return Err(format!(
            "boundary.unclaimed_streams {:?} does not match outputs minus claims {:?}",
            b_unclaimed, expected_unclaimed
        ));
    }
    let boundary_text = cert
        .get("does_not_prove")
        .and_then(|v| v.as_array())
        .map(|a| {
            a.iter()
                .filter_map(|x| x.as_str())
                .collect::<Vec<_>>()
                .join("\n")
        })
        .unwrap_or_default();
    for stream in &b_unclaimed {
        if !boundary_text.contains(stream) {
            return Err(format!(
                "unclaimed stream '{stream}' is missing from does_not_prove; the boundary is incomplete"
            ));
        }
    }

    // Recover the certified surface (kinds/shapes) from outputs.json.
    let outputs_json: Json = serde_json::from_str(
        &std::fs::read_to_string(dir.join("outputs.json"))
            .map_err(|e| format!("{}: {e}", dir.join("outputs.json").display()))?,
    )
    .map_err(|e| e.to_string())?;
    let interpreter = crate::parse_payload(&outputs_json)?;
    let listing = std::fs::read_to_string(dir.join("listing.asm"))
        .map_err(|e| format!("{}: {e}", dir.join("listing.asm").display()))?;
    let opts = crate::asm_opts(dir);
    let bound = asm::assemble(&listing, &opts).map_err(|e| e.to_string())?;
    let m_bits = bound.config.get_i64("t2").unwrap_or(jotnar::t2::DEFAULT_M);

    let mut rows = Vec::new();
    let mut mismatches = Vec::new();
    let mut any_fail = false;
    let mut any_not_tested = false;
    for claim in claims {
        let id = claim.get("id").and_then(|v| v.as_str()).unwrap_or("");
        let stream = claim
            .get("stream")
            .and_then(|v| v.as_str())
            .ok_or_else(|| format!("claim '{id}' has no stream"))?;
        let stored = claim.get("status").and_then(|v| v.as_str()).unwrap_or("");
        let int_value = interpreter
            .get(stream)
            .ok_or_else(|| format!("claim '{id}': outputs.json has no '{stream}'"))?;
        let wire = Wire::of(int_value)
            .ok_or_else(|| format!("claim '{id}': unsupported kind for '{stream}'"))?;
        let shape = shape_of(int_value);
        // Prefer the emitted artifact's bytes (parity.out.*); fall back to the
        // interpreter outputs when parity was not part of the run.
        let paths = output_paths(dir, "parity", stream, wire);
        let (value, source) = match read_output(&paths, stream, wire, &shape) {
            Ok(v) => (v, "artifact"),
            Err(_) => (int_value.clone(), "interpreter"),
        };
        let is_bound = claim.get("predicate").and_then(|v| v.as_str()) == Some("assert_max_abs");
        let (measured, row) = if is_bound {
            let bound = claim
                .get("bound")
                .and_then(|v| v.as_f64())
                .ok_or_else(|| format!("claim '{id}': assert_max_abs has no bound"))?;
            let rep = max_abs_report(&value, m_bits, bound)
                .ok_or_else(|| format!("claim '{id}': no absolute-bound test for '{stream}'"))?;
            let measured = if rep.over_count == 0 { "pass" } else { "fail" };
            (
                measured,
                json!({
                    "id": id,
                    "stream": stream,
                    "predicate": "assert_max_abs",
                    "stored": stored,
                    "re_evaluated": measured,
                    "source": source,
                    "total": rep.total,
                    "max_abs": rep.max_abs,
                    "bound": bound,
                    "over_count": rep.over_count,
                    "first_over": rep.first_over,
                }),
            )
        } else {
            let rep = zero_report(&value, m_bits)
                .ok_or_else(|| format!("claim '{id}': no exact zero test for '{stream}'"))?;
            let measured = if rep.nonzero == 0 { "pass" } else { "fail" };
            (
                measured,
                json!({
                    "id": id,
                    "stream": stream,
                    "predicate": "assert_zero",
                    "stored": stored,
                    "re_evaluated": measured,
                    "source": source,
                    "total": rep.total,
                    "nonzero": rep.nonzero,
                    "first_nonzero": rep.first_nonzero,
                }),
            )
        };
        if measured == "fail" {
            any_fail = true;
        }
        if stored == "not_tested" || measured == "not_tested" {
            any_not_tested = true;
        }
        if stored != measured {
            mismatches.push(format!(
                "claim '{id}' on '{stream}': stored status '{stored}', re-evaluated '{measured}'"
            ));
        }
        rows.push(row);
    }

    let verdict = if any_fail {
        "fail"
    } else if any_not_tested || !mismatches.is_empty() {
        "bottom"
    } else {
        "pass"
    };
    let ok = mismatches.is_empty() && verdict != "bottom";
    Ok(json!({
        "ok": ok,
        "verdict": verdict,
        "certificate": cert_path.display().to_string(),
        "claims": rows,
        "mismatches": mismatches,
        "note": if verdict == "bottom" {
            "not_tested or a stored/measured disagreement is never a pass"
        } else {
            "claims re-evaluated independently of the stored status"
        },
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use jotnar::t2;
    use ndarray::ArrayD;

    #[test]
    fn max_abs_report_counts_over_bound() {
        let v = Value::I64(ArrayD::from_shape_vec(IxDyn(&[3]), vec![-1i64, 0, 3]).unwrap());
        let r = max_abs_report(&v, 24, 0.5).expect("abs report");
        assert_eq!(r.total, 3);
        assert_eq!(r.max_abs, 3.0);
        assert_eq!(r.over_count, 2);
        assert_eq!(r.first_over.unwrap()["index"], 0);
    }

    #[test]
    fn common_exponent_translation_is_exact() {
        let e = 38905;
        let m_bits = 24;
        let a = jotnar::t2::encode_at(380.0, m_bits, e).expect("encode a");
        let c = jotnar::t2::encode_at(320.0, m_bits, e).expect("encode c");
        let triple = |t: jotnar::t2::T2| {
            Triple::from_vecs_opt(&[1], vec![t.s], vec![t.e], vec![t.z], Some(vec![t.m]))
                .expect("triple")
        };
        let un = jotnar::t2::add_common_array(&triple(a), &triple(c), true, e, m_bits)
            .expect("sub at common_e");
        let back = jotnar::t2::add_common_array(&triple(c), &un, false, e, m_bits)
            .expect("add at common_e");
        let check = jotnar::t2::add_common_array(&back, &triple(a), true, e, m_bits)
            .expect("check at common_e");
        assert!(
            check.z.iter().all(|z| *z != 0),
            "round trip must be exactly zero"
        );
        assert!(
            jotnar::t2::encode_at(700.0, m_bits, e).is_err(),
            "value outside (0,2) at common_e must be refused"
        );
    }

    #[test]
    fn assert_zero_passes_on_canonical_zero() {
        let t = Triple::from_vecs_opt(
            &[2],
            vec![1, 1],
            vec![32768, 32768],
            vec![1, 1],
            Some(vec![0, 0]),
        )
        .unwrap();
        let r = zero_report(&Value::Triple(t), 24).expect("zero report");
        assert_eq!(r.nonzero, 0);
        assert_eq!(r.total, 2);
    }

    #[test]
    fn assert_zero_reports_first_nonzero() {
        let t = Triple::from_vecs_opt(
            &[2],
            vec![1, 1],
            vec![32768, 22441],
            vec![1, 0],
            Some(vec![0, 0]),
        )
        .unwrap();
        let r = zero_report(&Value::Triple(t), 24).expect("zero report");
        assert_eq!(r.nonzero, 1);
        assert_eq!(r.first_nonzero.unwrap()["index"], 1);
    }

    #[test]
    fn unevaluated_claim_is_not_tested_not_pass() {
        let specs = vec![ClaimSpec {
            id: "missing".into(),
            stream: "MISSING".into(),
            predicate: "assert_zero".into(),
            expected: None,
            subject: None,
            bound: None,
            bound_source: None,
            derivation: None,
        }];
        let rows = evaluate_claims(&specs, &std::collections::BTreeMap::new(), 24, "nonfpu");
        assert_eq!(rows[0]["status"], "not_tested");
        let summary = claim_summary(&rows, "nonfpu");
        assert_eq!(summary["not_tested"], 1);
        assert_eq!(summary["passed"], 0);
        assert_eq!(summary["failed"], 0);
    }

    #[test]
    fn first_mismatch_names_the_plane_and_element() {
        let a = Triple::from_vecs_opt(
            &[2],
            vec![1, -1],
            vec![32768, 32768],
            vec![0, 0],
            Some(vec![0, 0]),
        )
        .unwrap();
        let b = Triple::from_vecs_opt(
            &[2],
            vec![1, 1],
            vec![32768, 32768],
            vec![0, 0],
            Some(vec![0, 0]),
        )
        .unwrap();
        let m = first_mismatch(&Value::Triple(a), &Value::Triple(b), 24).expect("differs");
        assert_eq!(m["index"], 1);
        assert_eq!(m["plane"], "s");
    }

    #[test]
    fn cuda_target_stages_f32_but_keeps_i64() {
        assert!(matches!(
            target_wire(Target::Cuda, Wire::F64, false),
            Wire::F32
        ));
        assert!(matches!(
            target_wire(Target::Cuda, Wire::F32, false),
            Wire::F32
        ));
        assert!(matches!(
            target_wire(Target::Cuda, Wire::I64, false),
            Wire::I64
        ));
        assert!(matches!(
            target_wire(Target::C, Wire::F64, false),
            Wire::F64
        ));
        assert!(matches!(
            target_wire(Target::Rust, Wire::F64, true),
            Wire::F32
        ));
        assert!(matches!(
            target_wire(Target::Rust, Wire::F64, false),
            Wire::F64
        ));
    }

    #[test]
    fn f32_encoder_casts_f64_inputs() {
        let v = Value::F64(ArrayD::from_shape_vec(ndarray::IxDyn(&[2]), vec![1.5, -2.25]).unwrap());
        let bytes = encode_f32(&v).expect("f32 encoding");
        assert_eq!(bytes.len(), 8);
        let got: Vec<f32> = bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(got, vec![1.5f32, -2.25f32]);
    }

    #[test]
    fn first_mismatch_decodes_t2_values() {
        let va = t2::encode_array(
            &ArrayD::from_shape_vec(ndarray::IxDyn(&[2]), vec![1.0, 2.0]).unwrap(),
            24,
        );
        let vb = t2::encode_array(
            &ArrayD::from_shape_vec(ndarray::IxDyn(&[2]), vec![1.0, 3.0]).unwrap(),
            24,
        );
        let m = first_mismatch(&Value::Triple(va), &Value::Triple(vb), 24).expect("differs");
        assert_eq!(m["index"], 1);
        assert!(m["interpreter"].as_f64().unwrap() < 2.01);
        assert!(m["artifact"].as_f64().unwrap() > 2.99);
    }
}
