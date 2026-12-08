//! Composed-chain certificates (X1).
//!
//! A chain runs two or more certified listings in sequence, injects the seam
//! values, and gates the composition itself. It cites child certificate hashes
//! but **never inherits a child verdict**: each child is a claim about its own
//! payload, and the chain is a claim about the chained payload.
//!
//! The chain executes the reference interpreter for each link. The child
//! emitted artifacts are cited, not re-run in sequence; that boundary is stated
//! in `does_not_prove`.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use serde_json::{json, Value as Json};

use jotnar::payload::Feeds;
use jotnar::runtime;
use jotnar::value::Value;

use jotnar_lab::model as cert;

use crate::certify::{file_artifact, perturb, sha256_hex, valid_name};

#[derive(Clone, Debug)]
pub struct LinkSpec {
    pub certificate: String,
    pub inputs: BTreeMap<String, String>,
}

#[derive(Clone, Debug)]
pub struct ChainClaimSpec {
    pub id: String,
    pub left: String,
    pub right: String,
    pub predicate: String,
    pub bound: Option<f64>,
    pub bound_source: Option<String>,
    pub derivation: Option<Json>,
}

struct LinkRun {
    outputs: Feeds,
    inputs: Feeds,
    cited_verdict: String,
    cert_sha: String,
    reused: bool,
}

fn shape_of(v: &Value) -> Vec<usize> {
    v.shape().unwrap_or_default()
}

fn kind_of(v: &Value) -> &'static str {
    v.kind().as_str()
}

/// The chain records the lane it actually used: the reference interpreter.
///
/// Float streams or a bounded (`assert_max_abs`) final claim are an acceptance
/// run with the interpreter's f64 residuals; integer/T2 streams are exact. The
/// old hardcoded `exact/interpreter` could label a float or bounded chain exact,
/// which is the false-lane class the lane workstream exists to close.
fn chain_lane(
    runs: &[LinkRun],
    claims: &[ChainClaimSpec],
    t2_m: Option<i64>,
    bridge_count: u64,
) -> cert::LaneRecord {
    let has_float = runs.iter().any(|r| {
        r.inputs
            .values()
            .chain(r.outputs.values())
            .any(|v| matches!(v, Value::F32(_) | Value::F64(_)))
    });
    let bounded = claims.iter().any(|c| c.predicate == "assert_max_abs");
    if has_float || bounded {
        let mut residuals: Vec<String> = [
            "f64_rounding",
            "fma_contraction",
            "nan_policy",
            "shape_limits",
            "interpreter_only",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        if bridge_count > 0 {
            residuals.push("bridge_quantization".to_string());
        }
        return cert::LaneRecord {
            lane: "acceptance".to_string(),
            width: "F64".to_string(),
            target: "interpreter".to_string(),
            m_bits: None,
            residuals,
            bridge_op_count: bridge_count as usize,
            note: "the chain re-runs the reference interpreter (f64); a float or bounded claim is an acceptance class".to_string(),
        };
    }
    if t2_m.is_some() || bridge_count > 0 {
        let m = t2_m.unwrap_or(jotnar::t2::DEFAULT_M);
        return cert::LaneRecord {
            lane: "exact".to_string(),
            width: format!("T2(m_bits={m})"),
            target: "interpreter".to_string(),
            m_bits: Some(m),
            residuals: [
                "bridge_quantization",
                "canonicalization",
                "nan_policy",
                "shape_limits",
                "interpreter_only",
            ]
            .iter()
            .map(|s| s.to_string())
            .collect(),
            bridge_op_count: bridge_count as usize,
            note: "the chain re-runs the reference interpreter on T2 streams".to_string(),
        };
    }
    cert::LaneRecord {
        lane: "exact".to_string(),
        width: "integer_exact".to_string(),
        target: "interpreter".to_string(),
        m_bits: None,
        residuals: ["integer_exact", "shape_limits", "interpreter_only"]
            .iter()
            .map(|s| s.to_string())
            .collect(),
        bridge_op_count: bridge_count as usize,
        note: "the chain re-runs the reference interpreter on integer streams".to_string(),
    }
}

fn values_f64(v: &Value, m_bits: i64) -> Option<Vec<f64>> {
    match v {
        Value::Triple(t) if t.is_t2() => {
            let a = jotnar::t2::decode_array(t, m_bits).ok()?;
            Some(a.iter().copied().collect())
        }
        Value::Triple(_) => None,
        Value::F64(a) => Some(a.iter().copied().collect()),
        Value::F32(a) => Some(a.iter().map(|x| *x as f64).collect()),
        Value::I64(a) => Some(a.iter().map(|x| *x as f64).collect()),
        Value::U8(a) => Some(a.iter().map(|x| *x as f64).collect()),
        Value::Bool(a) => Some(a.iter().map(|x| if *x { 1.0 } else { 0.0 }).collect()),
        Value::None => None,
        Value::Shape(_, _) => None,
    }
}

struct DiffReport {
    max_abs: f64,
    nonzero_count: usize,
    over_count: usize,
    first_nonzero: Option<Json>,
    first_over: Option<Json>,
}

fn diff_report(a: &Value, b: &Value, m_bits: i64, bound: Option<f64>) -> Option<DiffReport> {
    let av = values_f64(a, m_bits)?;
    let bv = values_f64(b, m_bits)?;
    if av.len() != bv.len() {
        return None;
    }
    let mut max = 0.0f64;
    let mut nonzero = 0usize;
    let mut over = 0usize;
    let mut first_nonzero: Option<Json> = None;
    let mut first_over: Option<Json> = None;
    for (i, (x, y)) in av.iter().zip(bv.iter()).enumerate() {
        let d = (x - y).abs();
        if d > max {
            max = d;
        }
        if d > 1e-12 {
            nonzero += 1;
            if first_nonzero.is_none() {
                first_nonzero = Some(json!({"index": i, "left": x, "right": y, "abs": d}));
            }
        }
        if let Some(b) = bound {
            if d > b {
                over += 1;
                if first_over.is_none() {
                    first_over =
                        Some(json!({"index": i, "left": x, "right": y, "abs": d, "bound": b}));
                }
            }
        }
    }
    Some(DiffReport {
        max_abs: max,
        nonzero_count: nonzero,
        over_count: over,
        first_nonzero,
        first_over,
    })
}

fn parse_links(v: &Json) -> Result<Vec<LinkSpec>, String> {
    let arr = v
        .as_array()
        .ok_or_else(|| "'links' must be an array".to_string())?;
    if arr.len() < 2 {
        return Err("'links' must contain at least two child certificates".into());
    }
    let mut out = Vec::new();
    for (i, l) in arr.iter().enumerate() {
        let certificate = l
            .get("certificate")
            .and_then(|x| x.as_str())
            .ok_or_else(|| format!("links[{i}]: missing 'certificate'"))?
            .to_string();
        let mut inputs = BTreeMap::new();
        if let Some(obj) = l.get("inputs") {
            let obj = obj
                .as_object()
                .ok_or_else(|| format!("links[{i}].inputs must be an object"))?;
            for (k, r) in obj {
                let r = r
                    .as_str()
                    .ok_or_else(|| format!("links[{i}].inputs.{k} must be a reference string"))?;
                if !r.starts_with("link") {
                    return Err(format!(
                        "links[{i}].inputs.{k}: seam reference must start with 'link'"
                    ));
                }
                inputs.insert(k.clone(), r.to_string());
            }
        }
        out.push(LinkSpec {
            certificate,
            inputs,
        });
    }
    Ok(out)
}

fn parse_claims(v: &Json) -> Result<Vec<ChainClaimSpec>, String> {
    let arr = v
        .as_array()
        .ok_or_else(|| "'claims' must be an array".to_string())?;
    let mut out = Vec::new();
    for (i, c) in arr.iter().enumerate() {
        let id = c
            .get("id")
            .and_then(|x| x.as_str())
            .map(|s| s.to_string())
            .unwrap_or_else(|| format!("claim_{i}"));
        let left = c
            .get("left")
            .and_then(|x| x.as_str())
            .ok_or_else(|| format!("claims[{i}]: missing 'left'"))?
            .to_string();
        let right = c
            .get("right")
            .and_then(|x| x.as_str())
            .ok_or_else(|| format!("claims[{i}]: missing 'right'"))?
            .to_string();
        let raw = c
            .get("predicate")
            .and_then(|x| x.as_str())
            .unwrap_or("assert_zero");
        let norm = raw.to_ascii_lowercase().replace('-', "_");
        let (predicate, bound, bound_source) = match norm.as_str() {
            "assert_zero" | "assertzero" => ("assert_zero".to_string(), None, None),
            "assert_max_abs" | "assertmaxabs" | "max_abs" => {
                let bound = c
                    .get("bound")
                    .and_then(|x| x.as_f64())
                    .ok_or_else(|| format!("claims[{i}]: assert_max_abs requires 'bound'"))?;
                if !bound.is_finite() || bound < 0.0 {
                    return Err(format!("claims[{i}]: bound must be finite and >= 0"));
                }
                let source = c
                    .get("bound_source")
                    .and_then(|x| x.as_str())
                    .filter(|s| !s.trim().is_empty())
                    .ok_or_else(|| format!("claims[{i}]: assert_max_abs requires 'bound_source'"))?
                    .to_string();
                ("assert_max_abs".to_string(), Some(bound), Some(source))
            }
            _ => return Err(format!("claims[{i}]: unknown predicate '{raw}'")),
        };
        out.push(ChainClaimSpec {
            id,
            left,
            right,
            predicate,
            bound,
            bound_source,
            derivation: c.get("derivation").cloned(),
        });
    }
    if out.is_empty() {
        return Err("'claims' must name at least one final claim".into());
    }
    Ok(out)
}

/// Resolve `link<i>.<stream>` or `link<i>.input.<stream>` against the runs so
/// far. Only earlier links are visible.
fn resolve_ref(runs: &[LinkRun], r: &str) -> Result<Value, String> {
    let rest = r
        .strip_prefix("link")
        .ok_or_else(|| format!("reference '{r}' must start with 'link'"))?;
    let (idx_s, tail) = rest
        .split_once('.')
        .ok_or_else(|| format!("reference '{r}' must be link<i>.<stream>"))?;
    let idx: usize = idx_s
        .parse()
        .map_err(|_| format!("reference '{r}': bad link index"))?;
    if idx >= runs.len() {
        return Err(format!("reference '{r}': link {idx} has not run"));
    }
    let (stream, from_input) = match tail.strip_prefix("input.") {
        Some(s) => (s, true),
        None => (tail, false),
    };
    let map = if from_input {
        &runs[idx].inputs
    } else {
        &runs[idx].outputs
    };
    map.get(stream)
        .cloned()
        .ok_or_else(|| format!("reference '{r}': stream '{stream}' was not produced"))
}

fn run_links(
    links: &[LinkSpec],
    opts: &jotnar::asm::AsmOptions,
    perturb_first: bool,
) -> Result<Vec<LinkRun>, String> {
    let mut runs: Vec<LinkRun> = Vec::new();
    for (i, link) in links.iter().enumerate() {
        let path = Path::new(&link.certificate);
        if !path.exists() {
            return Err(format!(
                "links[{i}]: missing child certificate {}",
                path.display()
            ));
        }
        let cert_bytes = std::fs::read(path).map_err(|e| e.to_string())?;
        let cert_sha = sha256_hex(&cert_bytes);
        let child: Json = serde_json::from_slice(&cert_bytes).map_err(|e| e.to_string())?;
        let dir = path.parent().unwrap_or(Path::new("."));
        let listing = std::fs::read_to_string(dir.join("listing.asm"))
            .map_err(|e| format!("links[{i}]: {}: {e}", dir.join("listing.asm").display()))?;
        let payload_text = std::fs::read_to_string(dir.join("payload.json"))
            .map_err(|e| format!("links[{i}]: {}: {e}", dir.join("payload.json").display()))?;
        let payload_json: Json = serde_json::from_str(&payload_text).map_err(|e| e.to_string())?;
        let mut feeds = crate::parse_payload(&payload_json)?;

        // The child certificate must be a well-formed sealed claim (pass or
        // certified negative). Its verdict is cited, not inherited.
        let cited_verdict = jotnar_lab::doom::verify(path, true)
            .map_err(|e| format!("links[{i}]: child certificate invalid: {e}"))?;
        let current = cited_verdict.starts_with("PASS") || cited_verdict.starts_with("FAIL");

        for (input, refstr) in &link.inputs {
            let v = resolve_ref(&runs, refstr)?;
            feeds.insert(input.clone(), v);
        }
        if perturb_first && i == 0 {
            if let Some((k, v)) = feeds.iter().next() {
                if let Some(p) = perturb(v) {
                    feeds.insert(k.clone(), p);
                }
            }
        }

        let bound = jotnar::asm::assemble(&listing, opts)
            .map_err(|e| format!("links[{i}]: listing does not assemble: {e}"))?;
        let outputs = runtime::run(&bound, &feeds)
            .map_err(|e| format!("links[{i}]: interpreter rejected the chained payload: {e}"))?;

        // A link with no overrides runs on its own certified payload: re-running
        // it must reproduce the child's recorded outputs. An overridden link is
        // on a new payload, so its child claims do not apply.
        let reused = link.inputs.is_empty();
        if reused {
            let outs_path = dir.join("outputs.json");
            if let Ok(text) = std::fs::read_to_string(&outs_path) {
                let recorded: Json = serde_json::from_str(&text).map_err(|e| e.to_string())?;
                let recorded_feeds = crate::parse_payload(&recorded)?;
                for (name, rv) in &recorded_feeds {
                    if let Some(got) = outputs.get(name) {
                        if got.exact_hash() != rv.exact_hash() {
                            return Err(format!(
                                "links[{i}]: re-run of '{name}' does not reproduce the child certificate"
                            ));
                        }
                    }
                }
            }
        }

        // Keep the child's cited identity visible to the caller.
        let _ = child;
        runs.push(LinkRun {
            outputs,
            inputs: feeds,
            cited_verdict: if current {
                cited_verdict
            } else {
                format!("{cited_verdict} (not current)")
            },
            cert_sha,
            reused,
        });
    }
    Ok(runs)
}

fn evaluate_claim(spec: &ChainClaimSpec, runs: &[LinkRun], m_bits: i64) -> Json {
    let mut row = json!({
        "id": spec.id,
        "left": spec.left,
        "right": spec.right,
        "predicate": spec.predicate,
        "gate": spec.predicate,
        "can_say_no": true,
    });
    let (left, right) = match (
        resolve_ref(runs, &spec.left),
        resolve_ref(runs, &spec.right),
    ) {
        (Ok(l), Ok(r)) => (l, r),
        (Err(e), _) | (_, Err(e)) => {
            row["status"] = json!("not_tested");
            row["reason"] = json!(e);
            return row;
        }
    };
    row["left_kind"] = json!(kind_of(&left));
    row["right_kind"] = json!(kind_of(&right));
    row["left_shape"] = json!(shape_of(&left));
    row["right_shape"] = json!(shape_of(&right));
    row["left_hash"] = json!(format!("{:016x}", left.exact_hash()));
    row["right_hash"] = json!(format!("{:016x}", right.exact_hash()));
    if spec.predicate == "assert_max_abs" {
        let bound = spec.bound.unwrap_or(f64::NAN);
        row["bound"] = json!(bound);
        row["bound_source"] = spec
            .bound_source
            .clone()
            .map(Json::String)
            .unwrap_or(Json::Null);
        row["derivation"] = spec.derivation.clone().unwrap_or(Json::Null);
        match diff_report(&left, &right, m_bits, Some(bound)) {
            None => {
                row["status"] = json!("not_tested");
                row["reason"] = json!("streams are not comparable at this kind");
            }
            Some(rep) => {
                row["status"] = json!(if rep.over_count == 0 { "pass" } else { "fail" });
                row["max_abs"] = json!(rep.max_abs);
                row["nonzero_count"] = json!(rep.nonzero_count);
                row["over_count"] = json!(rep.over_count);
                row["first_nonzero"] = rep.first_nonzero.unwrap_or(Json::Null);
                row["first_over"] = rep.first_over.unwrap_or(Json::Null);
            }
        }
    } else {
        let equal = left.exact_hash() == right.exact_hash();
        row["status"] = json!(if equal { "pass" } else { "fail" });
        row["first_mismatch"] = if equal {
            Json::Null
        } else {
            json!({"left": format!("{:016x}", left.exact_hash()),
                   "right": format!("{:016x}", right.exact_hash())})
        };
    }
    row
}

fn claim_summary(rows: &[Json]) -> Json {
    let mut passed = 0;
    let mut failed = 0;
    let mut not_tested = 0;
    let mut ran = Vec::new();
    let mut not_run = Vec::new();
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
        "ran": ran,
        "not_run": not_run,
    })
}

fn copy_child(src_dir: &Path, dst_dir: &Path, name: &str) -> Result<PathBuf, String> {
    let src = src_dir.join(name);
    let dst = dst_dir.join(name);
    if src.exists() {
        std::fs::copy(&src, &dst).map_err(|e| format!("copy {}: {e}", src.display()))?;
        Ok(dst)
    } else {
        Err(format!("missing child file {}", src.display()))
    }
}

pub fn certify_chain(args: &Json) -> Result<Json, String> {
    let requested = args
        .get("name")
        .and_then(|v| v.as_str())
        .ok_or_else(|| "missing 'name'".to_string())?;
    if !valid_name(requested) {
        return Err("invalid 'name': use letters, digits, '-', '_' or '.'".into());
    }
    let links = parse_links(args.get("links").ok_or("missing 'links'")?)?;
    let claims = parse_claims(args.get("claims").ok_or("missing 'claims'")?)?;
    let on_collision = args
        .get("on_collision")
        .and_then(|v| v.as_str())
        .unwrap_or("fail");
    if !matches!(on_collision, "fail" | "suffix") {
        return Err("on_collision must be \"fail\" or \"suffix\"".into());
    }
    let base = crate::ctx().out.join(requested);
    let (name, _lock) = match crate::runlock::acquire(&base, "chain") {
        Ok(lock) => (requested.to_string(), lock),
        Err(e) if on_collision == "suffix" => {
            let mut acquired = None;
            for i in 1..100 {
                let cand = format!("{requested}-{i}");
                if let Ok(lock) = crate::runlock::acquire(&crate::ctx().out.join(&cand), "chain") {
                    acquired = Some((cand, lock));
                    break;
                }
            }
            match acquired {
                Some(x) => x,
                None => {
                    return Err(format!(
                        "could not acquire a chain name for '{requested}': {e}"
                    ))
                }
            }
        }
        Err(e) => return Err(e),
    };
    let dir = crate::ctx().out.join(&name);
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;

    // Copy the child citations into the chain dir so the chain is readable
    // without the originals. The child's emitted artifacts are not copied.
    let children_dir = dir.join("children");
    std::fs::create_dir_all(&children_dir).map_err(|e| e.to_string())?;
    let mut copied: Vec<(usize, PathBuf, PathBuf)> = Vec::new();
    for (i, link) in links.iter().enumerate() {
        let child_path = Path::new(&link.certificate);
        let child_dir = child_path.parent().unwrap_or(Path::new("."));
        let dst = children_dir.join(format!("{i}"));
        std::fs::create_dir_all(&dst).map_err(|e| e.to_string())?;
        for f in [
            "certificate.json",
            "listing.asm",
            "payload.json",
            "outputs.json",
            "claims.json",
            "toolchain.json",
        ] {
            if child_dir.join(f).exists() {
                copy_child(child_dir, &dst, f)?;
            }
        }
        copied.push((i, child_dir.to_path_buf(), dst));
    }

    let opts = crate::asm_opts(&dir);
    let runs = run_links(&links, &opts, false)?;
    let t2_m = {
        let listing = std::fs::read_to_string(dir.join(format!("children/0/listing.asm")))
            .map_err(|e| e.to_string())?;
        jotnar::asm::assemble(&listing, &opts)
            .ok()
            .and_then(|b| b.config.get_i64("t2"))
    };
    let m_bits = t2_m.unwrap_or(jotnar::t2::DEFAULT_M);

    // B3 structural estimate over the whole chain: one rung at each bridge
    // op's own output magnitude, summed across the child graphs.
    const BOUND_K: f64 = 2.0;
    let rung = 1.618033988749895f64.powf(1.0 / 512.0) - 1.0;
    let mut structural = 0.0f64;
    let mut bridge_count = 0u64;
    for (i, _link) in links.iter().enumerate() {
        let child_listing = std::fs::read_to_string(dir.join(format!("children/{i}/listing.asm")))
            .map_err(|e| e.to_string())?;
        let child_bound =
            jotnar::asm::assemble(&child_listing, &opts).map_err(|e| format!("child {i}: {e}"))?;
        for ins in &child_bound.instrs {
            if crate::capabilities::residual_class(&ins.mn, crate::capabilities::KindClass::T2)
                != "bridge_quantized"
            {
                continue;
            }
            bridge_count += 1;
            let mut op_max = 0.0f64;
            for out in &ins.outs {
                if let Some(v) = runs[i].outputs.get(out) {
                    if let Some(m) = crate::certify::max_abs_value(v, m_bits) {
                        if m > op_max {
                            op_max = m;
                        }
                    }
                }
            }
            structural += rung * op_max;
        }
    }

    let mut rows: Vec<Json> = claims
        .iter()
        .map(|c| evaluate_claim(c, &runs, m_bits))
        .collect();
    for row in rows.iter_mut() {
        if row["predicate"].as_str() == Some("assert_max_abs") {
            let bound_val = row["bound"].as_f64().unwrap_or(f64::INFINITY);
            let measured = row["max_abs"].as_f64().unwrap_or(f64::NAN);
            let ok = structural > 0.0 && bound_val <= BOUND_K * structural;
            row["bound_policy"] = json!({
                "K": BOUND_K,
                "bridge_ops": bridge_count,
                "rung_rel": rung,
                "structural": structural,
                "bound": bound_val,
                "measured": measured,
                "ratio": if structural > 0.0 { json!(bound_val / structural) } else { Json::Null },
                "ok": ok,
            });
            if !ok {
                row["status"] = json!("fail");
                row["reason"] = json!(
                    "bound exceeds K x structural estimate (B3 tightness gate); tighten the bound"
                );
            }
        }
    }
    let summary = claim_summary(&rows);
    let claims_failed = rows.iter().any(|r| r["status"] == "fail");
    let claims_not_tested = rows.iter().any(|r| r["status"] == "not_tested");

    // Seams are the injected overrides; record the exact value that crossed.
    let mut seams = Vec::new();
    for (i, link) in links.iter().enumerate() {
        for (input, refstr) in &link.inputs {
            let crossed = resolve_ref(&runs, refstr)?;
            let consumed = runs[i]
                .inputs
                .get(input)
                .ok_or_else(|| format!("link {i}: seam input '{input}' missing"))?;
            seams.push(json!({
                "from": refstr,
                "to": format!("link{i}.input.{input}"),
                "kind": kind_of(&crossed),
                "shape": shape_of(&crossed),
                "exact_hash": format!("{:016x}", crossed.exact_hash()),
                "match": crossed.exact_hash() == consumed.exact_hash(),
            }));
        }
    }

    // Null control: perturb the first input and see whether the chain's first
    // claim changes. A chain that ignores its input is not informative.
    let null_row = {
        let mut first_claim_left = None;
        if let Some(spec) = claims.first() {
            first_claim_left = resolve_ref(&runs, &spec.left).ok();
        }
        match run_links(&links, &opts, true) {
            Ok(perturbed) => {
                let changed = claims.first().and_then(|spec| {
                    let before = first_claim_left.as_ref()?;
                    let after = resolve_ref(&perturbed, &spec.left).ok()?;
                    Some(before.exact_hash() != after.exact_hash())
                });
                match changed {
                    Some(true) => json!({
                        "name": "perturbed_first_input",
                        "control": "first input changed by +1",
                        "expected": "reject",
                        "actual": "reject",
                        "effect": "the first final claim changed",
                        "status": "pass",
                    }),
                    _ => json!({
                        "name": "perturbed_first_input",
                        "control": "first input changed by +1",
                        "expected": "reject",
                        "actual": "same",
                        "effect": "the first final claim did not change; the control is not informative",
                        "status": "not_tested",
                    }),
                }
            }
            Err(e) => json!({
                "name": "perturbed_first_input",
                "control": "first input changed by +1",
                "expected": "reject",
                "actual": "error",
                "effect": format!("perturbed chain failed: {e}"),
                "status": "not_tested",
            }),
        }
    };

    // Falsifiers: the first claim must be able to fail, and every bounded
    // claim must reject a right-side error of 1.5 x its bound.
    let mut falsifiers: Vec<cert::Falsifier> = Vec::new();
    {
        let spec = &claims[0];
        let (caught, corruption) = match resolve_ref(&runs, &spec.right).ok() {
            Some(rv) => {
                let wrong = perturb(&rv);
                let caught = match (&spec.predicate[..], wrong) {
                    ("assert_zero", Some(w)) => w.exact_hash() != rv.exact_hash(),
                    ("assert_max_abs", Some(w)) => diff_report(&w, &rv, m_bits, spec.bound)
                        .map(|r| r.over_count > 0)
                        .unwrap_or(false),
                    _ => false,
                };
                (caught, format!("right side of claim '{}' changed", spec.id))
            }
            None => (false, "right side unavailable".to_string()),
        };
        // The generic perturb is meaningful for exact claims; for a bounded
        // claim the bound-specific 1.5 x bound rows below are the real test.
        if spec.predicate == "assert_zero" || caught {
            falsifiers.push(cert::Falsifier {
                corruption,
                expected: "fail".into(),
                actual: if caught {
                    "fail".into()
                } else {
                    "not_tested".into()
                },
                caught_by: if spec.predicate == "assert_zero" {
                    "exact_hash".into()
                } else {
                    "max_abs bound".into()
                },
                not_caught: !caught,
            });
        }
    }
    for spec in &claims {
        if spec.predicate != "assert_max_abs" {
            continue;
        }
        let bound = spec.bound.unwrap_or(0.0);
        let delta = if bound > 0.0 { bound * 1.5 } else { 1.0 };
        let caught = {
            let left = resolve_ref(&runs, &spec.left).ok();
            let right = resolve_ref(&runs, &spec.right).ok();
            match (left, right) {
                (Some(l), Some(r)) => crate::certify::add_first_abs(&r, delta, m_bits)
                    .and_then(|w| diff_report(&w, &l, m_bits, spec.bound))
                    .map(|rep| rep.over_count > 0)
                    .unwrap_or(false),
                _ => false,
            }
        };
        falsifiers.push(cert::Falsifier {
            corruption: format!(
                "claim '{}': right first element + {:.6} (1.5 x bound)",
                spec.id, delta
            ),
            expected: "fail".into(),
            actual: if caught {
                "fail".into()
            } else {
                "not_tested".into()
            },
            caught_by: "max_abs bound".into(),
            not_caught: !caught,
        });
    }

    let outcome = if claims_not_tested && !claims_failed {
        cert::Outcome::NotTested
    } else {
        cert::Outcome::Solved
    };
    let verdict = if claims_failed {
        cert::Verdict::Fail
    } else if claims_not_tested {
        cert::Verdict::Bottom
    } else {
        cert::Verdict::Pass
    };

    let mut proves = vec![
        format!(
            "{} child certificate(s) were cited and re-read by hash",
            links.len()
        ),
        format!(
            "{} seam(s) resolved and were injected into the next link",
            seams.len()
        ),
        format!(
            "{} final claim(s) were evaluated on the chained payload",
            rows.len()
        ),
    ];
    let mut does_not_prove = vec![
        "any child certificate's verdict for its own payload is inherited by this chain".to_string(),
        "the child emitted artifacts were re-run in sequence; the chain executes the reference interpreter".to_string(),
        "inputs outside the supplied chain payload".to_string(),
        "timing, memory, or portability claims".to_string(),
    ];
    let mut unknowns =
        vec!["the behaviour of this chain on inputs the payload did not include".to_string()];
    let mut claim_unknowns = Vec::new();
    for row in &rows {
        let id = row["id"].as_str().unwrap_or("");
        match row["status"].as_str().unwrap_or("") {
            "pass" => {
                if row["predicate"].as_str() == Some("assert_max_abs") {
                    proves.push(format!(
                        "claim '{id}' held: max_abs={} <= bound={}",
                        row["max_abs"], row["bound"]
                    ));
                } else {
                    proves.push(format!(
                        "claim '{id}' held: {} equals {} exactly",
                        row["left"], row["right"]
                    ));
                }
            }
            "fail" => {
                if row["predicate"].as_str() == Some("assert_max_abs") {
                    does_not_prove.push(format!(
                        "claim '{id}' failed: max_abs={} > bound={}",
                        row["max_abs"], row["bound"]
                    ));
                } else {
                    does_not_prove.push(format!(
                        "claim '{id}' failed: {} is not exactly {}",
                        row["left"], row["right"]
                    ));
                }
            }
            _ => {
                let reason = row["reason"].as_str().unwrap_or("not evaluated");
                let line = format!("claim '{id}' was not tested: {reason}");
                claim_unknowns.push(line.clone());
                does_not_prove.push(line);
            }
        }
    }
    unknowns.extend(claim_unknowns);
    if null_row["status"] != "pass" {
        unknowns.push("the null control did not distinguish a perturbed input".to_string());
    }

    // Combined evaluation record over every child listing.
    let mut bridge = BTreeSet::new();
    let mut closed = BTreeSet::new();
    let mut bridge_count = 0u64;
    let mut closed_count = 0u64;
    for (i, _link) in links.iter().enumerate() {
        let listing = std::fs::read_to_string(dir.join(format!("children/{i}/listing.asm")))
            .map_err(|e| e.to_string())?;
        let bound =
            jotnar::asm::assemble(&listing, &opts).map_err(|e| format!("child {i}: {e}"))?;
        let report = jotnar::asm::verify(&listing, &opts).map_err(|e| format!("child {i}: {e}"))?;
        let t2 = crate::capabilities::has_t2_config(&listing);
        let ev = crate::capabilities::evaluation_report(&bound, &report.layouts, t2);
        if let Some(v) = ev["bridge_ops"].as_array() {
            for x in v {
                if let Some(s) = x.as_str() {
                    bridge.insert(s.to_string());
                }
            }
        }
        if let Some(v) = ev["lattice_closed_ops"].as_array() {
            for x in v {
                if let Some(s) = x.as_str() {
                    closed.insert(s.to_string());
                }
            }
        }
        bridge_count += ev["bridge_op_count"].as_u64().unwrap_or(0);
        closed_count += ev["lattice_closed_op_count"].as_u64().unwrap_or(0);
    }
    let evaluation = json!({
        "lane": "chain",
        "rounding": if bridge_count > 0 { "bridge_quantized" } else { "lattice_closed" },
        "bridge_ops": bridge.into_iter().collect::<Vec<_>>(),
        "bridge_op_count": bridge_count,
        "lattice_closed_ops": closed.into_iter().collect::<Vec<_>>(),
        "lattice_closed_op_count": closed_count,
        "bound_policy": {
            "K": BOUND_K,
            "rung_rel": rung,
            "bridge_ops": bridge_count,
            "structural": structural,
            "rule": "bound <= K * sum(one rung at each bridge op's output magnitude across the chain)",
        },
        "rule": "parity-exact is emission parity; the chain's final claims are the gate. Child verdicts are cited, not inherited.",
    });
    let toolchain = crate::toolchain::identity();

    // A bound's derivation is tied to the combined graph: if a chain claim says
    // it came from N bridge ops, the links must actually contain N.
    for spec in &claims {
        if let Some(d) = &spec.derivation {
            if let Some(n) = d.get("bridge_ops").and_then(|v| v.as_u64()) {
                let actual = evaluation["bridge_op_count"].as_u64().unwrap_or(0);
                if n != actual {
                    return Err(format!(
                        "claim '{}': derivation.bridge_ops={} does not match the chain's {} bridge-op occurrences",
                        spec.id, n, actual
                    ));
                }
            }
        }
    }

    let boundary = json!({
        "derived": true,
        "claimed_streams": claims.iter().map(|c| c.left.clone()).collect::<Vec<_>>(),
        "unclaimed_streams": [],
        "inputs": {
            "declared": runs.first().map(|r| r.inputs.keys().cloned().collect::<Vec<_>>()).unwrap_or_default(),
            "free": Json::Null,
            "status": "not_tested",
            "note": "X2 identifiability: the free set is not computed for the chain either"
        },
        "statements": [],
        "rule": "a chain claim is its own gate; child verdicts are cited, not inherited",
    });

    let chain_doc = json!({
        "schema": "jotnar.chain",
        "schema_version": 1,
        "links": links.iter().enumerate().map(|(i, l)| {
            let r = &runs[i];
            json!({
                "index": i,
                "certificate": l.certificate,
                "source_certificate": l.certificate,
                "certificate_sha256": r.cert_sha,
                "cited_verdict": r.cited_verdict,
                "reused_child_payload": r.reused,
                "inputs": l.inputs,
            })
        }).collect::<Vec<_>>(),
        "seams": seams,
        "claims": rows,
        "assertions": summary,
        "evaluation": evaluation,
        "toolchain": toolchain,
        "boundary": boundary,
    });
    let chain_path = dir.join("chain.json");
    std::fs::write(
        &chain_path,
        serde_json::to_string_pretty(&chain_doc).unwrap_or_default(),
    )
    .map_err(|e| format!("cannot write {}: {e}", chain_path.display()))?;

    let mut space_hashes = BTreeMap::new();
    space_hashes.insert(
        "chain.json".to_string(),
        sha256_hex(&std::fs::read(&chain_path).map_err(|e| e.to_string())?),
    );
    let mut artifacts = Vec::new();
    artifacts.push(file_artifact("chain", &chain_path, "chain.json")?);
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
    for (i, _src, dst) in &copied {
        for f in [
            "certificate.json",
            "listing.asm",
            "payload.json",
            "outputs.json",
            "claims.json",
            "toolchain.json",
        ] {
            let p = dst.join(f);
            if p.exists() {
                let rel = format!("children/{i}/{f}");
                artifacts.push(file_artifact(&format!("child:{i}:{f}"), &p, &rel)?);
                space_hashes.insert(
                    rel,
                    sha256_hex(&std::fs::read(&p).map_err(|e| e.to_string())?),
                );
            }
        }
    }

    let mut c = cert::Certificate {
        schema: "jotnar.certificate".into(),
        schema_version: 2,
        id: format!("chain/{name}"),
        status: cert::Status::Current,
        outcome,
        verdict: verdict.clone(),
        space: cert::Space {
            label: format!("{name} composition"),
            map: "chain.json".into(),
            family: "agent-chain".into(),
            primitive: "composed typed-stream dataflow".into(),
            sample: cert::Sample {
                seed: 0,
                size: format!("{} link(s), {} claim(s)", links.len(), claims.len()),
                domain: "chained payload".into(),
                forced_corners: claims.iter().map(|c| c.id.clone()).collect(),
            },
            reference: "child certificate hashes + injected seam values + final claims".into(),
            bounds: vec![
                "one chain payload; no property sweep".into(),
                "child verdicts are cited, not inherited".into(),
            ],
            hashes: space_hashes,
        },
        proposal: cert::Proposal {
            kind: "jotnar-chain".into(),
            candidate: format!("chain sha256 {}", sha256_hex(&std::fs::read(&chain_path).map_err(|e| e.to_string())?)),
            provenance: {
                let mut p = BTreeMap::new();
                p.insert("proposer".to_string(), "jotnar-mcp".to_string());
                p.insert("name".to_string(), name.clone());
                p
            },
        },
        gate: cert::Gate {
            name: "chain_seams_and_claims".into(),
            level: "seam_and_claim".into(),
            reference: "child certificate hashes, injected seam values, and final claims on the chained payload".into(),
            frozen_at: "pre-registered".into(),
            gate_sha256: sha256_hex(format!("{name}:{}:{}", links.len(), claims.len()).as_bytes()),
            can_say_no: true,
        },
        witness: cert::Witness {
            map: "chain.json".into(),
            input: "children/".into(),
            output: "chain.json".into(),
            trace: format!(
                "links {} -> seams {} -> claims {}",
                links.len(),
                seams.len(),
                rows.len()
            ),
        },
        proof: cert::Proof {
            gate: "chain_seams_and_claims".into(),
            contract: "the seams resolve and the final claims hold on this chained payload; no child verdict is inherited".into(),
        },
        derivation: cert::Derivation {
            trace: format!(
                "verify child certificates -> run {} link(s) -> inject {} seam(s) -> evaluate {} claim(s)",
                links.len(),
                seams.len(),
                rows.len()
            ),
        },
        lane: Some(chain_lane(&runs, &claims, t2_m, bridge_count)),
        assumptions: vec![
            "the child listings and payloads are the cited artifacts".into(),
            "the reference interpreter is the executor for every link".into(),
            "the chain payload is the one supplied here, not the child payloads".into(),
        ],
        unknowns,
        proves,
        does_not_prove,
        falsifiers,
        nulls: vec![cert::NullCheck {
            name: null_row["name"].as_str().unwrap_or("perturbed").into(),
            control: null_row["control"].as_str().unwrap_or("").into(),
            expected: "reject".into(),
            actual: null_row["actual"].as_str().unwrap_or("not_tested").into(),
            effect: null_row["effect"].as_str().unwrap_or("").into(),
            status: null_row["status"].as_str().unwrap_or("not_tested").into(),
        }],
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
            command: format!("jotnar-mcp certify_chain {name}"),
            cwd: dir.display().to_string(),
            commit: jotnar::BUILD_GIT_HASH.to_string(),
            host: cert::hostname(),
            environment: {
                let mut env = BTreeMap::new();
                for key in [
                    "jotnar_commit",
                    "mcp_version",
                    "registry_sha256",
                    "registry_count",
                    "ops_ledger_sha256",
                    "ops_ledger_entries",
                ] {
                    if let Some(v) = toolchain.get(key) {
                        let text = v.as_str().map(|s| s.to_string()).unwrap_or_else(|| v.to_string());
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
            "generated chain certificate is invalid: {}",
            errs.join("; ")
        ));
    }

    let cert_path = dir.join("certificate.json");
    let mut value = serde_json::to_value(&c).map_err(|e| e.to_string())?;
    if let Some(obj) = value.as_object_mut() {
        obj.insert("chain_schema".to_string(), json!("jotnar.chain"));
        obj.insert("links".to_string(), chain_doc["links"].clone());
        obj.insert("seams".to_string(), chain_doc["seams"].clone());
        obj.insert("claims".to_string(), chain_doc["claims"].clone());
        obj.insert("assertions".to_string(), chain_doc["assertions"].clone());
        obj.insert("evaluation".to_string(), chain_doc["evaluation"].clone());
        obj.insert("toolchain".to_string(), chain_doc["toolchain"].clone());
        obj.insert("boundary".to_string(), chain_doc["boundary"].clone());
    }
    let mut text = serde_json::to_string_pretty(&value).map_err(|e| e.to_string())?;
    text.push('\n');
    std::fs::write(&cert_path, text)
        .map_err(|e| format!("cannot write {}: {e}", cert_path.display()))?;

    let verify = jotnar_lab::doom::verify(&cert_path, true).map_err(|e| e.to_string())?;
    let negative = verify.starts_with("FAIL");
    let ok = verify.starts_with("PASS") || verify.starts_with("REFUSED") || negative;
    Ok(json!({
        "ok": ok,
        "name": name,
        "certificate": cert_path.display().to_string(),
        "certificate_sha256": c.certificate_sha256.clone().unwrap_or_default(),
        "verify": verify,
        "verdict": format!("{:?}", verdict).to_lowercase(),
        "certified_negative": negative,
        "links": chain_doc["links"],
        "seams": chain_doc["seams"],
        "claims": chain_doc["claims"],
        "assertions": chain_doc["assertions"],
        "evaluation": chain_doc["evaluation"],
        "toolchain": chain_doc["toolchain"],
        "boundary": chain_doc["boundary"],
        "dir": dir.display().to_string(),
    }))
}

/// Re-run a chain from its copied children and compare the final claims.
pub fn verify_chain_at(cert_path: &Path) -> Result<Json, String> {
    let text =
        std::fs::read_to_string(cert_path).map_err(|e| format!("{}: {e}", cert_path.display()))?;
    let cert: Json = serde_json::from_str(&text).map_err(|e| e.to_string())?;
    let chain_schema = cert
        .get("chain_schema")
        .and_then(|v| v.as_str())
        .ok_or_else(|| "not a chain certificate (missing chain_schema)".to_string())?;
    if chain_schema != "jotnar.chain" {
        return Err(format!("unsupported chain schema '{chain_schema}'"));
    }
    let dir = cert_path.parent().unwrap_or(Path::new("."));
    let chain_path = dir.join("chain.json");
    let chain_doc: Json = serde_json::from_str(
        &std::fs::read_to_string(&chain_path)
            .map_err(|e| format!("{}: {e}", chain_path.display()))?,
    )
    .map_err(|e| e.to_string())?;
    for key in ["links", "seams", "claims", "assertions", "evaluation"] {
        if chain_doc.get(key) != cert.get(key) {
            return Err(format!("certificate {key} does not match chain.json"));
        }
    }
    if let Some(seams) = chain_doc.get("seams").and_then(|v| v.as_array()) {
        for (i, s) in seams.iter().enumerate() {
            if s.get("match") != Some(&Json::Bool(true)) {
                return Err(format!("seam {i} did not match"));
            }
        }
    }
    let links = parse_links(chain_doc.get("links").ok_or("chain.json has no links")?)?;
    let claims = parse_claims(chain_doc.get("claims").ok_or("chain.json has no claims")?)?;

    // Re-run from the copies, not the originals, so the chain is self-contained.
    let opts = crate::asm_opts(dir);
    let mut reruns: Vec<LinkRun> = Vec::new();
    for (i, link) in links.iter().enumerate() {
        let dst = dir.join(format!("children/{i}"));
        let listing = std::fs::read_to_string(dst.join("listing.asm"))
            .map_err(|e| format!("children/{i}/listing.asm: {e}"))?;
        let payload_text = std::fs::read_to_string(dst.join("payload.json"))
            .map_err(|e| format!("children/{i}/payload.json: {e}"))?;
        let payload: Json = serde_json::from_str(&payload_text).map_err(|e| e.to_string())?;
        let mut feeds = crate::parse_payload(&payload)?;
        for (input, refstr) in &link.inputs {
            feeds.insert(input.clone(), resolve_ref(&reruns, refstr)?);
        }
        let bound = jotnar::asm::assemble(&listing, &opts).map_err(|e| e.to_string())?;
        let outputs = runtime::run(&bound, &feeds).map_err(|e| e.to_string())?;
        let cert_path = dst.join("certificate.json");
        let cert_sha = sha256_hex(
            &std::fs::read(&cert_path)
                .map_err(|e| format!("children/{i}/certificate.json: {e}"))?,
        );
        reruns.push(LinkRun {
            outputs,
            inputs: feeds,
            cited_verdict: String::new(),
            cert_sha,
            reused: link.inputs.is_empty(),
        });
    }
    let m_bits = {
        let listing = std::fs::read_to_string(dir.join("children/0/listing.asm"))
            .map_err(|e| e.to_string())?;
        jotnar::asm::assemble(&listing, &opts)
            .ok()
            .and_then(|b| b.config.get_i64("t2"))
            .unwrap_or(jotnar::t2::DEFAULT_M)
    };
    let rows: Vec<Json> = claims
        .iter()
        .map(|c| evaluate_claim(c, &reruns, m_bits))
        .collect();
    let mut mismatches = Vec::new();
    let stored = chain_doc["claims"].as_array().cloned().unwrap_or_default();
    for (i, (s, r)) in stored.iter().zip(rows.iter()).enumerate() {
        if s.get("status") != r.get("status") {
            mismatches.push(format!(
                "claim {i}: stored status {:?}, re-evaluated {:?}",
                s.get("status"),
                r.get("status")
            ));
        }
    }
    if let Some(l) = chain_doc["links"].as_array() {
        for (i, link) in l.iter().enumerate() {
            let stored_sha = link
                .get("certificate_sha256")
                .and_then(|v| v.as_str())
                .unwrap_or("");
            if let Some(run) = reruns.get(i) {
                if stored_sha != run.cert_sha {
                    mismatches.push(format!("link {i}: child certificate copy hash changed"));
                }
            }
        }
    }
    let any_fail = rows.iter().any(|r| r["status"] == "fail");
    let any_nt = rows.iter().any(|r| r["status"] == "not_tested");
    let verdict = if any_fail {
        "fail"
    } else if any_nt || !mismatches.is_empty() {
        "bottom"
    } else {
        "pass"
    };
    Ok(json!({
        "ok": mismatches.is_empty() && verdict != "bottom",
        "verdict": verdict,
        "certificate": cert_path.display().to_string(),
        "claims": rows,
        "mismatches": mismatches,
        "note": "chain re-run from the cited child copies; no child verdict is inherited",
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{ArrayD, IxDyn};

    #[test]
    fn diff_report_separates_nonzero_from_over_bound() {
        let a = Value::I64(ArrayD::from_shape_vec(IxDyn(&[3]), vec![1i64, 2, 3]).unwrap());
        let b = Value::I64(ArrayD::from_shape_vec(IxDyn(&[3]), vec![1i64, 2, 5]).unwrap());
        let r = diff_report(&a, &b, 24, Some(1.0)).expect("diff");
        assert_eq!(r.max_abs, 2.0);
        assert_eq!(r.nonzero_count, 1);
        assert_eq!(r.over_count, 1);
        assert_eq!(r.first_over.unwrap()["index"], 2);
    }

    #[test]
    fn diff_report_counts_all_nonzero_but_no_over_when_within_bound() {
        let a = Value::I64(ArrayD::from_shape_vec(IxDyn(&[2]), vec![1i64, 1]).unwrap());
        let b = Value::I64(ArrayD::from_shape_vec(IxDyn(&[2]), vec![2i64, 3]).unwrap());
        let r = diff_report(&a, &b, 24, Some(10.0)).expect("diff");
        assert_eq!(r.max_abs, 2.0);
        assert_eq!(r.nonzero_count, 2);
        assert_eq!(r.over_count, 0);
        assert!(r.first_over.is_none());
    }

    fn lane_feeds(kind: &str, data: serde_json::Value) -> Feeds {
        crate::parse_payload(&serde_json::json!({
            "streams": {"U": {"kind": kind, "shape": [], "data": data}}
        }))
        .expect("payload")
    }

    fn lane_run(outputs: Feeds) -> LinkRun {
        LinkRun {
            outputs,
            inputs: Feeds::new(),
            cited_verdict: "PASS".to_string(),
            cert_sha: "0".to_string(),
            reused: false,
        }
    }

    fn lane_claim(predicate: &str) -> ChainClaimSpec {
        ChainClaimSpec {
            id: "c".to_string(),
            left: "link0.U".to_string(),
            right: "link0.U".to_string(),
            predicate: predicate.to_string(),
            bound: None,
            bound_source: None,
            derivation: None,
        }
    }

    #[test]
    fn float_chain_lane_is_acceptance_not_exact() {
        let run = lane_run(lane_feeds("F64", serde_json::json!([1.0])));
        let lane = chain_lane(&[run], &[lane_claim("assert_zero")], None, 0);
        assert_eq!(lane.lane, "acceptance");
        assert_eq!(lane.width, "F64");
        assert!(lane.residuals.iter().any(|r| r == "f64_rounding"));
    }

    #[test]
    fn bounded_integer_chain_lane_is_acceptance() {
        let run = lane_run(lane_feeds("I64", serde_json::json!([1])));
        let lane = chain_lane(&[run], &[lane_claim("assert_max_abs")], None, 0);
        assert_eq!(lane.lane, "acceptance");
        assert_eq!(lane.width, "F64");
    }

    #[test]
    fn integer_chain_lane_is_exact() {
        let run = lane_run(lane_feeds("I64", serde_json::json!([1])));
        let lane = chain_lane(&[run], &[lane_claim("assert_zero")], None, 0);
        assert_eq!(lane.lane, "exact");
        assert_eq!(lane.width, "integer_exact");
        assert!(!lane.residuals.iter().any(|r| r == "f64_rounding"));
    }
}
