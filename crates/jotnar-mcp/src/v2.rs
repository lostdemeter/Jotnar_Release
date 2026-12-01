//! v2 protocol helpers.
//!
//! v2 keeps the v1 engine and adds one required artifact: a **declaration**.
//! Before authoring, the agent states the shape of the problem, the invariant
//! that must survive the map, the claims that are supposed to pass, and — for a
//! reverse — the identifiability report it is based on. `certify` refuses to run
//! without it, and refuses to return a pass that does not match it.
//!
//! The declaration is stateless: `declare` canonicalises it and returns a
//! hash; `certify` takes the declaration and the hash back, recomputes the
//! hash, and reconciles the result against it.

use serde_json::{Map, Value as Json};
use sha2::{Digest, Sha256};

pub const SHAPES: &[&str] = &["map", "section", "retraction", "inference"];

pub fn parse_shape(s: &str) -> Result<&'static str, String> {
    match s {
        "map" => Ok("map"),
        "section" => Ok("section"),
        "retraction" => Ok("retraction"),
        "inference" => Ok("inference"),
        other => Err(format!(
            "unknown shape '{other}'. v2 requires one of: map, section, retraction, inference.\n\
             A reverse is not an inverse: a section claims f(s(y)) = y; a retraction claims r(f(x)) = x; \
             an inference binds free inputs with declared priors. Say which one before authoring."
        )),
    }
}

pub fn is_reverse(shape: &str) -> bool {
    shape != "map"
}

fn canonical(v: &Json) -> String {
    // serde_json's Map is ordered, so this encoding is stable.
    serde_json::to_string(v).expect("serialize declaration")
}

pub fn declaration_hash(d: &Json) -> String {
    let mut h = Sha256::new();
    h.update(canonical(d).as_bytes());
    format!("{:x}", h.finalize())
}

/// Canonical form of a declaration, with every v2 rule applied.
pub fn normalize_declaration(d: &Json) -> Result<Json, String> {
    let obj = d.as_object().ok_or("declaration must be an object")?;
    let shape = parse_shape(
        obj.get("shape")
            .and_then(|v| v.as_str())
            .ok_or("declaration.shape is required")?,
    )?;
    let invariant = obj
        .get("invariant")
        .and_then(|v| v.as_str())
        .ok_or("declaration.invariant is required: the property that must survive the map")?;
    if invariant.trim().is_empty() {
        return Err("declaration.invariant must not be empty".into());
    }
    let claims: Vec<String> = match obj.get("claims") {
        Some(v) => v
            .as_array()
            .ok_or("declaration.claims must be an array of claim ids")?
            .iter()
            .map(|x| {
                x.as_str()
                    .map(|s| s.to_string())
                    .ok_or_else(|| "declaration.claims entries must be strings".to_string())
            })
            .collect::<Result<_, _>>()?,
        None => Vec::new(),
    };
    let identify = obj.get("identify");
    if is_reverse(shape) && identify.is_none() {
        return Err(format!(
            "declaration.shape = '{shape}' is a reverse; it requires declaration.identify, the report \
             from the `identify` call. A reverse without a fiber declaration is an assumed inverse."
        ));
    }
    let mut identify_hash: Option<String> = None;
    if let Some(report) = identify {
        let report = report.as_object().ok_or_else(|| {
            "declaration.identify must be the object returned by `identify`".to_string()
        })?;
        if report.get("refused").and_then(|v| v.as_bool()) == Some(true) {
            let msg = report
                .get("refusal")
                .and_then(|r| r.get("message"))
                .and_then(|v| v.as_str())
                .unwrap_or("the identifiability report refused this intent");
            return Err(format!("declaration refused by identify: {msg}"));
        }
        let h = match report.get("analysis_sha256").and_then(|v| v.as_str()) {
            Some(h) => h.to_string(),
            None => {
                let mut h = Sha256::new();
                h.update(canonical(&Json::Object(report.clone())).as_bytes());
                format!("{:x}", h.finalize())
            }
        };
        if let Some(claimed) = obj.get("identify_sha256").and_then(|v| v.as_str()) {
            if claimed != h {
                return Err(format!(
                    "identify hash mismatch: the report is {h}, declared {claimed}. The report was edited after `identify`."
                ));
            }
        }
        let free = report.get("free").and_then(|v| v.as_array());
        let dropped = report
            .get("dropped")
            .and_then(|v| v.as_array())
            .map(|a| a.len())
            .unwrap_or(0);
        let lossy = report
            .get("lossy_ops")
            .and_then(|v| v.as_array())
            .map(|a| a.len())
            .unwrap_or(0);
        match shape {
            "retraction" => {
                if lossy > 0 || dropped > 0 {
                    return Err(format!(
                        "shape 'retraction' requires an injective path; identify reports {lossy} lossy op(s) \
                         and {dropped} dropped input(s). Use a section, or an acceptance claim."
                    ));
                }
            }
            "inference" => {
                if free.map(|a| a.is_empty()).unwrap_or(true) {
                    return Err(
                        "shape 'inference' requires free inputs; identify reports none. If every input \
                         is determined, the claim is a map or a retraction, not an inference."
                            .to_string(),
                    );
                }
                match obj.get("assumptions").and_then(|v| v.as_array()) {
                    Some(a) if !a.is_empty() => {}
                    _ => return Err(
                        "shape 'inference' requires declaration.assumptions: the priors that bind \
                             each free input. An inference without declared priors is a guess."
                            .to_string(),
                    ),
                }
            }
            _ => {}
        }
        identify_hash = Some(h);
    }
    let mut out = Map::new();
    out.insert("shape".into(), Json::String(shape.to_string()));
    out.insert("invariant".into(), Json::String(invariant.to_string()));
    out.insert(
        "claims".into(),
        Json::Array(claims.into_iter().map(Json::String).collect()),
    );
    if let Some(i) = identify_hash {
        out.insert("identify_sha256".into(), Json::String(i));
    }
    if let Some(report) = identify {
        out.insert("identify".into(), report.clone());
    }
    if let Some(a) = obj.get("assumptions") {
        out.insert("assumptions".into(), a.clone());
    }
    if let Some(b) = obj.get("bounds") {
        if !b.is_object() {
            return Err("declaration.bounds must be an object keyed by claim id".into());
        }
        out.insert("bounds".into(), b.clone());
    }
    Ok(Json::Object(out))
}

/// Rules checked before the engine runs.
pub fn precheck_certify(args: &Json) -> Result<Json, String> {
    let decl = args.get("declaration").ok_or(
        "v2 certify requires `declaration`. Call `declare` first with shape, invariant, the claims \
         that must pass, and (for a reverse) identify_sha256.",
    )?;
    let decl = normalize_declaration(decl)?;
    let want = args
        .get("declaration_sha256")
        .and_then(|v| v.as_str())
        .ok_or("v2 certify requires `declaration_sha256` from `declare`")?;
    let got = declaration_hash(&decl);
    if got != want {
        return Err(format!(
            "declaration hash mismatch: got {got}, declared {want}. The declaration was edited after `declare`; \
             call `declare` again."
        ));
    }

    let declared: Vec<String> = decl["claims"]
        .as_array()
        .map(|a| {
            a.iter()
                .filter_map(|v| v.as_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_default();
    let actual: Vec<(String, String)> = args
        .get("claims")
        .and_then(|v| v.as_array())
        .map(|a| {
            a.iter()
                .filter_map(|c| {
                    Some((
                        c.get("id")?.as_str()?.to_string(),
                        c.get("predicate")?.as_str()?.to_string(),
                    ))
                })
                .collect()
        })
        .unwrap_or_default();

    for (id, pred) in &actual {
        if !declared.contains(id) {
            return Err(format!(
                "claim '{id}' was not declared. v2 refuses undeclared claims: add it to `declare` or remove it."
            ));
        }
        if pred == "assert_max_abs" {
            let spec = decl.get("bounds").and_then(|b| b.get(id)).ok_or_else(|| {
                format!(
                    "claim '{id}' is assert_max_abs but the declaration has no bounds.{id} \
                         {{bound, source}}. A bound chosen after the run is a fit, not a claim."
                )
            })?;
            let post = args
                .get("claims")
                .and_then(|v| v.as_array())
                .and_then(|a| {
                    a.iter()
                        .find(|c| c.get("id").and_then(|v| v.as_str()) == Some(id))
                })
                .and_then(|c| c.get("bound"))
                .and_then(|v| v.as_f64());
            let want = spec.get("bound").and_then(|v| v.as_f64());
            if let (Some(g), Some(w)) = (post, want) {
                if (g - w).abs() > f64::EPSILON * w.abs().max(1.0) {
                    return Err(format!(
                        "claim '{id}' bound {g} does not match the declared bound {w}; \
                         a bound changed after the declaration is a fit."
                    ));
                }
            }
        }
    }
    for id in &declared {
        if !actual.iter().any(|(a, _)| a == id) {
            return Err(format!(
                "declared claim '{id}' is missing from certify. The run does not test the declared intent."
            ));
        }
    }
    Ok(decl)
}

/// Rules checked after the engine returns.
pub fn postcheck_certify(decl: &Json, out: &Json) -> Result<(), String> {
    let declared: Vec<&str> = decl["claims"]
        .as_array()
        .map(|a| a.iter().filter_map(|v| v.as_str()).collect())
        .unwrap_or_default();
    if declared.is_empty() {
        return Ok(());
    }
    let rows = out
        .get("claims")
        .and_then(|v| v.as_array())
        .ok_or("certify returned no claims array; v2 cannot reconcile the declaration")?;
    for id in declared {
        let row = rows
            .iter()
            .find(|r| r.get("id").and_then(|v| v.as_str()) == Some(id))
            .ok_or_else(|| format!("declared claim '{id}' is absent from the certificate"))?;
        let status = row
            .get("status")
            .and_then(|v| v.as_str())
            .unwrap_or("unknown");
        if status != "pass" {
            return Err(format!(
                "declared claim '{id}' is '{status}', not a pass. The run does not satisfy the declared invariant."
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn reverse_requires_identify() {
        let d = json!({"shape": "section", "invariant": "f(s(y)) = y", "claims": ["law"]});
        let err = normalize_declaration(&d).unwrap_err();
        assert!(err.contains("declaration.identify"), "{err}");
    }

    fn report(free: &[&str], lossy: &[&str], dropped: &[&str], refused: bool) -> Json {
        json!({
            "ok": !refused,
            "refused": refused,
            "status": if refused { "refused" } else { "analyzed" },
            "free": free,
            "dropped": dropped,
            "lossy_ops": lossy.iter().map(|op| json!({"op": op, "line": "1"})).collect::<Vec<_>>(),
            "analysis_sha256": "abc123"
        })
    }

    #[test]
    fn refused_identify_blocks_the_declaration() {
        let d = json!({
            "shape": "section",
            "invariant": "f(s(y)) = y",
            "identify": report(&[], &["ARGMAX"], &["D"], true)
        });
        let err = normalize_declaration(&d).unwrap_err();
        assert!(err.contains("refused by identify"), "{err}");
    }

    #[test]
    fn retraction_over_a_lossy_path_is_refused() {
        let d = json!({
            "shape": "retraction",
            "invariant": "r(f(x)) = x",
            "identify": report(&[], &["ARGMAX"], &["D"], false)
        });
        let err = normalize_declaration(&d).unwrap_err();
        assert!(err.contains("injective"), "{err}");
    }

    #[test]
    fn inference_requires_free_inputs_and_priors() {
        let base = json!({
            "shape": "inference",
            "invariant": "consistent with y under the declared prior",
            "identify": report(&["Z"], &[], &[], false)
        });
        let err = normalize_declaration(&base).unwrap_err();
        assert!(err.contains("assumptions"), "{err}");

        let mut ok = base;
        ok["assumptions"] = json!(["depth from a stereo prior"]);
        assert!(normalize_declaration(&ok).is_ok());
    }

    #[test]
    fn map_does_not_require_identify() {
        let d = json!({"shape": "map", "invariant": "outputs follow from inputs", "claims": []});
        assert!(normalize_declaration(&d).is_ok());
    }

    #[test]
    fn canonical_hash_is_stable() {
        let a = json!({"shape": "map", "invariant": "i", "claims": ["c"]});
        let b = json!({"claims": ["c"], "invariant": "i", "shape": "map"});
        let na = normalize_declaration(&a).unwrap();
        let nb = normalize_declaration(&b).unwrap();
        assert_eq!(declaration_hash(&na), declaration_hash(&nb));
    }

    #[test]
    fn undeclared_claim_is_refused() {
        let d = json!({"shape": "map", "invariant": "i", "claims": ["a"]});
        let n = normalize_declaration(&d).unwrap();
        let args = json!({
            "declaration": n,
            "declaration_sha256": declaration_hash(&n),
            "claims": [
                {"id": "a", "predicate": "assert_zero", "stream": "C"},
                {"id": "b", "predicate": "assert_zero", "stream": "D"}
            ]
        });
        let err = precheck_certify(&args).unwrap_err();
        assert!(err.contains("not declared"), "{err}");
    }

    #[test]
    fn missing_declared_claim_is_refused() {
        let d = json!({"shape": "map", "invariant": "i", "claims": ["a", "b"]});
        let n = normalize_declaration(&d).unwrap();
        let args = json!({
            "declaration": n,
            "declaration_sha256": declaration_hash(&n),
            "claims": [{"id": "a", "predicate": "assert_zero", "stream": "C"}]
        });
        let err = precheck_certify(&args).unwrap_err();
        assert!(err.contains("missing from certify"), "{err}");
    }
}
