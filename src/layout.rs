use std::collections::HashMap;

use crate::error::{at, Error, Result};
use crate::value::Kind;

pub const UNKNOWN: &str = "UNKNOWN";

/// A mnemonic's layout signature: one pattern per input, per output.
///
/// Pattern grammar (same as the Python frontend):
/// * `*`      — matches anything, binds nothing;
/// * `$VAR`   — unifies a whole layout string;
/// * `$VAR^T` — the transpose-derived form;
/// * literal  — `KIND:GEOM`, must match exactly.
#[derive(Clone, Debug, Default)]
pub struct LayoutSig {
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
}

impl LayoutSig {
    pub fn new(inputs: &[&str], outputs: &[&str]) -> Self {
        LayoutSig {
            inputs: inputs.iter().map(|s| s.to_string()).collect(),
            outputs: outputs.iter().map(|s| s.to_string()).collect(),
        }
    }
}

/// Unify one layout pattern against an actual layout.
pub fn resolve(pat: &str, actual: &str, bindings: &mut HashMap<String, String>) -> Result<String> {
    if pat == "*" {
        return Ok(actual.to_string());
    }
    if actual == UNKNOWN {
        return Ok(if pat.starts_with('$') {
            UNKNOWN.to_string()
        } else {
            pat.to_string()
        });
    }
    if let Some(stripped) = pat.strip_prefix('$') {
        let (base, derived) = match stripped.strip_suffix("^T") {
            Some(b) => (format!("${b}"), true),
            None => (format!("${stripped}"), false),
        };
        let got = match bindings.get(&base) {
            Some(bound) if bound != UNKNOWN && bound != actual => {
                return Err(Error::asm(format!(
                    "layout conflict: {base} is {bound}, got {actual}"
                )));
            }
            Some(bound) if bound != UNKNOWN => bound.clone(),
            _ => actual.to_string(),
        };
        bindings.insert(base, got.clone());
        if got == UNKNOWN {
            return Ok(UNKNOWN.to_string());
        }
        return Ok(if derived { format!("{got}^T") } else { got });
    }
    // `KIND:*` is the documented "kind matches, geometry any" pattern (e.g.
    // `I:*` is an integer stream of any shape). Only a bare `*` is a fully
    // unconstrained wildcard.
    if let (Some((pk, pg)), Some((ak, _ag))) = (pat.split_once(':'), actual.split_once(':')) {
        if pg == "*" {
            if pk != ak {
                return Err(Error::asm(format!(
                    "layout kind mismatch: want {pat}, got {actual}"
                )));
            }
            return Ok(actual.to_string());
        }
    }
    if pat != actual {
        return Err(Error::asm(format!(
            "layout mismatch: want {pat}, got {actual}"
        )));
    }
    Ok(pat.to_string())
}

/// Unify one instruction's stream layouts.
///
/// Returns `(name, layout)` pairs for the outputs, in declaration order.
pub fn check_layouts(
    outs: &[String],
    mn: &str,
    args: &[String],
    line: &str,
    sig: Option<&LayoutSig>,
    layouts: &HashMap<String, String>,
) -> Result<Vec<(String, String)>> {
    let fallback_in: Vec<String>;
    let fallback_out: Vec<String>;
    let (in_pats, out_pats): (&[String], &[String]) = match sig {
        Some(s) => (&s.inputs, &s.outputs),
        None => {
            fallback_in = vec!["*".to_string(); args.len()];
            fallback_out = vec!["*".to_string(); outs.len()];
            (&fallback_in, &fallback_out)
        }
    };
    let mut bindings = HashMap::new();
    let mut attempt = || -> Result<Vec<(String, String)>> {
        for (a, pat) in args.iter().zip(in_pats.iter()) {
            let actual = layouts.get(a).cloned().unwrap_or_else(|| {
                if is_literal(a) {
                    "F:SCALAR".to_string()
                } else {
                    UNKNOWN.to_string()
                }
            });
            resolve(pat, &actual, &mut bindings)?;
        }
        let mut out_lays = Vec::with_capacity(outs.len());
        for pat in out_pats {
            let lay = if pat == "*" {
                UNKNOWN.to_string()
            } else if let Some(stripped) = pat.strip_prefix('$') {
                let (base, derived) = match stripped.strip_suffix("^T") {
                    Some(b) => (format!("${b}"), true),
                    None => (format!("${stripped}"), false),
                };
                match bindings
                    .get(&base)
                    .cloned()
                    .unwrap_or_else(|| UNKNOWN.into())
                {
                    b if b == UNKNOWN => UNKNOWN.to_string(),
                    b if derived => format!("{b}^T"),
                    b => b,
                }
            } else {
                pat.clone()
            };
            out_lays.push(lay);
        }
        // GATHER selects rows from a table. When both the table and the index
        // carry literal geometry, the output geometry is `[len(ids), trailing
        // table dims]`. Symbolic layouts stay UNKNOWN rather than inventing a
        // shape; `verify` reports those as unresolved.
        if mn == "GATHER" && out_lays.len() == 1 && out_lays[0] == UNKNOWN && args.len() == 2 {
            if let (Some(table), Some(ids)) = (layouts.get(&args[0]), layouts.get(&args[1])) {
                if let Some(inferred) = infer_gather_layout(table, ids) {
                    out_lays[0] = inferred;
                }
            }
        }
        Ok(outs.iter().cloned().zip(out_lays).collect())
    };
    attempt().map_err(|e| match e {
        Error::Asm(msg) => at(line, mn, msg),
        other => other,
    })
}

/// Infer a GATHER output layout from literal layouts only. `T:[V,C]` with ids
/// `I:[K]` produces `T:[K,C]`; `T:[V]` with ids `I:[K]` produces `T:[K]`.
fn infer_gather_layout(table: &str, ids: &str) -> Option<String> {
    let (table_kind, table_geom) = table.split_once(':')?;
    let (ids_kind, ids_geom) = ids.split_once(':')?;
    if ids_kind != "I" && ids_kind != "I64" {
        return None;
    }
    let tshape = parse_geom(table_geom)?;
    let ishape = parse_geom(ids_geom)?;
    if tshape.is_empty() || ishape.len() != 1 {
        return None;
    }
    let mut out = vec![ishape[0]];
    out.extend_from_slice(&tshape[1..]);
    Some(format!(
        "{table_kind}:[{}]",
        out.iter()
            .map(|x| x.to_string())
            .collect::<Vec<_>>()
            .join(",")
    ))
}

fn parse_geom(geom: &str) -> Option<Vec<usize>> {
    let inner = geom.strip_prefix('[')?.strip_suffix(']')?.trim();
    if inner.is_empty() {
        return Some(Vec::new());
    }
    inner
        .split(',')
        .map(|x| x.trim().parse::<usize>().ok())
        .collect()
}

/// `KIND` prefix of a layout, if it has one.
pub fn layout_kind(layout: &str) -> Option<&str> {
    layout.split_once(':').map(|(kind, _)| kind)
}

/// The layout kind required by a declared stream, compared against a value.
pub fn kind_matches(layout: &str, value_kind: Kind) -> bool {
    match layout_kind(layout) {
        Some(want) => want == value_kind.as_str(),
        None => true,
    }
}

/// Python's `_is_literal`: a bare number in argument position.
pub fn is_literal(a: &str) -> bool {
    a.trim().parse::<f64>().is_ok()
}
