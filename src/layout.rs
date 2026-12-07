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
            if !pk.split('|').any(|k| k == ak) {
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
        // MATMUL [M,K] x [K,N] -> [M,N] when both operand geometries are
        // literal. TRANSPOSE outputs carry the `^T` suffix; normalize it before
        // multiplying. Symbolic or rank>2 cases stay UNKNOWN.
        if mn == "MATMUL" && out_lays.len() == 1 && out_lays[0] == UNKNOWN && args.len() == 2 {
            if let (Some(a), Some(b)) = (layouts.get(&args[0]), layouts.get(&args[1])) {
                if let Some(inferred) = infer_matmul_layout(a, b) {
                    out_lays[0] = inferred;
                }
            }
        }
        // Typed T2 constants carry their shape as literal rows/cols.
        if mn == "T2CONST" && out_lays.len() == 1 && out_lays[0] == UNKNOWN && args.len() == 3 {
            if let (Ok(rows), Ok(cols)) = (
                args[1].trim().parse::<usize>(),
                args[2].trim().parse::<usize>(),
            ) {
                if rows > 0 && cols > 0 {
                    out_lays[0] = format!("T:[{rows},{cols}]");
                }
            }
        }
        // SLICE and CONCAT change the geometry. Their signature only preserves
        // the kind (`$A -> $A`), so the extent is derived here; otherwise a
        // sliced half-width tensor is reported at full width and a downstream
        // contraction silently gets the wrong `k`.
        if mn == "SLICE" && out_lays.len() == 1 && args.len() == 4 {
            if let (Ok(ax), Ok(lo), Ok(hi)) = (
                args[1].trim().parse::<usize>(),
                args[2].trim().parse::<i64>(),
                args[3].trim().parse::<i64>(),
            ) {
                if let Some(x) = layouts.get(&args[0]) {
                    if effective_layout(x).is_some() {
                        match infer_slice_layout(x, ax, lo, hi) {
                            Some(inferred) => out_lays[0] = inferred,
                            None => {
                                return Err(Error::asm(format!(
                                    "{line}: SLICE geometry {x} axis {ax} [{lo},{hi}) is invalid"
                                )));
                            }
                        }
                    }
                }
            }
        }
        if mn == "CONCAT" && out_lays.len() == 1 && args.len() >= 3 {
            // The signature no longer unifies the operands (they cannot share a
            // layout), so the kind equality it used to enforce is checked here.
            if let (Some(a), Some(b)) = (layouts.get(&args[0]), layouts.get(&args[1])) {
                if let (Some(ka), Some(kb)) = (layout_kind(a), layout_kind(b)) {
                    if ka != kb {
                        return Err(Error::asm(format!(
                            "{line}: CONCAT operands must be the same kind, got {ka} and {kb}"
                        )));
                    }
                }
            }
            if let Ok(ax) = args[2].trim().parse::<usize>() {
                if let (Some(a), Some(b)) = (layouts.get(&args[0]), layouts.get(&args[1])) {
                    let concrete_2d = effective_layout(a)
                        .map(|(_, s)| s.len() == 2)
                        .unwrap_or(false)
                        && effective_layout(b)
                            .map(|(_, s)| s.len() == 2)
                            .unwrap_or(false);
                    match infer_concat_layout(a, b, ax) {
                        Some(inferred) => out_lays[0] = inferred,
                        None if concrete_2d => {
                            return Err(Error::asm(format!(
                                "{line}: CONCAT geometry {a} + {b} on axis {ax} is invalid"
                            )));
                        }
                        // Symbolic or 3-D HWC geometry is not narrowed here; the
                        // interpreter/emitter still realize the valid 3-D axis-2
                        // form. Only a concrete 2-D literal mismatch is refused.
                        None => {}
                    }
                }
            }
        }
        // T2IDX returns one flat dense index per T2 element.
        if mn == "T2IDX" && out_lays.len() == 1 && out_lays[0] == UNKNOWN && !args.is_empty() {
            if let Some(a) = layouts.get(&args[0]) {
                if let Some((_, shape)) = effective_layout(a) {
                    let n: usize = shape.iter().product();
                    out_lays[0] = format!("I:[{n}]");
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

/// A literal layout as `(kind, effective shape)`. A `^T` suffix is the
/// transpose-derived form, so its geometry is reversed.
fn effective_layout(layout: &str) -> Option<(&str, Vec<usize>)> {
    let (kind, geom) = layout.split_once(':')?;
    let (geom, transposed) = match geom.strip_suffix("^T") {
        Some(g) => (g, true),
        None => (geom, false),
    };
    let mut shape = parse_geom(geom)?;
    if transposed {
        shape.reverse();
    }
    Some((kind, shape))
}

/// Infer a 2-D MATMUL output from literal operand layouts.
fn infer_matmul_layout(left: &str, right: &str) -> Option<String> {
    let (lk, lshape) = effective_layout(left)?;
    let (rk, rshape) = effective_layout(right)?;
    if lk != rk || lshape.len() != 2 || rshape.len() != 2 {
        return None;
    }
    if lshape[1] != rshape[0] {
        return None;
    }
    Some(format!("{lk}:[{},{}]", lshape[0], rshape[1]))
}

/// SLICE narrows the geometry: `SLICE(X, ax, lo, hi)` keeps `hi - lo` on axis
/// `ax`. Without this the output inherits the input's extent, and every
/// downstream op that reads a width (a matmul's contraction, for one) is wrong.
fn infer_slice_layout(x: &str, ax: usize, lo: i64, hi: i64) -> Option<String> {
    let (kind, mut shape) = effective_layout(x)?;
    if ax >= shape.len() || lo < 0 || hi < lo || (hi as usize) > shape[ax] {
        return None;
    }
    shape[ax] = (hi - lo) as usize;
    Some(format!(
        "{kind}:[{}]",
        shape
            .iter()
            .map(|d| d.to_string())
            .collect::<Vec<_>>()
            .join(",")
    ))
}

/// CONCAT extends one axis by the sum of the two literal extents.
fn infer_concat_layout(a: &str, b: &str, ax: usize) -> Option<String> {
    let (ak, ashape) = effective_layout(a)?;
    let (bk, bshape) = effective_layout(b)?;
    if ak != bk || ashape.len() != 2 || bshape.len() != 2 {
        return None;
    }
    let mut shape = ashape.clone();
    match ax {
        1 if ashape[0] == bshape[0] => shape[1] = ashape[1] + bshape[1],
        0 if ashape[1] == bshape[1] => shape[0] = ashape[0] + bshape[0],
        _ => return None,
    }
    Some(format!("{ak}:[{},{}]", shape[0], shape[1]))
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    #[test]
    fn concat_axis_zero_narrows_in_check_layouts() {
        let layouts = HashMap::from([
            ("A".to_string(), "T:[2,3]".to_string()),
            ("B".to_string(), "T:[1,3]".to_string()),
        ]);
        let out = check_layouts(
            &["C".to_string()],
            "CONCAT",
            &["A".to_string(), "B".to_string(), "0".to_string()],
            "test",
            None,
            &layouts,
        )
        .unwrap();
        assert_eq!(out[0].1, "T:[3,3]");
    }

    #[test]
    fn concat_axis_zero_width_mismatch_is_refused() {
        let layouts = HashMap::from([
            ("A".to_string(), "T:[2,3]".to_string()),
            ("B".to_string(), "T:[1,4]".to_string()),
        ]);
        let err = check_layouts(
            &["C".to_string()],
            "CONCAT",
            &["A".to_string(), "B".to_string(), "0".to_string()],
            "test",
            None,
            &layouts,
        )
        .unwrap_err();
        assert!(err.to_string().contains("CONCAT geometry"), "{err}");
    }

    #[test]
    fn slice_out_of_range_is_refused() {
        let layouts = HashMap::from([("A".to_string(), "T:[2,3]".to_string())]);
        let err = check_layouts(
            &["C".to_string()],
            "SLICE",
            &[
                "A".to_string(),
                "1".to_string(),
                "0".to_string(),
                "4".to_string(),
            ],
            "test",
            None,
            &layouts,
        )
        .unwrap_err();
        assert!(err.to_string().contains("SLICE geometry"), "{err}");
    }

    #[test]
    fn concat_axis_one_is_allowed_in_check_layouts() {
        let layouts = HashMap::from([
            ("A".to_string(), "T:[2,3]".to_string()),
            ("B".to_string(), "T:[2,3]".to_string()),
        ]);
        let out = check_layouts(
            &["C".to_string()],
            "CONCAT",
            &["A".to_string(), "B".to_string(), "1".to_string()],
            "test",
            None,
            &layouts,
        )
        .unwrap();
        assert_eq!(out.len(), 1);
    }

    #[test]
    fn matmul_infers_a_plain_literal_product() {
        assert_eq!(
            infer_matmul_layout("T2:[6,1]", "T2:[1,1]").as_deref(),
            Some("T2:[6,1]")
        );
    }

    #[test]
    fn matmul_normalizes_a_transposed_operand() {
        assert_eq!(
            infer_matmul_layout("T2:[6,1]^T", "T2:[6,1]").as_deref(),
            Some("T2:[1,1]")
        );
    }

    #[test]
    fn matmul_refuses_an_inner_dimension_mismatch() {
        assert_eq!(infer_matmul_layout("T2:[6,2]", "T2:[6,1]"), None);
    }

    #[test]
    fn matmul_refuses_symbolic_geometry() {
        assert_eq!(infer_matmul_layout("T2:[N,1]", "T2:[1,1]"), None);
    }

    #[test]
    fn slice_narrows_the_geometry() {
        assert_eq!(
            infer_slice_layout("T2:[1,384]", 1, 64, 128).as_deref(),
            Some("T2:[1,64]")
        );
        // `^T` is logical: [128,64]^T is [64,128], so slicing axis 1 to 32
        // gives [64,32] and the result is a plain (non-transposed) layout.
        assert_eq!(
            infer_slice_layout("T2:[128,64]^T", 1, 0, 32).as_deref(),
            Some("T2:[64,32]")
        );
        assert_eq!(infer_slice_layout("T2:[1,384]", 1, 0, 400), None);
    }

    #[test]
    fn concat_extends_the_concatenated_axis() {
        assert_eq!(
            infer_concat_layout("T2:[1,64]", "T2:[1,64]", 1).as_deref(),
            Some("T2:[1,128]")
        );
        assert_eq!(
            infer_concat_layout("T2:[1,128]", "T2:[1,64]", 1).as_deref(),
            Some("T2:[1,192]")
        );
        // chaining works because the left operand is the running total
        assert_eq!(
            infer_concat_layout("T2:[1,192]", "T2:[1,64]", 1).as_deref(),
            Some("T2:[1,256]")
        );
    }

    #[test]
    fn concat_refuses_a_row_mismatch_on_axis_one() {
        assert_eq!(infer_concat_layout("T2:[1,64]", "T2:[2,64]", 1), None);
    }

    #[test]
    fn check_layouts_narrows_a_slice() {
        let mut layouts = HashMap::new();
        layouts.insert("A".to_string(), "T2:[1,384]".to_string());
        let outs = check_layouts(
            &["Q".to_string()],
            "SLICE",
            &[
                "A".to_string(),
                "1".to_string(),
                "0".to_string(),
                "64".to_string(),
            ],
            "test",
            None,
            &layouts,
        )
        .unwrap();
        assert_eq!(outs[0].1, "T2:[1,64]");
    }

    #[test]
    fn check_layouts_fills_a_matmul_output() {
        let mut layouts = HashMap::new();
        layouts.insert("A".to_string(), "T2:[6,1]^T".to_string());
        layouts.insert("B".to_string(), "T2:[6,1]".to_string());
        let outs = check_layouts(
            &["C".to_string()],
            "MATMUL",
            &["A".to_string(), "B".to_string()],
            "test",
            None,
            &layouts,
        )
        .unwrap();
        assert_eq!(outs, vec![("C".to_string(), "T2:[1,1]".to_string())]);
    }

    #[test]
    fn check_layouts_infers_a_typed_t2_constant() {
        let layouts = HashMap::new();
        let outs = check_layouts(
            &["C".to_string()],
            "T2CONST",
            &["1.0".to_string(), "4".to_string(), "3".to_string()],
            "test",
            None,
            &layouts,
        )
        .unwrap();
        assert_eq!(outs, vec![("C".to_string(), "T:[4,3]".to_string())]);
    }

    #[test]
    fn check_layouts_flattens_t2idx_to_a_dense_index() {
        let mut layouts = HashMap::new();
        layouts.insert("A".to_string(), "T:[4,3]".to_string());
        layouts.insert("CODES".to_string(), "I:[12]".to_string());
        let outs = check_layouts(
            &["IDX".to_string()],
            "T2IDX",
            &["A".to_string(), "CODES".to_string()],
            "test",
            None,
            &layouts,
        )
        .unwrap();
        assert_eq!(outs, vec![("IDX".to_string(), "I:[12]".to_string())]);
    }
}
