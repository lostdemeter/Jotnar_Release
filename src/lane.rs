//! Explicit lane and width.
//!
//! Historically a float listing said `F` and the backend chose the width. The
//! `CONFIG accept f32` spelling was the only way to ask for the narrow lane, and
//! nothing recorded which lane a certificate actually used. This module makes
//! the lane (`exact` / `acceptance`) and the float width (`32` / `64`) explicit:
//!
//! ```text
//! CONFIG lane acceptance
//! CONFIG f_width 32
//! ```
//!
//! Backward compatibility is deliberate: a listing without either key keeps its
//! current behavior. `CONFIG accept f32` still means the f32 acceptance lane,
//! and an unqualified float listing is still the f64 acceptance lane. Nothing
//! about the default lane or width is flipped here.
//!
//! The point is refusal, not cosmetics. A target that cannot realize the
//! declared width refuses in `check` / `verify`, before emission. The
//! certificate records the resolved lane, width, target and residual classes,
//! and `does_not_prove` is derived from those residuals instead of written by
//! hand.

use crate::error::{Error, Result};
use crate::ir::{BoundProgram, Config};
use crate::value::Value;

/// The arithmetic contract a listing claims.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lane {
    /// Emission parity: the artifact adds no spurious error. Integer planes and
    /// T2 byte parity live here. It does not mean the evaluation was
    /// rounding-free when the graph crosses a bridge.
    Exact,
    /// Float agreement: the artifact is compared to the reference under a
    /// declared agreement bound, never bit equality.
    Acceptance,
}

impl Lane {
    pub fn as_str(self) -> &'static str {
        match self {
            Lane::Exact => "exact",
            Lane::Acceptance => "acceptance",
        }
    }

    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "exact" => Ok(Lane::Exact),
            "acceptance" | "accept" => Ok(Lane::Acceptance),
            other => Err(Error::asm(format!(
                "CONFIG lane '{other}': expected 'exact' or 'acceptance'"
            ))),
        }
    }
}

/// Resolved lane for one listing/target pair.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LaneSpec {
    pub lane: Lane,
    /// Float width in bits. For an exact integer/T2 listing this is the
    /// declared default (64) and is not a numeric claim.
    pub f_width: u8,
    /// `F32`, `F64`, `T2`, `I64`, `U8`, `Bool`, or `mixed`.
    pub representation: String,
    pub target: String,
    pub t2: bool,
    pub m_bits: Option<i64>,
    /// Residual classes introduced by this lane/target pair.
    pub residuals: Vec<&'static str>,
}

fn parse_width(raw: &str) -> Result<u8> {
    match raw.trim() {
        "32" => Ok(32),
        "64" => Ok(64),
        other => Err(Error::asm(format!(
            "CONFIG f_width '{other}': expected 32 or 64"
        ))),
    }
}

/// Widths a float-capable target can realize.
pub fn target_widths(target: &str) -> Option<&'static [u8]> {
    match target.trim().to_ascii_lowercase().as_str() {
        // The portable C emitter writes `double`.
        "c" => Some(&[64]),
        // No FPU at all; floats are refused before width matters.
        "nonfpu" => Some(&[]),
        // Scalar Rust realizes both; `CONFIG accept f32` selects the narrow one.
        // rust-step is table-driven and f64-only in this build.
        "rust" => Some(&[32, 64]),
        "rust-step" => Some(&[64]),
        // The GPU wires are f32.
        "cuda" | "hip" | "vulkan" => Some(&[32]),
        // The reference interpreter computes in f64 but can stage a declared
        // f32 payload; it is not a portability witness.
        "interpreter" | "all" => Some(&[32, 64]),
        _ => None,
    }
}

/// Validate the config keys that do not depend on layouts or a target.
pub fn validate_config(config: &Config) -> Result<()> {
    if let Some(raw) = config.get("lane") {
        Lane::parse(raw)?;
    }
    if let Some(raw) = config.get("f_width") {
        parse_width(raw)?;
    }
    match config.get("accept") {
        None | Some("f32") => {}
        Some(other) => {
            return Err(Error::asm(format!(
                "CONFIG accept '{other}': only 'f32' is a supported acceptance mode"
            )))
        }
    }
    if config.get("accept") == Some("f32") && config.get("f_width") == Some("64") {
        return Err(Error::asm(
            "CONFIG accept f32 contradicts CONFIG f_width 64; declare one width",
        ));
    }
    Ok(())
}

/// Fold `f_width`/`accept` into the single spelling the emitters already read.
///
/// `CONFIG f_width 32` and `CONFIG accept f32` are the same claim. This is an
/// explicit opt-in, not a default flip: a listing with neither key is untouched.
pub fn normalize(config: &mut Config) -> Result<()> {
    validate_config(config)?;
    if config.get("f_width") == Some("32") && config.get("accept").is_none() {
        config.insert("accept", "f32");
    }
    Ok(())
}

/// Layout heads that carry float values.
pub fn layout_is_float(layout: &str) -> bool {
    matches!(
        layout.split(':').next().unwrap_or("").trim(),
        "F" | "F32" | "F64"
    )
}

/// Whether the listing has any float stream, from declared layouts first and
/// the payload second (implicit inputs have no layout).
pub fn has_float(bound: &BoundProgram, sample: Option<&crate::payload::Feeds>) -> bool {
    if bound
        .inputs
        .iter()
        .filter_map(|d| d.layout.as_deref())
        .any(layout_is_float)
    {
        return true;
    }
    let uses_f_only_ops = bound
        .instrs
        .iter()
        .any(|i| i.mn == "ADAM" || i.mn.ends_with("_BWD"));
    if uses_f_only_ops {
        return true;
    }
    sample
        .map(|f| {
            f.values()
                .any(|v| matches!(v, Value::F64(_) | Value::F32(_) | Value::Shape(crate::value::Kind::F, _)))
        })
        .unwrap_or(false)
}

/// Resolve and check the lane for one listing and target.
///
/// `target` is the spelling the emitter uses (`interpreter`, `nonfpu`, `c`,
/// `rust`, `cuda`, `hip`, `vulkan`, `all`).
pub fn resolve(config: &Config, t2: bool, has_float: bool, target: &str) -> Result<LaneSpec> {
    validate_config(config)?;
    let target = target.trim().to_ascii_lowercase();
    let lane_cfg = config.get("lane").map(Lane::parse).transpose()?;
    let width_cfg = config.get("f_width").map(parse_width).transpose()?;
    let accept_f32 = config.get("accept") == Some("f32");
    // An undeclared float width follows the target's existing default. The GPU
    // wires are f32 today, so a CUDA/HIP/Vulkan listing without an explicit
    // width keeps realizing f32; this is not a default flip, it is the status
    // quo made visible. An explicit `CONFIG f_width 64` on those targets still
    // refuses below.
    let target_default_width = match target.as_str() {
        "cuda" | "hip" | "vulkan" => 32,
        _ => 64,
    };
    let f_width = width_cfg.unwrap_or(if accept_f32 { 32 } else { target_default_width });

    if t2 {
        if has_float {
            return Err(Error::asm(
                "T2 and F streams cannot share one lane: the T2 stream is exact byte parity, the F stream is an agreement class; split the listing",
            ));
        }
        if width_cfg.is_some() {
            return Err(Error::asm(
                "T2 has a mantissa width (CONFIG t2 <m_bits>), not an F width; CONFIG f_width is only for F streams",
            ));
        }
        if config.get("accept") == Some("f32") {
            return Err(Error::asm(
                "CONFIG accept f32 with CONFIG t2: T2 has its own mantissa width, not an F acceptance width",
            ));
        }
        if lane_cfg == Some(Lane::Acceptance) {
            return Err(Error::asm(
                "CONFIG lane acceptance with CONFIG t2: T2 is gated by exact byte parity, not a float agreement class",
            ));
        }
        let m_bits = config.get_i64("t2");
        return Ok(LaneSpec {
            lane: Lane::Exact,
            f_width,
            representation: match m_bits {
                Some(m) => format!("T2(m_bits={m})"),
                None => "T2".to_string(),
            },
            target,
            t2: true,
            m_bits,
            residuals: vec![
                "bridge_quantization",
                "canonicalization",
                "nan_policy",
                "shape_limits",
            ],
        });
    }

    if has_float {
        let lane = lane_cfg.unwrap_or(Lane::Acceptance);
        if lane == Lane::Exact {
            return Err(Error::asm(
                "CONFIG lane exact with a float stream: F is an agreement class, not an exact kind; use lane acceptance or an integer/T2 stream",
            ));
        }
        let Some(allowed) = target_widths(&target) else {
            return Err(Error::asm(format!(
                "target '{target}' is not a known lane target"
            )));
        };
        if !allowed.contains(&f_width) {
            let detail = if allowed.is_empty() {
                format!("target '{target}' refuses float streams (no FPU)")
            } else {
                format!(
                    "realizes only {}",
                    allowed
                        .iter()
                        .map(|w| format!("f{w}"))
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            };
            return Err(Error::asm(format!(
                "declared float width f{f_width} is not realizable on target '{target}': {detail}"
            )));
        }
        let mut residuals: Vec<&'static str> = if f_width == 32 {
            vec![
                "f32_rounding",
                "fma_contraction",
                "nan_policy",
                "shape_limits",
            ]
        } else {
            vec![
                "f64_rounding",
                "fma_contraction",
                "nan_policy",
                "shape_limits",
            ]
        };
        if matches!(target.as_str(), "cuda" | "hip" | "vulkan") {
            residuals.push("gpu_math_library");
        }
        if target == "interpreter" {
            residuals.push("reference_is_f64");
        }
        return Ok(LaneSpec {
            lane: Lane::Acceptance,
            f_width,
            representation: if f_width == 32 {
                "F32".to_string()
            } else {
                "F64".to_string()
            },
            target,
            t2: false,
            m_bits: None,
            residuals,
        });
    }

    let lane = lane_cfg.unwrap_or(Lane::Exact);
    if lane == Lane::Acceptance {
        return Err(Error::asm(
            "CONFIG lane acceptance with no float stream: the acceptance lane needs an F stream",
        ));
    }
    if width_cfg.is_some() {
        return Err(Error::asm(
            "CONFIG f_width with no float stream: the width applies only to F",
        ));
    }
    Ok(LaneSpec {
        lane: Lane::Exact,
        f_width,
        representation: "integer_exact".to_string(),
        target,
        t2: false,
        m_bits: None,
        residuals: vec!["integer_exact", "shape_limits"],
    })
}

/// Human sentences derived from the residual classes. This is the source of
/// the certificate's `does_not_prove` lane lines; the certificate does not
/// accept hand-written substitutes.
pub fn residual_boundaries(spec: &LaneSpec, bridge_op_count: usize) -> Vec<String> {
    let mut out = Vec::new();
    for r in &spec.residuals {
        let line = match *r {
            "f32_rounding" => "bit equality with the reference: the F32 lane rounds after each operation".to_string(),
            "f64_rounding" => "bit equality with the reference: the F64 lane rounds after each operation".to_string(),
            "fma_contraction" => "separate rounding of multiply and add: the target may contract them into one FMA".to_string(),
            "gpu_math_library" => "the exact instruction schedule: the GPU math library may reassociate or fuse".to_string(),
            "reference_is_f64" => "the declared width as the interpreter's internal width: the reference computes in f64".to_string(),
            "bridge_quantization" => format!(
                "a rounding-free evaluation: {bridge_op_count} bridge-quantized op occurrence(s) each lose at most one ladder rung (~0.094%)"
            ),
            "canonicalization" => "preservation of a non-canonical T2 encoding; the lattice canonicalizes".to_string(),
            "nan_policy" => "NaN payloads or signed zero bit patterns".to_string(),
            "shape_limits" => "shapes outside the static bounds emitted for this payload".to_string(),
            "integer_exact" => continue,
            other => format!("the residual class '{other}'"),
        };
        out.push(line);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg(pairs: &[(&str, &str)]) -> Config {
        let mut c = Config::new();
        for (k, v) in pairs {
            c.insert(*k, *v);
        }
        c
    }

    #[test]
    fn explicit_lane_and_width_parse() {
        assert_eq!(Lane::parse("exact").unwrap(), Lane::Exact);
        assert_eq!(Lane::parse("acceptance").unwrap(), Lane::Acceptance);
        assert!(Lane::parse("approx").is_err());
        assert!(parse_width("48").is_err());
    }

    #[test]
    fn float_default_is_unchanged() {
        let c = cfg(&[]);
        let s = resolve(&c, false, true, "rust").unwrap();
        assert_eq!(s.lane, Lane::Acceptance);
        assert_eq!(s.f_width, 64);
        assert_eq!(s.representation, "F64");
    }

    #[test]
    fn accept_f32_is_the_narrow_lane() {
        let c = cfg(&[("accept", "f32")]);
        let s = resolve(&c, false, true, "rust").unwrap();
        assert_eq!(s.f_width, 32);
        assert_eq!(s.representation, "F32");
    }

    #[test]
    fn width_contradiction_refuses() {
        let c = cfg(&[("accept", "f32"), ("f_width", "64")]);
        assert!(resolve(&c, false, true, "rust").is_err());
    }

    #[test]
    fn target_width_mismatch_refuses() {
        // C writes double only.
        assert!(resolve(&cfg(&[("f_width", "32")]), false, true, "c").is_err());
        // CUDA/HIP/Vulkan are f32 only.
        for t in ["cuda", "hip", "vulkan"] {
            assert!(
                resolve(&cfg(&[("f_width", "64")]), false, true, t).is_err(),
                "{t} must refuse f64"
            );
            assert!(resolve(&cfg(&[("f_width", "32")]), false, true, t).is_ok());
        }
        // nonfpu refuses every float width.
        assert!(resolve(&cfg(&[]), false, true, "nonfpu").is_err());
    }

    #[test]
    fn exact_float_refuses() {
        assert!(resolve(&cfg(&[("lane", "exact")]), false, true, "rust").is_err());
        assert!(resolve(&cfg(&[("lane", "acceptance")]), false, false, "rust").is_err());
    }

    #[test]
    fn t2_is_exact_and_widthless() {
        let c = cfg(&[("t2", "24")]);
        let s = resolve(&c, true, false, "nonfpu").unwrap();
        assert_eq!(s.lane, Lane::Exact);
        assert_eq!(s.representation, "T2(m_bits=24)");
        assert!(resolve(
            &cfg(&[("t2", "24"), ("f_width", "32")]),
            true,
            true,
            "vulkan"
        )
        .is_err());
    }

    #[test]
    fn normalize_sets_accept_for_explicit_narrow_width() {
        let mut c = cfg(&[("f_width", "32")]);
        normalize(&mut c).unwrap();
        assert_eq!(c.get("accept"), Some("f32"));
    }
}
