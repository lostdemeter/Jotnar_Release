//! Op × kind × target availability.
//!
//! The registry is flat: an op can have a Rust reference pattern and still be
//! unusable on the kind in the listing. T2 is the sharpest case (the
//! interpreter intercepts a fixed set) and non-FPU is the second (it refuses
//! floats and has its own T2 subset). This module is the single place that
//! answers "can this op run on this kind/target?" so `explain` and `verify`
//! fail before `run` guesses.
//!
//! The T2 sets mirror the current checkout's `jotnar/src/ops/t2.rs` and
//! `jotnar/src/codegen/nonfpu.rs`. When upstream moves, update the sets and
//! the `capability_matrix_matches_core` test.

use std::collections::{BTreeSet, HashMap};

use serde_json::{json, Value as Json};

use jotnar::ir::BoundProgram;

/// Ops the T2 interpreter reference implements.
pub const T2_INTERPRETER: &[&str] = &[
    "ADD",
    "ARGMAX",
    "BATCH_MATMUL",
    "CONCAT",
    "CONV2D",
    "DECONV2D",
    "DIV",
    "GATHER",
    "GELU",
    "GT",
    "LAYERNORM",
    "MATMUL",
    "MUL",
    "RELU",
    "RESHAPE2",
    "RESHAPE3",
    "RESIZE2D",
    "RMSNORM",
    "ROTARY",
    "SELECT",
    "SILU",
    "SLICE",
    "SOFTMAX",
    "SOFTMAX_WIDE",
    "SQUARE",
    "SUB",
    "T2CONST",
    "T2IDX",
    "TRANSPOSE",
];

/// Ops the NonFpu T2 emitter implements. FX ops use the dedicated T2 pattern;
/// structural ops (CONCAT/SLICE/RESHAPE/TRANSPOSE) use the shared C pattern,
/// which already carries the mantissa plane when `CONFIG t2` is set. This
/// currently matches the interpreter set; keeping it explicit makes emitter
/// gaps visible instead of inheriting interpreter support by accident.
pub const T2_NONFPU: &[&str] = &[
    "ADD",
    "ARGMAX",
    "BATCH_MATMUL",
    "CONCAT",
    "CONV2D",
    "DECONV2D",
    "DIV",
    "GATHER",
    "GELU",
    "GT",
    "LAYERNORM",
    "MATMUL",
    "MUL",
    "RELU",
    "RESHAPE2",
    "RESHAPE3",
    "RESIZE2D",
    "RMSNORM",
    "ROTARY",
    "SELECT",
    "SILU",
    "SLICE",
    "SOFTMAX",
    "SOFTMAX_WIDE",
    "SQUARE",
    "SUB",
    "T2CONST",
    "T2IDX",
    "TRANSPOSE",
];

/// Ops the Vulkan backend lowers with four-plane T2 support. The GPU path is
/// integer-only here: MUL/SQUARE are the ladder identity, ADD/SUB use the
/// baked bridge tables, and MATMUL is the tiled four-plane dot product.
/// TRANSPOSE/SLICE and the transcendentals are not in this allow-list;
/// CONCAT has a lowering but is not certified here yet.
pub const T2_VULKAN: &[&str] = &["ADD", "SUB", "MUL", "SQUARE", "MATMUL"];

/// Elementwise/structural ops whose reference implementation is still
/// Triple-only (`arg_triple` in `jotnar/src/ops`). The current core has F
/// paths for ADD/SUB/MUL/DIV/TRANSPOSE/SIGMOID/SILU/SOFTMAX, so only SQUARE
/// remains here.
pub const F64_TRIPLE_ONLY: &[&str] = &["SQUARE"];

/// Ops with an explicit F64/F32 interpreter path in the current core.
///
/// The training names (`ADAM`, `*_BWD`) are in the core; `lookup` consults the
/// registry, so they are available in a default build. They are F-only; the
/// T/T2 branches refuse them explicitly.
pub const F64_INTERPRETER: &[&str] = &[
    "ADD",
    "ADD_BWD",
    "ADAM",
    "ARGMAX",
    "ATTN",
    "BATCH_MATMUL",
    "BMMV",
    "CONCAT",
    "CONCAT_BWD",
    "CONV",
    "CONV2D",
    "CONV2D_RELU",
    "CONV2D_BWD",
    "DECONV2D_BWD",
    "DECONV2D",
    "DIV",
    "F2I",
    "GATHER",
    "GATHER3",
    "GELU",
    "GELU_BWD",
    "I2F",
    "INTERP",
    "LAYERNORM",
    "LAYERNORM_BWD",
    "LINEAR_ATTN",
    "LUMA",
    "MATMUL",
    "MATMUL_BIAS",
    "MATMUL_BIAS_BWD",
    "MATMUL_BIAS_GELU",
    "MATMUL_BIAS_RESIDUAL",
    "MATMUL_BWD",
    "MATMUL_T",
    "MUL",
    "MUL_BWD",
    "POOLAVG2D",
    "POOLMAX2D",
    "RELU",
    "RELU_BWD",
    "RESHAPE2",
    "RESHAPE3",
    "RESHAPE_BWD",
    "RESIZE2D",
    "RESIZE2D_BWD",
    "RMSNORM",
    "ROPE",
    "ROTARY",
    "SCATTER",
    "SELECT",
    "SELF_ATTN",
    "SIGMOID",
    "SILU",
    "SILU_BWD",
    "SLICE",
    "SLICE_BWD",
    "SOFTMAX",
    "SOFTMAX_BWD",
    "SUB",
    "SUB_BWD",
    "SWIGLU",
    "T2I",
    "TOPK",
    "TRANSPOSE",
    "TRANSPOSE_BWD",
];

/// The F-only training lane: 17 VJPs plus Adam. These never accept T, T2, I,
/// U8, or Bool streams, even though the registry has a reference pattern for
/// them.
pub const TRAINING_OPS: &[&str] = &[
    "ADD_BWD",
    "SUB_BWD",
    "MUL_BWD",
    "GELU_BWD",
    "SILU_BWD",
    "RELU_BWD",
    "MATMUL_BWD",
    "MATMUL_BIAS_BWD",
    "LAYERNORM_BWD",
    "SOFTMAX_BWD",
    "TRANSPOSE_BWD",
    "CONCAT_BWD",
    "SLICE_BWD",
    "RESHAPE_BWD",
    "CONV2D_BWD",
    "DECONV2D_BWD",
    "RESIZE2D_BWD",
    "ADAM",
];

pub const TARGETS: &[&str] = &[
    "interpreter",
    "nonfpu",
    "c",
    "rust",
    "rust-step",
    "cuda",
    "hip",
    "vulkan",
];

/// T/T2 ops that route through the fixed-point bridge (`bridge_f` tables).
/// Each result can lose at most one ladder rung (~0.094%). A graph containing
/// any of these is **not** rounding-free, even when non-FPU parity is exact.
pub const BRIDGE_QUANTIZED: &[&str] = &[
    "ADD",
    "SUB",
    "DIV",
    "MATMUL",
    "SQRT",
    "LAYERNORM",
    "GELU",
    "SILU",
    "SOFTMAX",
    "SOFTMAX_WIDE",
    "CONV2D",
    "DECONV2D",
    "RESIZE2D",
    "RMSNORM",
    "ROPE",
    "ROTARY",
    "TSHIFT",
    "SIGMOID",
    "SWIGLU",
];

/// T/T2 ops that are closed on the integer planes: no fixed-point bridge.
/// Structural ops, TMUL, RELU, and the integer lane.
pub const LATTICE_CLOSED: &[&str] = &[
    "MUL",
    "SQUARE",
    "CONCAT",
    "SLICE",
    "RESHAPE2",
    "RESHAPE3",
    "TRANSPOSE",
    "RELU",
    "GATHER",
    "IADD",
    "ISUB",
    "IMUL",
    "IDIVU",
    "IMODU",
    "IAND",
    "IOR",
    "IXOR",
    "ISHL",
    "ISHR",
    "IEQ",
    "ILT",
    "ISELECT",
    "I2F",
    "F2I",
];

/// Ops that preserve a T2 common exponent. Structural ops and the
/// common-exponent ADD/SUB path keep `e` fixed. `MUL`, `DIV`, `MATMUL`, and the
/// transcendentals change or canonicalize `e`, so a common-exponent stream must
/// not silently pass through them.
pub const COMMON_E_PRESERVING: &[&str] = &[
    "ADD",
    "SUB",
    "CONCAT",
    "SLICE",
    "RESHAPE2",
    "RESHAPE3",
    "TRANSPOSE",
    "RELU",
    "GATHER",
    "SELECT",
];

pub const COMMON_E_NONPRESERVING: &[&str] = &[
    "MUL",
    "DIV",
    "MATMUL",
    "SQUARE",
    "SQRT",
    "LAYERNORM",
    "GELU",
    "SILU",
    "SOFTMAX",
    "SOFTMAX_WIDE",
    "CONV2D",
    "DECONV2D",
    "RESIZE2D",
    "ROPE",
    "ROTARY",
    "TSHIFT",
    "SIGMOID",
    "SWIGLU",
    "RMSNORM",
];

/// `Some(true)` preserves `common_e`, `Some(false)` does not, `None` is unknown
/// and must be refused by the guard rather than silently canonicalized.
pub fn preserves_common_e(op: &str) -> Option<bool> {
    let op = op.trim().to_ascii_uppercase();
    if COMMON_E_PRESERVING.contains(&op.as_str()) {
        Some(true)
    } else if COMMON_E_NONPRESERVING.contains(&op.as_str()) {
        Some(false)
    } else {
        None
    }
}

/// Classify the arithmetic residual of one op on a kind.
///
/// `lattice_closed` / `integer_exact` mean the evaluation is exact on the
/// declared lattice. `bridge_quantized` means the op can lose a rung. Float is
/// always `float_agreement`; it is never exact.
pub fn residual_class(op: &str, kind: KindClass) -> &'static str {
    let op = op.trim().to_ascii_uppercase();
    match kind {
        KindClass::F => "float_agreement",
        KindClass::T2 | KindClass::T => {
            if BRIDGE_QUANTIZED.contains(&op.as_str()) {
                "bridge_quantized"
            } else if LATTICE_CLOSED.contains(&op.as_str()) {
                "lattice_closed"
            } else {
                "unclassified"
            }
        }
        KindClass::I | KindClass::U8 | KindClass::Bool => {
            if LATTICE_CLOSED.contains(&op.as_str()) {
                "integer_exact"
            } else {
                "unclassified"
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KindClass {
    T2,
    T,
    F,
    I,
    U8,
    Bool,
}

impl KindClass {
    pub fn as_str(self) -> &'static str {
        match self {
            KindClass::T2 => "T2",
            KindClass::T => "T",
            KindClass::F => "F",
            KindClass::I => "I",
            KindClass::U8 => "U8",
            KindClass::Bool => "Bool",
        }
    }

    fn from_layout(layout: &str, t2: bool) -> Option<Self> {
        let head = layout.split(':').next()?;
        match head {
            "T" if t2 => Some(KindClass::T2),
            "T" => Some(KindClass::T),
            "F" | "F32" | "F64" => Some(KindClass::F),
            "I" | "I64" => Some(KindClass::I),
            "U8" => Some(KindClass::U8),
            "B" | "Bool" | "BOOL" => Some(KindClass::Bool),
            _ => None,
        }
    }
}

/// Parse the `kind` argument of `explain`. Accepts the layout head (`T`, `F`,
/// `I`, `U8`) plus the practical names (`T2`, `F64`, `I64`, `Bool`).
pub fn parse_kind(raw: &str) -> Result<KindClass, String> {
    match raw.trim().to_ascii_uppercase().as_str() {
        "T2" => Ok(KindClass::T2),
        "T" => Ok(KindClass::T),
        "F" | "F32" | "F64" => Ok(KindClass::F),
        "I" | "I64" => Ok(KindClass::I),
        "U8" => Ok(KindClass::U8),
        "B" | "BOOL" => Ok(KindClass::Bool),
        other => Err(format!(
            "unknown kind '{other}' (use T2, T, F, F32, F64, I, I64, U8, or Bool)"
        )),
    }
}

pub fn parse_target(raw: &str) -> Result<String, String> {
    let t = raw.trim().to_ascii_lowercase();
    // `rust-step` is the table-driven form of the same f64 ops, so it shares
    // rust's capability profile. `frame` is deferred with the Frame/NEON
    // package and is not a target in this build.
    let t = if t == "rust-step" {
        "rust".to_string()
    } else {
        t
    };
    if t == "all" || TARGETS.contains(&t.as_str()) {
        Ok(t)
    } else {
        Err(format!(
            "unknown target '{raw}' (use {})",
            TARGETS.join(", ")
        ))
    }
}

/// True when the listing opts into the T2 representation.
pub fn has_t2_config(text: &str) -> bool {
    text.lines().any(|line| {
        let line = line.trim();
        line.starts_with("CONFIG")
            && line
                .split_whitespace()
                .nth(1)
                .map(|k| k.eq_ignore_ascii_case("t2"))
                .unwrap_or(false)
    })
}

/// Presentation-only spelling. The engine stores T2 as `T` plus the mantissa
/// plane; when `CONFIG t2` is active, a resolved `T:GEOM` is displayed as
/// `T2:GEOM` so the listing and the representation agree. Unification and the
/// capability table still use the internal `T` spelling.
pub fn display_layout(layout: &str, t2: bool) -> String {
    if !t2 {
        return layout.to_string();
    }
    match layout.strip_prefix("T:") {
        Some(rest) => format!("T2:{rest}"),
        None if layout == "T" => "T2".to_string(),
        None => layout.to_string(),
    }
}

#[derive(Clone, Debug)]
pub struct Availability {
    pub available: bool,
    /// The target was actually checked against a declared set (not just a
    /// registry-pattern guess).
    pub checked: bool,
    /// The descriptor has no claim for this cell. Unknown is not available.
    pub unknown: bool,
    pub supported: Vec<String>,
    pub reason: String,
}

impl Availability {
    fn yes(supported: &[&str], reason: impl Into<String>) -> Self {
        Availability {
            available: true,
            checked: true,
            unknown: false,
            supported: supported.iter().map(|s| s.to_string()).collect(),
            reason: reason.into(),
        }
    }

    fn no(supported: &[&str], reason: impl Into<String>) -> Self {
        Availability {
            available: false,
            checked: true,
            unknown: false,
            supported: supported.iter().map(|s| s.to_string()).collect(),
            reason: reason.into(),
        }
    }

    fn unknown(reason: impl Into<String>) -> Self {
        Availability {
            available: false,
            checked: true,
            unknown: true,
            supported: Vec::new(),
            reason: reason.into(),
        }
    }

    fn default_yes(reason: impl Into<String>) -> Self {
        Availability {
            available: true,
            checked: false,
            unknown: false,
            supported: Vec::new(),
            reason: reason.into(),
        }
    }

    pub fn to_json(&self) -> Json {
        json!({
            "available": self.available,
            "checked": self.checked,
            "unknown": self.unknown,
            "supported": self.supported,
            "reason": self.reason,
        })
    }
}

fn has_pattern(op: &str) -> bool {
    jotnar::ops::registry()
        .get(op)
        .map(|d| d.run.is_some())
        .unwrap_or(false)
}

fn edit_distance(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    let mut cur = vec![0usize; b.len() + 1];
    for (i, ca) in a.iter().enumerate() {
        cur[0] = i + 1;
        for (j, cb) in b.iter().enumerate() {
            let cost = if ca == cb { 0 } else { 1 };
            cur[j + 1] = (prev[j + 1] + 1).min(cur[j] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    prev[b.len()]
}

/// The nearest name in `candidates`, if it is close enough to be a useful
/// hint rather than noise.
fn nearest<'a>(op: &str, candidates: impl IntoIterator<Item = &'a str>) -> Option<&'a str> {
    let op = op.to_ascii_uppercase();
    let mut best: Option<(usize, &str)> = None;
    for cand in candidates {
        let d = edit_distance(&op, &cand.to_ascii_uppercase());
        if best.map(|(bd, _)| d < bd).unwrap_or(true) {
            best = Some((d, cand));
        }
    }
    best.filter(|(d, c)| {
        *d <= 2
            && c.chars()
                .next()
                .zip(op.chars().next())
                .map(|(a, b)| a.eq_ignore_ascii_case(&b))
                .unwrap_or(false)
    })
    .map(|(_, c)| c)
}

/// The answer for one (op, kind, target), using the target's default width for
/// float kinds. A width-aware caller uses [`lookup_width`].
pub fn lookup(op: &str, kind: KindClass, target: &str) -> Availability {
    let target_l = target.trim().to_ascii_lowercase();
    let width = match kind {
        KindClass::F => Some(match target_l.as_str() {
            "cuda" | "hip" | "vulkan" => jotnar::capability::Width::F32,
            _ => jotnar::capability::Width::F64,
        }),
        _ => None,
    };
    lookup_width(op, kind, width, target)
}

/// Width-aware lookup. A descriptor hit is authoritative; an `unknown` hit is
/// a non-claim (not available). A miss on an emitter float target is also
/// unknown, rather than the old blanket yes.
pub fn lookup_width(
    op: &str,
    kind: KindClass,
    width: Option<jotnar::capability::Width>,
    target: &str,
) -> Availability {
    let op = op.trim().to_ascii_uppercase();
    if jotnar::ops::registry().get(&op).is_none() {
        let hint = nearest(&op, jotnar::ops::registry().names());
        let reason = match hint {
            Some(h) => format!("unknown mnemonic '{op}' (did you mean {h}?)"),
            None => format!("unknown mnemonic '{op}'"),
        };
        return Availability::no(&[], reason);
    }
    let target = target.trim().to_ascii_lowercase();
    // The executable descriptor is the authority for the cells it covers.
    let descriptor = match width {
        Some(w) => jotnar::capability::descriptor_status_for(&op, kind.as_str(), w, &target),
        None => jotnar::capability::descriptor_status(&op, kind.as_str(), &target),
    };
    if let Some((status, reason)) = descriptor {
        match status {
            jotnar::capability::Status::Supported => return Availability::yes(&[], reason),
            jotnar::capability::Status::Refused => return Availability::no(&[], reason),
            jotnar::capability::Status::Unknown => {
                return Availability::unknown(format!("descriptor: unknown — {reason}"))
            }
        }
    }
    if TRAINING_OPS.contains(&op.as_str()) && kind != KindClass::F {
        return Availability::no(&[], format!("{op} is F-only (training lane)"));
    }
    match kind {
        KindClass::T2 => match target.as_str() {
            "interpreter" => {
                if T2_INTERPRETER.contains(&op.as_str()) {
                    Availability::yes(T2_INTERPRETER, "T2 interpreter reference exists")
                } else {
                    Availability::no(T2_INTERPRETER, format!("T2: no non-FPU reference for {op}"))
                }
            }
            "nonfpu" => {
                if T2_NONFPU.contains(&op.as_str()) {
                    Availability::yes(T2_NONFPU, "NonFpu T2 pattern exists")
                } else {
                    Availability::no(T2_NONFPU, format!("nonfpu T2: no pattern for {op}"))
                }
            }
            "vulkan" => {
                if T2_VULKAN.contains(&op.as_str()) {
                    Availability::yes(T2_VULKAN, "Vulkan four-plane T2 lowering exists")
                } else {
                    Availability::no(T2_VULKAN, format!("vulkan T2: no lowering for {op}"))
                }
            }
            other => Availability::no(
                T2_VULKAN,
                format!(
                    "T2 lowers only on targets 'nonfpu' and 'vulkan' (CONFIG t2); '{other}' has no T2 backend"
                ),
            ),
        },
        KindClass::F => {
            let f_supported = F64_INTERPRETER;
            match target.as_str() {
                "nonfpu" => Availability::no(
                    f_supported,
                    "nonfpu refuses float streams (no FPU on this target)",
                ),
                "interpreter" if F64_TRIPLE_ONLY.contains(&op.as_str()) => Availability::no(
                    f_supported,
                    format!(
                        "{op} is Triple-only in the interpreter (arg_triple); use MATMUL or a T/T2 stream"
                    ),
                ),
                "interpreter" if !f_supported.contains(&op.as_str()) => Availability::no(
                    f_supported,
                    format!("{op} is not in the declared F64 interpreter set"),
                ),
                "interpreter" if !has_pattern(&op) => {
                    Availability::no(f_supported, format!("{op}: no reference pattern yet"))
                }
                "interpreter" => Availability::default_yes(
                    "float reference path exists; exactness is an agreement class, not equality",
                ),
                // Every emitter float cell is either witnessed by the
                // descriptor or explicitly unknown. The old blanket yes is
                // gone: the emitters are the drift surface this gate closes.
                _ if !has_pattern(&op) => {
                    Availability::no(f_supported, format!("{op}: no reference pattern yet"))
                }
                _ => Availability::unknown(format!(
                    "no witnessed capability for {op} F on '{target}' in this slice; not claimed"
                )),
            }
        }
        KindClass::T | KindClass::I | KindClass::U8 | KindClass::Bool => {
            if target == "nonfpu" && !jotnar::codegen::nonfpu::allowed(&op) {
                Availability::no(&[], format!("nonfpu: no integer pattern for {op}"))
            } else if !has_pattern(&op) {
                Availability::no(&[], format!("{op}: no reference pattern yet"))
            } else {
                Availability::default_yes(format!("{} reference pattern exists", kind.as_str()))
            }
        }
    }
}

/// Derived record of which arithmetic classes the graph uses. This is not a
/// gate; it is the honest description of what "exact" means for this listing.
pub fn evaluation_report(
    bound: &BoundProgram,
    layouts: &HashMap<String, String>,
    t2: bool,
) -> Json {
    let mut bridge = BTreeSet::new();
    let mut closed = BTreeSet::new();
    let mut unclassified = BTreeSet::new();
    let mut bridge_count = 0usize;
    let mut closed_count = 0usize;
    let mut integer = false;
    let mut float = false;
    for ins in &bound.instrs {
        let kind = ins.args.iter().chain(ins.outs.iter()).find_map(|name| {
            layouts
                .get(name)
                .and_then(|l| KindClass::from_layout(l, t2))
        });
        let class = match kind {
            Some(KindClass::F) => {
                float = true;
                "float_agreement"
            }
            Some(KindClass::I | KindClass::U8 | KindClass::Bool) => {
                integer = true;
                residual_class(&ins.mn, KindClass::I)
            }
            Some(k) => residual_class(&ins.mn, k),
            // A T2 listing with an unresolved layout still has T2 semantics.
            None if t2 => residual_class(&ins.mn, KindClass::T2),
            None => "unclassified",
        };
        match class {
            "bridge_quantized" => {
                bridge_count += 1;
                bridge.insert(ins.mn.clone());
            }
            "lattice_closed" | "integer_exact" => {
                closed_count += 1;
                closed.insert(ins.mn.clone());
            }
            _ => {
                unclassified.insert(ins.mn.clone());
            }
        }
    }
    let common_e = bound.config.get_i64("common_e");
    let rounding = if !bridge.is_empty() {
        "bridge_quantized"
    } else if float {
        "float_agreement"
    } else if !unclassified.is_empty() {
        "unclassified"
    } else if integer {
        "integer_exact"
    } else {
        "lattice_closed"
    };
    json!({
        "lane": if t2 {
            "T2"
        } else if float {
            "F"
        } else if integer {
            "I/U8/Bool"
        } else {
            "unclassified"
        },
        "rounding": rounding,
        "bridge_ops": bridge.into_iter().collect::<Vec<_>>(),
        "bridge_op_count": bridge_count,
        "lattice_closed_ops": closed.into_iter().collect::<Vec<_>>(),
        "lattice_closed_op_count": closed_count,
        "unclassified_ops": unclassified.into_iter().collect::<Vec<_>>(),
        "common_e": common_e,
        "common_exponent_range": if common_e.is_some() {
            json!("[0,2) at common_e; m in [-2^M, 2^M-1]; exact ADD/SUB when every operand shares common_e")
        } else {
            Json::Null
        },
        "rule": "parity-exact means the emission added no spurious error; it does not mean the evaluation was rounding-free. Each bridge-quantized op can lose at most one ladder rung (~0.094%).",
    })
}

/// The full matrix, for `explain` without kind/target and for docs.
pub fn matrix_json() -> Json {
    json!({
        "t2": {
            "interpreter": T2_INTERPRETER,
            "nonfpu": T2_NONFPU,
            "vulkan": T2_VULKAN,
            "other_targets": "T2 lowers only on nonfpu and vulkan"
        },
        "f": {
            "interpreter_triple_only": F64_TRIPLE_ONLY,
            "nonfpu": "refused (no FPU)"
        },
        "residual_class": {
            "bridge_quantized": BRIDGE_QUANTIZED,
            "lattice_closed": LATTICE_CLOSED,
            "note": "parity-exact is emission parity, not a rounding-free evaluation"
        },
        "targets": TARGETS
    })
}

/// Check every instruction's op/kind against the matrix.
///
/// `target` is "interpreter", "nonfpu", or "all". Layouts come from
/// `asm::verify`; the T2 flag comes from the listing's `CONFIG t2`.
pub fn check_listing(
    bound: &BoundProgram,
    layouts: &HashMap<String, String>,
    target: &str,
    t2: bool,
) -> Vec<String> {
    let mut errors = Vec::new();
    let targets: Vec<&str> = if target == "all" {
        vec!["interpreter", "nonfpu"]
    } else {
        vec![target]
    };
    let f32_lane =
        bound.config.get("accept") == Some("f32") || bound.config.get("f_width") == Some("32");
    let t2_m = bound.config.get_i64("t2");
    for ins in &bound.instrs {
        // Literal arguments (axes, sizes) are not streams.
        let mut kinds: Vec<KindClass> = Vec::new();
        for name in ins.args.iter().chain(ins.outs.iter()) {
            if let Some(lay) = layouts.get(name) {
                if let Some(k) = KindClass::from_layout(lay, t2) {
                    if !kinds.contains(&k) {
                        kinds.push(k);
                    }
                }
            }
        }
        // A mixed listing is checked per kind; every used kind must work.
        for kind in kinds {
            for t in &targets {
                let width = match kind {
                    KindClass::F => Some(match *t {
                        "cuda" | "hip" | "vulkan" => jotnar::capability::Width::F32,
                        _ if f32_lane => jotnar::capability::Width::F32,
                        _ => jotnar::capability::Width::F64,
                    }),
                    KindClass::T2 => t2_m.map(jotnar::capability::Width::T2),
                    _ => None,
                };
                let a = lookup_width(&ins.mn, kind, width, t);
                if !a.available {
                    let supported = if a.supported.is_empty() {
                        "see the op registry; this kind has no declared set".to_string()
                    } else {
                        a.supported.join(", ")
                    };
                    let hint = nearest(&ins.mn, a.supported.iter().map(String::as_str))
                        .map(|n| format!(" (nearest supported: {n})"))
                        .unwrap_or_default();
                    errors.push(format!(
                        "line {} ({}): {} is not available for kind {} on target {}: {}{}. supported: {}",
                        ins.line,
                        ins.mn,
                        ins.mn,
                        kind.as_str(),
                        t,
                        a.reason,
                        hint,
                        supported
                    ));
                }
            }
        }
    }
    errors
}

/// All early-failure checks: op/kind/target availability plus the
/// input-rebinding rule that produced a false T2 negative in an early port.
///
/// Rebinding an input to a different layout is legal to the interpreter
/// (sequential rebinding) but the emitters allocate one buffer per name and
/// resolve the name to its final shape. The two disagree, so `verify` must
/// stop it before `run`.
pub fn preflight(
    bound: &BoundProgram,
    layouts: &HashMap<String, String>,
    target: &str,
    t2: bool,
    payload_float: bool,
) -> Vec<String> {
    let mut errors = check_listing(bound, layouts, target, t2);
    // Lane/width is part of the preflight, not a late emitter error. The
    // residual classes are not needed here; only the refusal is.
    let has_float = payload_float
        || layouts.values().any(|l| jotnar::lane::layout_is_float(l))
        || bound
            .inputs
            .iter()
            .filter_map(|d| d.layout.as_deref())
            .any(jotnar::lane::layout_is_float)
        || bound
            .instrs
            .iter()
            .any(|i| i.mn == "ADAM" || i.mn.ends_with("_BWD"));
    if let Err(e) = jotnar::lane::resolve(&bound.config, t2, has_float, target) {
        errors.push(e.to_string());
    }
    for input in &bound.inputs {
        let Some(decl) = input.layout.as_ref() else {
            continue;
        };
        let Some(final_layout) = layouts.get(&input.name) else {
            continue;
        };
        if final_layout != "UNKNOWN" && final_layout != decl {
            errors.push(format!(
                "input '{}' is declared {} and is rebound to {}; use a new output name \
                 (the interpreter rebinds names, the emitter resolves one shape per name)",
                input.name, decl, final_layout
            ));
        }
    }
    errors
}

/// Opcodes a Qwen2-style forward pass needs. This is a *presence* profile,
/// not a promise that every kind/target has a lowering. ROPE/ROTARY/RMSNORM/
/// ARGMAX are opcodes even when T2/GPU lowerings are missing.
pub const QWEN2_REQUIRED: &[&str] = &[
    "ROPE",
    "ROTARY",
    "RMSNORM",
    "ARGMAX",
    "TSHIFT",
    "MATMUL",
    "SOFTMAX",
    "SILU",
    "GELU",
    "LAYERNORM",
    "CONCAT",
    "SLICE",
    "GATHER",
    "TRANSPOSE",
    "ADD",
    "SUB",
    "MUL",
    "DIV",
];

/// Resolve the required opcode list for a named model profile.
pub fn profile_ops(profile: &str) -> Result<Vec<String>, String> {
    match profile.trim().to_ascii_lowercase().as_str() {
        "qwen2" | "qwen" => Ok(QWEN2_REQUIRED.iter().map(|s| s.to_string()).collect()),
        other => Err(format!(
            "unknown model profile {other:?}; use qwen2 or pass `required`"
        )),
    }
}

/// Presence and lowering support for one opcode. Presence is always separate
/// from support: an opcode with a reference pattern remains present even when
/// a kind/target has no lowering.
pub fn opcode_entry(op: &str) -> Json {
    let name = op.trim().to_ascii_uppercase();
    let reg = jotnar::ops::registry();
    let present = reg.get(&name).is_some();
    let pattern = reg.get(&name).and_then(|d| d.run.as_ref()).is_some();
    if !present {
        return json!({
            "name": name,
            "present": false,
            "pattern": false,
            "f_interpreter": false,
            "t2": false,
            "cuda": false,
            "hip": false,
            "missing_lowerings": ["opcode"],
            "note": "not in the opcode registry"
        });
    }
    let f = lookup(&name, KindClass::F, "interpreter");
    let t2 = lookup(&name, KindClass::T2, "interpreter");
    let cuda = lookup(&name, KindClass::F, "cuda");
    let hip = lookup(&name, KindClass::F, "hip");
    let mut missing = Vec::new();
    if !f.available {
        missing.push("F interpreter".to_string());
    }
    if !t2.available {
        missing.push("T2".to_string());
    }
    if !cuda.available {
        missing.push(
            if cuda.unknown {
                "cuda (unwitnessed)"
            } else {
                "cuda"
            }
            .to_string(),
        );
    }
    if !hip.available {
        missing.push(
            if hip.unknown {
                "hip (unwitnessed)"
            } else {
                "hip"
            }
            .to_string(),
        );
    }
    json!({
        "name": name,
        "present": true,
        "pattern": pattern,
        "f_interpreter": f.available,
        "t2": t2.available,
        "cuda": cuda.available,
        "hip": hip.available,
        "missing_lowerings": missing,
        "note": if pattern {
            "opcode and reference pattern are present; missing entries are lowerings, not missing opcodes"
        } else {
            "opcode is registered but has no reference pattern yet"
        }
    })
}

/// Audit a required set. `ok` means every opcode is present; it does **not**
/// mean every lowering exists. Read `gaps` for missing lanes/targets.
pub fn opcode_audit(required: &[String]) -> Json {
    let entries: Vec<Json> = required.iter().map(|o| opcode_entry(o)).collect();
    let missing_opcodes: Vec<String> = entries
        .iter()
        .filter(|e| e["present"].as_bool() != Some(true))
        .filter_map(|e| e["name"].as_str().map(str::to_string))
        .collect();
    let gaps: Vec<Json> = entries
        .iter()
        .filter(|e| e["present"].as_bool() == Some(true))
        .filter(|e| {
            e["missing_lowerings"]
                .as_array()
                .map(|a| !a.is_empty())
                .unwrap_or(false)
        })
        .cloned()
        .collect();
    json!({
        "ok": missing_opcodes.is_empty(),
        "opcodes_present": entries.len() - missing_opcodes.len(),
        "opcodes_required": entries.len(),
        "missing_opcodes": missing_opcodes,
        "gaps": gaps,
        "opcodes": entries,
        "rule": "Presence is not lowering support. An opcode with a pattern is present even when a kind/target lacks a lowering; use another lane or add the lowering."
    })
}

#[cfg(test)]
fn t2_drift_errors(cells: &[jotnar::capability::Cell]) -> Vec<String> {
    use jotnar::capability::{Kind, Status};
    let mut errors = Vec::new();
    for op in T2_VULKAN {
        let hit = cells
            .iter()
            .find(|c| c.op == *op && c.kind == Kind::T2 && c.target == "vulkan");
        if !matches!(hit.map(|c| c.status), Some(Status::Supported)) {
            errors.push(format!(
                "{op} is in T2_VULKAN but has no supported descriptor cell"
            ));
        }
    }
    for c in cells {
        if c.kind != Kind::T2 || c.status != Status::Supported {
            continue;
        }
        let declared = match c.target {
            "interpreter" => T2_INTERPRETER,
            "nonfpu" => T2_NONFPU,
            "vulkan" => T2_VULKAN,
            _ => continue,
        };
        if !declared.contains(&c.op) {
            errors.push(format!(
                "descriptor claims {}/{} on {} but the declared set does not include it",
                c.op,
                c.kind.as_str(),
                c.target
            ));
        }
    }
    errors
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qwen2_opcode_audit_never_reports_present_ops_as_missing() {
        let required = profile_ops("qwen2").unwrap();
        let audit = opcode_audit(&required);
        assert_eq!(audit["ok"], json!(true));
        assert_eq!(audit["missing_opcodes"], json!([]));
        let ops = audit["opcodes"].as_array().unwrap();
        let rotary = ops.iter().find(|e| e["name"] == json!("ROTARY")).unwrap();
        assert_eq!(rotary["present"], json!(true));
        assert_eq!(rotary["t2"], json!(true));
        assert!(!rotary["missing_lowerings"]
            .as_array()
            .unwrap()
            .iter()
            .any(|m| m == "T2"));
        assert!(profile_ops("not-a-model").is_err());
    }

    #[test]
    fn capability_matrix_matches_core() {
        // T2 DIV is part of the current core and must be reported on both
        // exact targets.
        assert!(lookup("DIV", KindClass::T2, "interpreter").available);
        assert!(lookup("DIV", KindClass::T2, "nonfpu").available);
        // T2 selection is now part of the core on both exact targets.
        for op in ["SELECT", "GT"] {
            assert!(
                lookup(op, KindClass::T2, "interpreter").available,
                "{op} must be available on T2/interpreter"
            );
            assert!(
                lookup(op, KindClass::T2, "nonfpu").available,
                "{op} must be available on T2/nonfpu"
            );
        }
        // Vulkan carries the four-plane T2 arithmetic subset.
        for op in ["MUL", "SQUARE", "ADD", "SUB", "MATMUL"] {
            assert!(
                lookup(op, KindClass::T2, "vulkan").available,
                "{op} must be available on T2/vulkan"
            );
        }
        assert!(
            !lookup("SELECT", KindClass::T2, "vulkan").available,
            "SELECT T2 is not lowered on Vulkan yet"
        );
        // F64 elementwise/transpose are available in the current core; SQUARE
        // is still Triple-only.
        for op in [
            "SUB",
            "ADD",
            "MUL",
            "TRANSPOSE",
            "SILU",
            "SOFTMAX",
            "RESHAPE3",
        ] {
            let a = lookup(op, KindClass::F, "interpreter");
            assert!(a.available, "{op} must be available on F64: {}", a.reason);
        }
        let sq = lookup("SQUARE", KindClass::F, "interpreter");
        assert!(!sq.available, "SQUARE must still be Triple-only");
        assert!(sq.reason.contains("Triple-only"), "{}", sq.reason);
        // Training-step ops are in the linked core. Derive the set from the
        // registry so the matrix and the registry move together.
        let training: Vec<&str> = jotnar::ops::registry()
            .iter()
            .map(|d| d.name)
            .filter(|n| *n == "ADAM" || n.ends_with("_BWD"))
            .collect();
        assert_eq!(training.len(), 18, "training op count");
        for op in training {
            assert!(
                lookup(op, KindClass::F, "interpreter").available,
                "{op} must be available on F/interpreter"
            );
            assert!(
                !lookup(op, KindClass::T, "interpreter").available,
                "{op} is F-only; T must refuse"
            );
            assert!(
                !lookup(op, KindClass::T2, "interpreter").available,
                "{op} is F-only; T2 must refuse"
            );
            assert!(
                !lookup(op, KindClass::I, "interpreter").available,
                "{op} is F-only; I must refuse"
            );
        }
        // ARGMAX has a T2 interpreter lowering; nonfpu still refuses F.
        assert!(lookup("ARGMAX", KindClass::T2, "interpreter").available);
        assert!(!lookup("ARGMAX", KindClass::F, "nonfpu").available);
        assert!(lookup("ARGMAX", KindClass::T2, "nonfpu").available);
        // T2 nonfpu uses the shared C structural patterns for CONCAT/SLICE/
        // RESHAPE/TRANSPOSE, so the set matches the interpreter's T2 set.
        assert!(lookup("CONCAT", KindClass::T2, "interpreter").available);
        assert!(lookup("CONCAT", KindClass::T2, "nonfpu").available);
        assert!(lookup("TRANSPOSE", KindClass::T2, "nonfpu").available);
        // GATHER selects rows; T2 must carry the mantissa with the other
        // planes, not silently drop it.
        assert!(lookup("GATHER", KindClass::T2, "interpreter").available);
        assert!(lookup("GATHER", KindClass::T2, "nonfpu").available);
    }

    #[test]
    fn descriptor_and_declared_t2_sets_do_not_drift() {
        let errors = t2_drift_errors(&jotnar::capability::slice_cells());
        assert!(errors.is_empty(), "{}", errors.join("\n"));
    }

    #[test]
    fn drift_gate_can_say_no() {
        use jotnar::capability::{Cell, Kind, Status, Width};
        let broken = vec![Cell {
            op: "NOT_IN_T2_VULKAN",
            kind: Kind::T2,
            width: Width::T2(24),
            target: "vulkan",
            status: Status::Supported,
            reason: "synthetic",
            witness: None,
        }];
        let errors = t2_drift_errors(&broken);
        assert!(
            !errors.is_empty(),
            "the drift gate must reject a foreign cell"
        );
    }

    #[test]
    fn descriptor_width_is_part_of_the_key() {
        use jotnar::capability::Width;
        // CUDA is f32-only: an F64 request must not be answered by the f32 cell.
        assert!(lookup("MATMUL", KindClass::F, "cuda").available);
        assert!(
            !lookup_width("MATMUL", KindClass::F, Some(Width::F64), "cuda").available,
            "F64/CUDA must not be supported by the f32 cell"
        );
        // C writes double: an F32 request must not be answered by the f64 cell.
        assert!(!lookup_width("MATMUL", KindClass::F, Some(Width::F32), "c").available);
        assert!(lookup_width("MATMUL", KindClass::F, Some(Width::F64), "c").available);
    }

    #[test]
    fn emitter_refusals_are_not_blanket_yes() {
        // The emitters refuse these; the matrix must not claim them.
        for (op, target) in [
            ("SQUARE", "c"),
            ("SQUARE", "rust"),
            ("GATHER", "rust"),
            ("GT", "c"),
            ("GT", "rust"),
            ("CONV2D", "vulkan"),
            ("DECONV2D", "vulkan"),
            ("SOFTMAX", "vulkan"),
            ("GELU", "vulkan"),
        ] {
            let a = lookup(op, KindClass::F, target);
            assert!(
                !a.available,
                "{op} on {target} must not be available: {}",
                a.reason
            );
        }
        // An op with no descriptor cell on an emitter is unknown, not yes.
        let a = lookup("ATTN", KindClass::F, "rust");
        assert!(
            a.unknown,
            "unwitnessed emitter float must be unknown: {a:?}"
        );
        assert!(!a.available);
    }

    #[test]
    fn t2_config_detection() {
        assert!(has_t2_config("CONFIG t2 24\nIN A AS T:HW\n"));
        assert!(!has_t2_config("CONFIG bridge_f 24\nIN A AS T:HW\n"));
    }

    #[test]
    fn t2_display_spelling_is_presentation_only() {
        assert_eq!(display_layout("T:[6,1]", true), "T2:[6,1]");
        assert_eq!(display_layout("T:HW", true), "T2:HW");
        assert_eq!(display_layout("T:HW^T", true), "T2:HW^T");
        assert_eq!(display_layout("T", true), "T2");
        assert_eq!(display_layout("UNKNOWN", true), "UNKNOWN");
        assert_eq!(display_layout("F:HW", true), "F:HW");
        assert_eq!(display_layout("T:HW", false), "T:HW");
    }

    #[test]
    fn residual_classes_are_explicit() {
        assert_eq!(residual_class("MUL", KindClass::T2), "lattice_closed");
        assert_eq!(residual_class("CONCAT", KindClass::T2), "lattice_closed");
        assert_eq!(residual_class("ADD", KindClass::T2), "bridge_quantized");
        assert_eq!(residual_class("SUB", KindClass::T2), "bridge_quantized");
        assert_eq!(residual_class("MATMUL", KindClass::T2), "bridge_quantized");
        assert_eq!(residual_class("IADD", KindClass::I), "integer_exact");
        assert_eq!(residual_class("ADD", KindClass::F), "float_agreement");
    }

    #[test]
    fn frame_target_is_deferred() {
        assert!(!TARGETS.contains(&"frame"));
        assert!(parse_target("frame").is_err());
        assert_eq!(parse_target("rust-step").unwrap(), "rust");
    }
}
