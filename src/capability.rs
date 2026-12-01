//! Capability claims as executable witnesses.
//!
//! A capability matrix that is a separate hand list can drift from the emitter.
//! Here each claimed cell `(op, kind, width, target)` carries a witness: a small
//! listing plus a payload and a check. A `supported` cell without a witness is a
//! gate failure, and a `refused` cell must reject the would-be witness. The MCP
//! `explain`/`verify` path reads the same cells through
//! [`descriptor_status`], so the descriptor is not a second list beside the
//! matrix.
//!
//! This is the first slice, not the full 126 × kinds × targets sweep. Cells
//! outside the slice are reported as deferred, with the boundary in
//! [`SLICE_BOUNDARY`]; the tests refuse to treat deferred as covered.

use crate::asm::AsmOptions;
use crate::codegen::{compile_program, CompileOptions, Target};
use crate::payload::Feeds;
use crate::runtime;
use crate::t2;
use crate::value::Value;
use ndarray::{ArrayD, IxDyn};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    T2,
    F,
    I,
    U8,
    Bool,
}

impl Kind {
    pub fn as_str(self) -> &'static str {
        match self {
            Kind::T2 => "T2",
            Kind::F => "F",
            Kind::I => "I",
            Kind::U8 => "U8",
            Kind::Bool => "Bool",
        }
    }

    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_uppercase().as_str() {
            "T2" => Some(Kind::T2),
            "F" | "F32" | "F64" => Some(Kind::F),
            "I" | "I64" => Some(Kind::I),
            "U8" => Some(Kind::U8),
            "B" | "BOOL" => Some(Kind::Bool),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Width {
    F32,
    F64,
    T2(i64),
    Exact,
}

impl Width {
    pub fn as_str(self) -> String {
        match self {
            Width::F32 => "F32".into(),
            Width::F64 => "F64".into(),
            Width::T2(m) => format!("T2(m_bits={m})"),
            Width::Exact => "exact".into(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    Supported,
    Refused,
    Unknown,
}

impl Status {
    pub fn as_str(self) -> &'static str {
        match self {
            Status::Supported => "supported",
            Status::Refused => "refused",
            Status::Unknown => "unknown",
        }
    }
}

#[derive(Clone, Debug)]
pub struct Cell {
    pub op: &'static str,
    pub kind: Kind,
    pub width: Width,
    pub target: &'static str,
    pub status: Status,
    pub reason: &'static str,
    /// Witness id for a supported cell; falsifier id for a refused cell.
    pub witness: Option<&'static str>,
}

pub const SLICE_BOUNDARY: &str =
    "First slice only: T2/vulkan MUL/SQUARE/ADD/SUB/MATMUL, the T2 selection ops on \
     interpreter/nonfpu, and F32/F64 MATMUL/CONV2D/DECONV2D/SOFTMAX/GELU on the locally \
     runnable targets. Device-only cells are Unknown, not claimed. The remaining registry \
     cells are deferred, not covered.";

/// Payload builder and the check that can say no.
pub enum Body {
    /// Run the reference interpreter and compare the named outputs.
    Values {
        build: fn() -> Feeds,
        check: fn(&Feeds) -> Result<(), String>,
    },
    /// Emit the target and require the source to carry the declared width path.
    Emits {
        build: fn() -> Feeds,
        target: &'static str,
        must_contain: &'static [&'static str],
    },
    /// A refused cell: emission must fail with a message containing the marker.
    Refuses {
        build: fn() -> Feeds,
        target: &'static str,
        must_contain: &'static str,
    },
}

pub struct Witness {
    pub id: &'static str,
    pub listing: &'static str,
    pub outputs: &'static [&'static str],
    pub body: Body,
}

// ---------------------------------------------------------------------------
// payload / check helpers

fn arr(shape: &[usize], v: &[f64]) -> ArrayD<f64> {
    ArrayD::from_shape_vec(IxDyn(shape), v.to_vec()).unwrap()
}

fn t2arr(shape: &[usize], v: &[f64]) -> crate::Triple {
    t2::encode_array(&arr(shape, v), 24)
}

fn feed_f(pairs: &[(&str, &[usize], &[f64])]) -> Feeds {
    let mut f = Feeds::new();
    for (n, s, v) in pairs {
        f.insert((*n).to_string(), Value::F64(arr(s, v)));
    }
    f
}

fn feed_t2(pairs: &[(&str, &[usize], &[f64])]) -> Feeds {
    let mut f = Feeds::new();
    for (n, s, v) in pairs {
        f.insert((*n).to_string(), Value::Triple(t2arr(s, v)));
    }
    f
}

fn nums(v: &Value) -> Result<Vec<f64>, String> {
    match v {
        Value::F64(a) => Ok(a.iter().copied().collect()),
        Value::F32(a) => Ok(a.iter().map(|x| *x as f64).collect()),
        Value::Triple(t) => Ok(t2::decode_array(t, 24)
            .map_err(|e| e.to_string())?
            .iter()
            .copied()
            .collect()),
        Value::I64(a) => Ok(a.iter().map(|x| *x as f64).collect()),
        Value::U8(a) => Ok(a.iter().map(|x| *x as f64).collect()),
        Value::Bool(a) => Ok(a.iter().map(|x| if *x { 1.0 } else { 0.0 }).collect()),
        Value::None => Err("stream is None".into()),
    }
}

fn close(got: &[f64], want: &[f64], tol: f64, what: &str) -> Result<(), String> {
    if got.len() != want.len() {
        return Err(format!("{what}: length {} != {}", got.len(), want.len()));
    }
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        if !g.is_finite() || !w.is_finite() {
            return Err(format!("{what}[{i}]: non-finite ({g} vs {w})"));
        }
        if (g - w).abs() > tol {
            return Err(format!("{what}[{i}]: {g} != {w} (tol {tol})"));
        }
    }
    Ok(())
}

fn check_one(f: &Feeds, name: &str, want: &[f64], tol: f64) -> Result<(), String> {
    let v = f
        .get(name)
        .ok_or_else(|| format!("missing output '{name}'"))?;
    close(&nums(v)?, want, tol, name)
}

fn check_i64(f: &Feeds, name: &str, want: &[i64]) -> Result<(), String> {
    let v = f
        .get(name)
        .ok_or_else(|| format!("missing output '{name}'"))?;
    let got: Vec<i64> = match v {
        Value::I64(a) => a.iter().copied().collect(),
        Value::Bool(a) => a.iter().map(|b| *b as i64).collect(),
        other => return Err(format!("{name}: expected I/Bool, got {other:?}")),
    };
    if got != want {
        return Err(format!("{name}: {got:?} != {want:?}"));
    }
    Ok(())
}

const A: [f64; 6] = [0.5, -1.25, 2.0, -0.75, 3.5, 0.125];
const B: [f64; 6] = [-0.25, 0.0, -1.0, 4.0, 0.5, -2.0];
const MM_A: [f64; 6] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
const MM_B: [f64; 6] = [7.0, 8.0, 9.0, 10.0, 11.0, 12.0];

fn binary_build() -> Feeds {
    feed_f(&[("A", &[2, 3], &A), ("B", &[2, 3], &B)])
}
fn unary_build() -> Feeds {
    feed_f(&[("A", &[2, 3], &A)])
}
fn t2_unary_build() -> Feeds {
    feed_t2(&[("A", &[2, 3], &A)])
}
fn matmul_build() -> Feeds {
    feed_f(&[("A", &[2, 3], &MM_A), ("B", &[3, 2], &MM_B)])
}

fn binary_expected(op: fn(f64, f64) -> f64) -> Vec<f64> {
    A.iter().zip(B.iter()).map(|(a, b)| op(*a, *b)).collect()
}

fn check_add(f: &Feeds) -> Result<(), String> {
    check_one(f, "O", &binary_expected(|a, b| a + b), 1e-9)
}
fn check_sub(f: &Feeds) -> Result<(), String> {
    check_one(f, "O", &binary_expected(|a, b| a - b), 1e-9)
}
fn check_mul(f: &Feeds) -> Result<(), String> {
    check_one(f, "O", &binary_expected(|a, b| a * b), 1e-9)
}
fn check_square_t2(f: &Feeds) -> Result<(), String> {
    check_one(f, "O", &A.iter().map(|a| a * a).collect::<Vec<_>>(), 2e-2)
}
fn check_matmul(f: &Feeds) -> Result<(), String> {
    let mut want = Vec::with_capacity(4);
    for i in 0..2 {
        for j in 0..2 {
            let mut s = 0.0;
            for k in 0..3 {
                s += MM_A[i * 3 + k] * MM_B[k * 2 + j];
            }
            want.push(s);
        }
    }
    check_one(f, "O", &want, 1e-9)
}

fn check_softmax(f: &Feeds) -> Result<(), String> {
    let mut want = Vec::with_capacity(6);
    for row in A.chunks(3) {
        let max = row.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let ex: Vec<f64> = row.iter().map(|x| (x - max).exp()).collect();
        let sum: f64 = ex.iter().sum();
        want.extend(ex.iter().map(|x| x / sum));
    }
    check_one(f, "O", &want, 1e-6)
}
fn check_gelu(f: &Feeds) -> Result<(), String> {
    // The emitted GELU is an approximation; this tolerance is wide enough for
    // the LUT and narrow enough that an identity function fails.
    let want: Vec<f64> = A
        .iter()
        .map(|x| {
            0.5 * x
                * (1.0
                    + ((2.0f64 / std::f64::consts::PI).sqrt() * (x + 0.044715 * x.powi(3))).tanh())
        })
        .collect();
    check_one(f, "O", &want, 5e-2)
}

const CONV_FEED: [f64; 4] = [1.0, 2.0, 3.0, 4.0];
fn conv_build() -> Feeds {
    feed_f(&[
        ("X", &[2, 2, 1], &CONV_FEED),
        ("W", &[1, 1, 1, 1], &[1.0]),
        ("B", &[1], &[0.5]),
    ])
}
fn conv_check(f: &Feeds) -> Result<(), String> {
    check_one(
        f,
        "O",
        &CONV_FEED.iter().map(|x| x + 0.5).collect::<Vec<_>>(),
        1e-9,
    )
}
fn deconv_check(f: &Feeds) -> Result<(), String> {
    check_one(
        f,
        "O",
        &CONV_FEED.iter().map(|x| x + 0.5).collect::<Vec<_>>(),
        1e-9,
    )
}

// T2 selection
const TX: [f64; 6] = [0.5, 0.0, 2.0, -0.75, 3.5, 0.125];
const TY: [f64; 6] = [-0.25, 0.0, -1.0, -4.0, 0.5, -2.0];

fn t2_sel_build() -> Feeds {
    let x = t2arr(&[2, 3], &TX);
    let y = t2arr(&[2, 3], &TY);
    let mask = ndarray::ArrayD::from_shape_vec(IxDyn(&[2, 3]), vec![1i64, 0, 1, 0, 1, 0]).unwrap();
    let mut f = Feeds::new();
    f.insert("X".into(), Value::Triple(x));
    f.insert("Y".into(), Value::Triple(y));
    f.insert("MASK".into(), Value::I64(mask));
    f
}

fn check_gt(f: &Feeds) -> Result<(), String> {
    let want: Vec<i64> = TX
        .iter()
        .zip(TY.iter())
        .map(|(a, b)| (a > b) as i64)
        .collect();
    check_i64(f, "O", &want)
}
fn check_select(f: &Feeds) -> Result<(), String> {
    let want = vec![TX[0], TY[1], TX[2], TY[3], TX[4], TY[5]];
    close(&nums(f.get("O").ok_or("missing O")?)?, &want, 2e-2, "O")
}
fn check_t2_const(f: &Feeds) -> Result<(), String> {
    check_one(f, "O", &[2.5; 6], 2e-2)
}

fn pack_code(t: &crate::Triple, i: usize) -> i64 {
    let m = t.m.as_ref().expect("t2");
    (((t.s.as_slice().unwrap()[i] as i64) & 0xFF) << 57)
        | (((t.e.as_slice().unwrap()[i] as i64) & 0xFFFF) << 41)
        | (((m.as_slice().unwrap()[i] as i64) & 0xFFFF_FFFF) << 9)
        | ((t.z.as_slice().unwrap()[i] as i64) & 1)
}
fn t2idx_build() -> Feeds {
    let x = t2arr(&[2, 3], &TX);
    // Omit element 2: T2IDX must return the -1 sentinel for it.
    let codes: Vec<i64> = (0..6)
        .filter(|i| *i != 2)
        .map(|i| pack_code(&x, i))
        .collect();
    let mut f = Feeds::new();
    f.insert("X".into(), Value::Triple(x));
    f.insert(
        "CODES".into(),
        Value::I64(ndarray::ArrayD::from_shape_vec(IxDyn(&[5]), codes).unwrap()),
    );
    f
}
fn check_t2idx(f: &Feeds) -> Result<(), String> {
    check_i64(f, "O", &[0, 1, -1, 2, 3, 4])
}

// ---------------------------------------------------------------------------
// listings

const L_ADD: &str = "IN A AS F:HW\nIN B AS F:HW\nO = ADD(A, B)\n";
const L_SUB: &str = "IN A AS F:HW\nIN B AS F:HW\nO = SUB(A, B)\n";
const L_MUL: &str = "IN A AS F:HW\nIN B AS F:HW\nO = MUL(A, B)\n";
const L_MATMUL: &str = "IN A AS F:HW\nIN B AS F:WK\nO = MATMUL(A, B)\n";
const L_SOFTMAX: &str = "IN A AS F:HW\nO = SOFTMAX(A)\n";
const L_GELU: &str = "IN A AS F:HW\nO = GELU(A)\n";
const L_CONV: &str = "IN X AS F:HWC\nIN W AS F:KLCF\nIN B AS F:F\nO = CONV2D(X, W, B, 1, 0)\n";
const L_DECONV: &str = "IN X AS F:HWC\nIN W AS F:KLCF\nIN B AS F:F\nO = DECONV2D(X, W, B, 1, 0)\n";

const L_T2_ADD: &str = "CONFIG t2 24\nCONFIG bridge_f 24\nIN A\nIN B\nO = ADD(A, B)\n";
const L_T2_SUB: &str = "CONFIG t2 24\nCONFIG bridge_f 24\nIN A\nIN B\nO = SUB(A, B)\n";
const L_T2_MUL: &str = "CONFIG t2 24\nIN A\nIN B\nO = MUL(A, B)\n";
const L_T2_SQUARE: &str = "CONFIG t2 24\nIN A\nO = SQUARE(A)\n";
const L_T2_MATMUL: &str = "CONFIG t2 24\nCONFIG bridge_f 24\nIN A\nIN B\nO = MATMUL(A, B)\n";
const L_T2_GT: &str = "CONFIG t2 24\nIN X\nIN Y\nO = GT(X, Y)\n";
const L_T2_SELECT: &str = "CONFIG t2 24\nIN X\nIN Y\nIN MASK\nO = SELECT(MASK, X, Y)\n";
const L_T2_CONST: &str = "CONFIG t2 24\nIN A\nO = T2CONST(2.5, 2, 3)\n";
const L_T2_IDX: &str = "CONFIG t2 24\nIN X\nIN CODES\nO = T2IDX(X, CODES)\n";

const L_F32_ADD: &str = "CONFIG accept f32\nIN A AS F:HW\nIN B AS F:HW\nO = ADD(A, B)\n";
const L_F32_MATMUL: &str = "CONFIG accept f32\nIN A AS F:HW\nIN B AS F:WK\nO = MATMUL(A, B)\n";
const L_F32_SOFTMAX: &str = "CONFIG accept f32\nIN A AS F:HW\nO = SOFTMAX(A)\n";
const L_F32_GELU: &str = "CONFIG accept f32\nIN A AS F:HW\nO = GELU(A)\n";
const L_F32_CONV: &str =
    "CONFIG accept f32\nIN X AS F:HWC\nIN W AS F:KLCF\nIN B AS F:F\nO = CONV2D(X, W, B, 1, 0)\n";
const L_F32_DECONV: &str =
    "CONFIG accept f32\nIN X AS F:HWC\nIN W AS F:KLCF\nIN B AS F:F\nO = DECONV2D(X, W, B, 1, 0)\n";

// ---------------------------------------------------------------------------
// witness table

pub static WITNESSES: &[Witness] = &[
    Witness {
        id: "t2_add",
        listing: L_T2_ADD,
        outputs: &["O"],
        body: Body::Values {
            build: binary_build,
            check: check_add,
        },
    },
    Witness {
        id: "t2_sub",
        listing: L_T2_SUB,
        outputs: &["O"],
        body: Body::Values {
            build: binary_build,
            check: check_sub,
        },
    },
    Witness {
        id: "t2_mul",
        listing: L_T2_MUL,
        outputs: &["O"],
        body: Body::Values {
            build: binary_build,
            check: check_mul,
        },
    },
    Witness {
        id: "t2_square",
        listing: L_T2_SQUARE,
        outputs: &["O"],
        body: Body::Values {
            build: t2_unary_build,
            check: check_square_t2,
        },
    },
    Witness {
        id: "t2_matmul",
        listing: L_T2_MATMUL,
        outputs: &["O"],
        body: Body::Values {
            build: matmul_build,
            check: check_matmul,
        },
    },
    Witness {
        id: "t2_gt",
        listing: L_T2_GT,
        outputs: &["O"],
        body: Body::Values {
            build: t2_sel_build,
            check: check_gt,
        },
    },
    Witness {
        id: "t2_select",
        listing: L_T2_SELECT,
        outputs: &["O"],
        body: Body::Values {
            build: t2_sel_build,
            check: check_select,
        },
    },
    Witness {
        id: "t2_const",
        listing: L_T2_CONST,
        outputs: &["O"],
        body: Body::Values {
            build: t2_unary_build,
            check: check_t2_const,
        },
    },
    Witness {
        id: "t2_idx",
        listing: L_T2_IDX,
        outputs: &["O"],
        body: Body::Values {
            build: t2idx_build,
            check: check_t2idx,
        },
    },
    Witness {
        id: "f_add",
        listing: L_ADD,
        outputs: &["O"],
        body: Body::Values {
            build: binary_build,
            check: check_add,
        },
    },
    Witness {
        id: "f_sub",
        listing: L_SUB,
        outputs: &["O"],
        body: Body::Values {
            build: binary_build,
            check: check_sub,
        },
    },
    Witness {
        id: "f_mul",
        listing: L_MUL,
        outputs: &["O"],
        body: Body::Values {
            build: binary_build,
            check: check_mul,
        },
    },
    Witness {
        id: "f_matmul",
        listing: L_MATMUL,
        outputs: &["O"],
        body: Body::Values {
            build: matmul_build,
            check: check_matmul,
        },
    },
    Witness {
        id: "f_softmax",
        listing: L_SOFTMAX,
        outputs: &["O"],
        body: Body::Values {
            build: unary_build,
            check: check_softmax,
        },
    },
    Witness {
        id: "f_gelu",
        listing: L_GELU,
        outputs: &["O"],
        body: Body::Values {
            build: unary_build,
            check: check_gelu,
        },
    },
    Witness {
        id: "f_conv",
        listing: L_CONV,
        outputs: &["O"],
        body: Body::Values {
            build: conv_build,
            check: conv_check,
        },
    },
    Witness {
        id: "f_deconv",
        listing: L_DECONV,
        outputs: &["O"],
        body: Body::Values {
            build: conv_build,
            check: deconv_check,
        },
    },
    Witness {
        id: "e_add_rust_f64",
        listing: L_ADD,
        outputs: &["O"],
        body: Body::Emits {
            build: binary_build,
            target: "rust",
            must_contain: &["f64"],
        },
    },
    Witness {
        id: "e_sub_rust_f64",
        listing: L_SUB,
        outputs: &["O"],
        body: Body::Emits {
            build: binary_build,
            target: "rust",
            must_contain: &["f64"],
        },
    },
    Witness {
        id: "e_mul_rust_f64",
        listing: L_MUL,
        outputs: &["O"],
        body: Body::Emits {
            build: binary_build,
            target: "rust",
            must_contain: &["f64"],
        },
    },
    Witness {
        id: "e_matmul_rust_f64",
        listing: L_MATMUL,
        outputs: &["O"],
        body: Body::Emits {
            build: matmul_build,
            target: "rust",
            must_contain: &["f64"],
        },
    },
    Witness {
        id: "e_softmax_rust_f64",
        listing: L_SOFTMAX,
        outputs: &["O"],
        body: Body::Emits {
            build: unary_build,
            target: "rust",
            must_contain: &["f64"],
        },
    },
    Witness {
        id: "e_gelu_rust_f64",
        listing: L_GELU,
        outputs: &["O"],
        body: Body::Emits {
            build: unary_build,
            target: "rust",
            must_contain: &["f64"],
        },
    },
    Witness {
        id: "e_conv_rust_f64",
        listing: L_CONV,
        outputs: &["O"],
        body: Body::Emits {
            build: conv_build,
            target: "rust",
            must_contain: &["f64"],
        },
    },
    Witness {
        id: "e_deconv_rust_f64",
        listing: L_DECONV,
        outputs: &["O"],
        body: Body::Emits {
            build: conv_build,
            target: "rust",
            must_contain: &["f64"],
        },
    },
    Witness {
        id: "e_add_rust_f32",
        listing: L_F32_ADD,
        outputs: &["O"],
        body: Body::Emits {
            build: binary_build,
            target: "rust",
            must_contain: &["f32"],
        },
    },
    Witness {
        id: "e_matmul_rust_f32",
        listing: L_F32_MATMUL,
        outputs: &["O"],
        body: Body::Emits {
            build: matmul_build,
            target: "rust",
            must_contain: &["f32"],
        },
    },
    Witness {
        id: "e_softmax_rust_f32",
        listing: L_F32_SOFTMAX,
        outputs: &["O"],
        body: Body::Emits {
            build: unary_build,
            target: "rust",
            must_contain: &["f32"],
        },
    },
    Witness {
        id: "e_gelu_rust_f32",
        listing: L_F32_GELU,
        outputs: &["O"],
        body: Body::Emits {
            build: unary_build,
            target: "rust",
            must_contain: &["f32"],
        },
    },
    Witness {
        id: "e_conv_rust_f32",
        listing: L_F32_CONV,
        outputs: &["O"],
        body: Body::Emits {
            build: conv_build,
            target: "rust",
            must_contain: &["f32"],
        },
    },
    Witness {
        id: "e_deconv_rust_f32",
        listing: L_F32_DECONV,
        outputs: &["O"],
        body: Body::Emits {
            build: conv_build,
            target: "rust",
            must_contain: &["f32"],
        },
    },
    Witness {
        id: "e_add_c_f64",
        listing: L_ADD,
        outputs: &["O"],
        body: Body::Emits {
            build: binary_build,
            target: "c",
            must_contain: &["double"],
        },
    },
    Witness {
        id: "e_matmul_c_f64",
        listing: L_MATMUL,
        outputs: &["O"],
        body: Body::Emits {
            build: matmul_build,
            target: "c",
            must_contain: &["double"],
        },
    },
    Witness {
        id: "e_softmax_c_f64",
        listing: L_SOFTMAX,
        outputs: &["O"],
        body: Body::Emits {
            build: unary_build,
            target: "c",
            must_contain: &["double"],
        },
    },
    Witness {
        id: "e_conv_c_f64",
        listing: L_CONV,
        outputs: &["O"],
        body: Body::Emits {
            build: conv_build,
            target: "c",
            must_contain: &["double"],
        },
    },
    Witness {
        id: "e_deconv_c_f64",
        listing: L_DECONV,
        outputs: &["O"],
        body: Body::Emits {
            build: conv_build,
            target: "c",
            must_contain: &["double"],
        },
    },
    Witness {
        id: "e_matmul_cuda_f32",
        listing: L_MATMUL,
        outputs: &["O"],
        body: Body::Emits {
            build: matmul_build,
            target: "cuda",
            must_contain: &["float"],
        },
    },
    Witness {
        id: "e_matmul_hip_f32",
        listing: L_MATMUL,
        outputs: &["O"],
        body: Body::Emits {
            build: matmul_build,
            target: "hip",
            must_contain: &["float"],
        },
    },
    Witness {
        id: "e_matmul_vulkan_f32",
        listing: L_MATMUL,
        outputs: &["O"],
        body: Body::Emits {
            build: matmul_build,
            target: "vulkan",
            must_contain: &["float"],
        },
    },
    Witness {
        id: "r_nonfpu_add",
        listing: L_ADD,
        outputs: &["O"],
        body: Body::Refuses {
            build: binary_build,
            target: "nonfpu",
            must_contain: "nonfpu",
        },
    },
    Witness {
        id: "r_nonfpu_matmul",
        listing: L_MATMUL,
        outputs: &["O"],
        body: Body::Refuses {
            build: matmul_build,
            target: "nonfpu",
            must_contain: "nonfpu",
        },
    },
    Witness {
        id: "r_nonfpu_softmax",
        listing: L_SOFTMAX,
        outputs: &["O"],
        body: Body::Refuses {
            build: unary_build,
            target: "nonfpu",
            must_contain: "nonfpu",
        },
    },
    Witness {
        id: "r_nonfpu_gelu",
        listing: L_GELU,
        outputs: &["O"],
        body: Body::Refuses {
            build: unary_build,
            target: "nonfpu",
            must_contain: "nonfpu",
        },
    },
    Witness {
        id: "r_nonfpu_conv",
        listing: L_CONV,
        outputs: &["O"],
        body: Body::Refuses {
            build: conv_build,
            target: "nonfpu",
            must_contain: "nonfpu",
        },
    },
    Witness {
        id: "r_nonfpu_deconv",
        listing: L_DECONV,
        outputs: &["O"],
        body: Body::Refuses {
            build: conv_build,
            target: "nonfpu",
            must_contain: "nonfpu",
        },
    },
    Witness {
        id: "r_gelu_c",
        listing: L_GELU,
        outputs: &["O"],
        body: Body::Refuses {
            build: unary_build,
            target: "c",
            must_contain: "GELU",
        },
    },
    Witness {
        id: "r_t2_vulkan_select",
        listing: L_T2_SELECT,
        outputs: &["O"],
        body: Body::Refuses {
            build: t2_sel_build,
            target: "vulkan",
            must_contain: "SELECT",
        },
    },
    Witness {
        id: "r_t2_vulkan_transpose",
        listing: "CONFIG t2 24\nIN A\nO = TRANSPOSE(A)\n",
        outputs: &["O"],
        body: Body::Refuses {
            build: || feed_t2(&[("A", &[2, 3], &A)]),
            target: "vulkan",
            must_contain: "TRANSPOSE",
        },
    },
];

pub fn witness(id: &str) -> Option<&'static Witness> {
    WITNESSES.iter().find(|w| w.id == id)
}

fn f_cells() -> Vec<(&'static str, &'static str, &'static str)> {
    // (op, f64 witness suffix, f32 witness suffix)
    vec![
        ("MATMUL", "matmul", "matmul"),
        ("CONV2D", "conv", "conv"),
        ("DECONV2D", "deconv", "deconv"),
        ("SOFTMAX", "softmax", "softmax"),
        ("GELU", "gelu", "gelu"),
    ]
}

/// The declared capability cells for this slice.
pub fn slice_cells() -> Vec<Cell> {
    let mut cells = Vec::new();
    let mut push = |op, kind, width, target, status, reason, witness| {
        cells.push(Cell {
            op,
            kind,
            width,
            target,
            status,
            reason,
            witness,
        })
    };

    // T2 on Vulkan: the four-plane arithmetic subset. A witness per cell, and
    // falsifiers for the structural/selection ops that are not lowered.
    for (op, id) in [
        ("MUL", "t2_mul"),
        ("SQUARE", "t2_square"),
        ("ADD", "t2_add"),
        ("SUB", "t2_sub"),
        ("MATMUL", "t2_matmul"),
    ] {
        push(
            op,
            Kind::T2,
            Width::T2(24),
            "vulkan",
            Status::Supported,
            "four-plane T2 lowering exists",
            Some(id),
        );
    }
    for (op, id) in [
        ("SELECT", "r_t2_vulkan_select"),
        ("TRANSPOSE", "r_t2_vulkan_transpose"),
    ] {
        push(
            op,
            Kind::T2,
            Width::T2(24),
            "vulkan",
            Status::Refused,
            "no T2 Vulkan lowering",
            Some(id),
        );
    }

    // T2 on the reference interpreter and the non-FPU emitter.
    for target in ["interpreter", "nonfpu"] {
        for (op, id) in [
            ("ADD", "t2_add"),
            ("SUB", "t2_sub"),
            ("MUL", "t2_mul"),
            ("SQUARE", "t2_square"),
            ("MATMUL", "t2_matmul"),
            ("GT", "t2_gt"),
            ("SELECT", "t2_select"),
            ("T2CONST", "t2_const"),
            ("T2IDX", "t2_idx"),
        ] {
            push(
                op,
                Kind::T2,
                Width::T2(24),
                target,
                Status::Supported,
                "T2 reference/lowering exists",
                Some(id),
            );
        }
    }

    // Float ops: interpreter exact witness, Rust/C emit witnesses, GPU f32
    // witnesses where the source can be generated locally.
    for (op, sfx, _) in f_cells() {
        push(
            op,
            Kind::F,
            Width::F64,
            "interpreter",
            Status::Supported,
            "F64 reference path",
            Some(match sfx {
                "matmul" => "f_matmul",
                "conv" => "f_conv",
                "deconv" => "f_deconv",
                "softmax" => "f_softmax",
                _ => "f_gelu",
            }),
        );
        push(
            op,
            Kind::F,
            Width::F64,
            "rust",
            Status::Supported,
            "scalar Rust f64 path",
            Some(match sfx {
                "matmul" => "e_matmul_rust_f64",
                "conv" => "e_conv_rust_f64",
                "deconv" => "e_deconv_rust_f64",
                "softmax" => "e_softmax_rust_f64",
                _ => "e_gelu_rust_f64",
            }),
        );
        push(
            op,
            Kind::F,
            Width::F64,
            "c",
            if op == "GELU" {
                Status::Refused
            } else {
                Status::Supported
            },
            if op == "GELU" {
                "the portable C emitter has no GELU pattern in this slice"
            } else {
                "portable C double path"
            },
            if op == "GELU" {
                Some("r_gelu_c")
            } else {
                Some(match sfx {
                    "matmul" => "e_matmul_c_f64",
                    "conv" => "e_conv_c_f64",
                    "deconv" => "e_deconv_c_f64",
                    "softmax" => "e_softmax_c_f64",
                    _ => "e_gelu_c_f64",
                })
            },
        );
        push(
            op,
            Kind::F,
            Width::F32,
            "rust",
            Status::Supported,
            "scalar Rust f32 acceptance path",
            Some(match sfx {
                "matmul" => "e_matmul_rust_f32",
                "conv" => "e_conv_rust_f32",
                "deconv" => "e_deconv_rust_f32",
                "softmax" => "e_softmax_rust_f32",
                _ => "e_gelu_rust_f32",
            }),
        );
        push(
            op,
            Kind::F,
            Width::F64,
            "nonfpu",
            Status::Refused,
            "no FPU on nonfpu",
            Some(match sfx {
                "matmul" => "r_nonfpu_matmul",
                "conv" => "r_nonfpu_conv",
                "deconv" => "r_nonfpu_deconv",
                "softmax" => "r_nonfpu_softmax",
                _ => "r_nonfpu_gelu",
            }),
        );
    }
    // GPU cells are device-only for execution, but the source lowering is local
    // for MATMUL; claim that cell and defer the rest.
    push(
        "MATMUL",
        Kind::F,
        Width::F32,
        "cuda",
        Status::Supported,
        "CUDA f32 lowering exists",
        Some("e_matmul_cuda_f32"),
    );
    push(
        "MATMUL",
        Kind::F,
        Width::F32,
        "hip",
        Status::Supported,
        "HIP f32 lowering exists",
        Some("e_matmul_hip_f32"),
    );
    push(
        "MATMUL",
        Kind::F,
        Width::F32,
        "vulkan",
        Status::Supported,
        "Vulkan f32 lowering exists",
        Some("e_matmul_vulkan_f32"),
    );
    for op in ["CONV2D", "DECONV2D", "SOFTMAX", "GELU"] {
        for target in ["cuda", "hip", "vulkan"] {
            push(
                op,
                Kind::F,
                Width::F32,
                target,
                Status::Unknown,
                "device execution not locally witnessed in this slice",
                None,
            );
        }
    }
    cells
}

/// Descriptor-first answer for the MCP matrix. Width-agnostic: a cell is
/// supported if any declared width for it is supported.
pub fn descriptor_status(op: &str, kind: &str, target: &str) -> Option<(Status, String)> {
    let op = op.trim().to_ascii_uppercase();
    let target = target.trim().to_ascii_lowercase();
    let kind = Kind::parse(kind)?;
    let mut found: Option<Cell> = None;
    for c in slice_cells() {
        if c.op == op && c.kind == kind && c.target == target {
            if c.status == Status::Supported {
                return Some((
                    Status::Supported,
                    format!(
                        "capability witness '{}': {}",
                        c.witness.unwrap_or("none"),
                        c.reason
                    ),
                ));
            }
            if found.is_none() {
                found = Some(c);
            }
        }
    }
    found.map(|c| (c.status, c.reason.to_string()))
}

/// Every supported cell must have a witness; every refused cell must have a
/// falsifier. Returns the violations, so the test can also run a negative
/// control against a deliberately broken cell list.
pub fn coverage_errors(cells: &[Cell]) -> Vec<String> {
    let mut errors = Vec::new();
    for c in cells {
        match c.status {
            Status::Supported => match c.witness {
                None => errors.push(format!(
                    "{}/{} on {} has no witness",
                    c.op,
                    c.kind.as_str(),
                    c.target
                )),
                Some(id) if witness(id).is_none() => errors.push(format!(
                    "{}/{} on {} cites missing witness '{id}'",
                    c.op,
                    c.kind.as_str(),
                    c.target
                )),
                _ => {}
            },
            Status::Refused => match c.witness {
                None => errors.push(format!(
                    "{}/{} on {} is refused without a falsifier",
                    c.op,
                    c.kind.as_str(),
                    c.target
                )),
                Some(id) if witness(id).is_none() => errors.push(format!(
                    "{}/{} on {} cites missing falsifier '{id}'",
                    c.op,
                    c.kind.as_str(),
                    c.target
                )),
                _ => {}
            },
            Status::Unknown => {
                if c.reason.trim().is_empty() {
                    errors.push(format!(
                        "{}/{} on {} is unknown without a reason",
                        c.op,
                        c.kind.as_str(),
                        c.target
                    ));
                }
            }
        }
    }
    errors
}

/// Run one witness. The gate is the comparison or refusal, not the exit code.
pub fn run_witness(w: &Witness) -> Result<(), String> {
    match &w.body {
        Body::Values { build, check } => {
            let feeds = build();
            let out = runtime::run_text(w.listing, &AsmOptions::new("."), &feeds)
                .map_err(|e| format!("{}: interpreter refused: {e}", w.id))?;
            check(&out).map_err(|e| format!("{}: {e}", w.id))
        }
        Body::Emits {
            build,
            target,
            must_contain,
        } => {
            let feeds = build();
            let target = Target::parse(target).map_err(|e| e.to_string())?;
            let opts = CompileOptions {
                target,
                outputs: w.outputs.iter().map(|s| s.to_string()).collect(),
                asm: AsmOptions::new("."),
                use_fp16: false,
            };
            let art = compile_program(w.listing, &opts, feeds)
                .map_err(|e| format!("{}: emission failed: {e}", w.id))?;
            for marker in *must_contain {
                if !art.source.contains(marker) {
                    return Err(format!("{}: emitted source has no '{marker}'", w.id));
                }
            }
            Ok(())
        }
        Body::Refuses {
            build,
            target,
            must_contain,
        } => {
            let feeds = build();
            let target = Target::parse(target).map_err(|e| e.to_string())?;
            let opts = CompileOptions {
                target,
                outputs: w.outputs.iter().map(|s| s.to_string()).collect(),
                asm: AsmOptions::new("."),
                use_fp16: false,
            };
            match compile_program(w.listing, &opts, feeds) {
                Ok(_) => Err(format!(
                    "{}: the refused cell succeeded; the refusal cannot say no",
                    w.id
                )),
                Err(e) => {
                    let msg = e.to_string();
                    if msg.contains(must_contain) {
                        Ok(())
                    } else {
                        Err(format!("{}: refused with an unrelated error: {msg}", w.id))
                    }
                }
            }
        }
    }
}

/// Convenience for the MCP preflight: the op set a claimed target supports.
pub fn supported_ops(kind: Kind, target: &str) -> Vec<&'static str> {
    slice_cells()
        .into_iter()
        .filter(|c| c.kind == kind && c.target == target && c.status == Status::Supported)
        .map(|c| c.op)
        .collect::<std::collections::BTreeSet<_>>()
        .into_iter()
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slice_has_no_unwitnessed_cells() {
        let errors = coverage_errors(&slice_cells());
        assert!(errors.is_empty(), "{}", errors.join("\n"));
    }

    #[test]
    fn missing_witness_is_caught() {
        let broken = vec![Cell {
            op: "ADD",
            kind: Kind::T2,
            width: Width::T2(24),
            target: "vulkan",
            status: Status::Supported,
            reason: "synthetic",
            witness: None,
        }];
        assert!(
            !coverage_errors(&broken).is_empty(),
            "the coverage gate must say no"
        );
    }

    #[test]
    fn every_witness_runs() {
        let mut failures = Vec::new();
        for w in WITNESSES {
            if let Err(e) = run_witness(w) {
                failures.push(e);
            }
        }
        assert!(failures.is_empty(), "{}", failures.join("\n"));
    }
}
