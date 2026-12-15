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
use crate::codegen::{build, compile_program, CompileOptions, Target};
use crate::payload::Feeds;
use crate::runtime;
use crate::t2;
use crate::value::Value;
use crate::Triple;
use ndarray::{ArrayD, IxDyn};
use std::path::Path;
use std::process::Command;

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
    /// Emit, build and run the target, then compare the emitted bytes with the
    /// interpreter for the same listing. Used for the non-FPU T2 lane, where a
    /// compile-only witness would miss an emitter regression.
    EmitsParity {
        build: fn() -> Feeds,
        target: &'static str,
        m_bits: i64,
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
        Value::Shape(..) => Err("stream is shape-only".into()),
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
fn t2_binary_build() -> Feeds {
    feed_t2(&[("A", &[2, 3], &A), ("B", &[2, 3], &B)])
}
fn t2_matmul_build() -> Feeds {
    feed_t2(&[("A", &[2, 3], &MM_A), ("B", &[3, 2], &MM_B)])
}
const RMS_W: [f64; 3] = [1.0, 0.5, 2.0];
fn t2_rmsnorm_build() -> Feeds {
    feed_t2(&[("X", &[2, 3], &A), ("W", &[3], &RMS_W)])
}
fn t2_bmm_build() -> Feeds {
    let mut a = Vec::new();
    let mut b = Vec::new();
    for _ in 0..2 {
        a.extend_from_slice(&MM_A);
        b.extend_from_slice(&MM_B);
    }
    feed_t2(&[("A", &[2, 2, 3], &a), ("B", &[2, 3, 2], &b)])
}
const ROT_X: [f64; 8] = [1.0, 0.0, 0.0, 1.0, 0.5, -0.5, 1.0, 2.0];
fn t2_rotary_build() -> Feeds {
    let mut f = feed_t2(&[("X", &[2, 4], &ROT_X)]);
    f.insert(
        "POS".into(),
        Value::I64(ArrayD::from_shape_vec(IxDyn(&[2]), vec![0i64, 1]).unwrap()),
    );
    f
}
fn t2_argmax_build() -> Feeds {
    feed_t2(&[("X", &[2, 3], &A)])
}
fn matmul_build() -> Feeds {
    feed_f(&[("A", &[2, 3], &MM_A), ("B", &[3, 2], &MM_B)])
}
fn add_bias_build() -> Feeds {
    feed_f(&[
        ("A", &[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
        ("B", &[1, 3], &[10.0, 20.0, 30.0]),
    ])
}
fn kv_store_build() -> Feeds {
    feed_f(&[
        ("C", &[4, 2], &[0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0]),
        ("R", &[2, 2], &[9.0, 8.0, 7.0, 6.0]),
    ])
}
fn qwen_layer_build() -> Feeds {
    let mut f = Feeds::new();
    let ff = |shape: &[usize]| Value::Shape(crate::value::Kind::F, shape.to_vec());
    let ii = |shape: &[usize]| Value::Shape(crate::value::Kind::I, shape.to_vec());
    f.insert("X".into(), ff(&[1, 3584]));
    f.insert("LN1".into(), ff(&[3584]));
    f.insert("LN2".into(), ff(&[3584]));
    f.insert("WQKV".into(), ff(&[3584, 4608]));
    f.insert("BQKV".into(), ff(&[1, 4608]));
    f.insert("WO".into(), ff(&[3584, 3584]));
    f.insert("WGU".into(), ff(&[3584, 37888]));
    f.insert("WDOWN".into(), ff(&[18944, 3584]));
    f.insert("KC".into(), ff(&[4096, 512]));
    f.insert("VC".into(), ff(&[4096, 512]));
    f.insert("POS".into(), ii(&[1]));
    f.insert("LEN".into(), ii(&[1]));
    f
}

fn kv_append_build() -> Feeds {
    let mut f = feed_f(&[
        ("C", &[4, 2], &[0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0]),
        ("R", &[1, 2], &[9.0, 8.0]),
    ]);
    f.insert(
        "L".into(),
        Value::I64(ArrayD::from_shape_vec(IxDyn(&[1]), vec![2i64]).unwrap()),
    );
    f
}
fn qwen_attn_kv_build() -> Feeds {
    let mut f = feed_f(&[
        ("Q", &[1, 4], &[1.0, 0.0, 0.5, 0.5]),
        ("KN", &[1, 2], &[1.0, 0.0]),
        ("VN", &[1, 2], &[0.5, 0.25]),
        ("KC", &[3, 2], &[1.0, 0.0, 0.0, 1.0, 0.5, 0.5]),
        ("VC", &[3, 2], &[0.5, 0.25, 0.75, 0.125, 0.25, 0.75]),
    ]);
    f.insert(
        "LEN".into(),
        Value::I64(ArrayD::from_shape_vec(IxDyn(&[1]), vec![2i64]).unwrap()),
    );
    f
}
fn qwen_attn_build() -> Feeds {
    feed_f(&[
        ("Q", &[2, 4], &[1.0, 0.0, 0.5, 0.5, 0.0, 1.0, 1.0, 0.0]),
        ("K", &[2, 2], &[1.0, 0.0, 0.0, 1.0]),
        ("V", &[2, 2], &[0.5, 0.25, 0.75, 0.125]),
        ("M", &[2, 2], &[0.0, -60.0, 0.0, 0.0]),
    ])
}
fn f_rope_build() -> Feeds {
    let mut f = feed_f(&[("X", &[2, 4], &ROT_X)]);
    f.insert(
        "POS".into(),
        Value::I64(ArrayD::from_shape_vec(IxDyn(&[2]), vec![0i64, 1]).unwrap()),
    );
    f
}
fn f_matmul_t_build() -> Feeds {
    let b = [
        7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0,
    ];
    feed_f(&[("A", &[2, 3], &MM_A), ("B", &[4, 3], &b)])
}
fn f_rmsnorm_build() -> Feeds {
    feed_f(&[("X", &[2, 3], &A), ("W", &[3], &RMS_W)])
}
fn f_rotary_build() -> Feeds {
    let mut f = feed_f(&[("X", &[2, 4], &ROT_X)]);
    f.insert(
        "POS".into(),
        Value::I64(ArrayD::from_shape_vec(IxDyn(&[2]), vec![0i64, 1]).unwrap()),
    );
    f
}
fn f_slice_build() -> Feeds {
    feed_f(&[("A", &[2, 3], &A)])
}
fn f_transpose_build() -> Feeds {
    feed_f(&[("A", &[2, 3], &A)])
}
fn f_concat_build() -> Feeds {
    feed_f(&[
        ("A", &[2, 2], &[1.0, 2.0, 3.0, 4.0]),
        ("B", &[2, 2], &[5.0, 6.0, 7.0, 8.0]),
    ])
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

fn check_rmsnorm(f: &Feeds) -> Result<(), String> {
    let mut want = Vec::with_capacity(6);
    for r in 0..2 {
        let row = &A[r * 3..(r + 1) * 3];
        let ms: f64 = row.iter().map(|v| v * v).sum::<f64>() / 3.0 + 1e-6;
        let rs = 1.0 / ms.sqrt();
        for j in 0..3 {
            want.push(row[j] * rs * RMS_W[j]);
        }
    }
    check_one(f, "O", &want, 5e-3)
}

fn check_bmm(f: &Feeds) -> Result<(), String> {
    let mut want = Vec::with_capacity(8);
    for _ in 0..2 {
        for i in 0..2 {
            for j in 0..2 {
                let mut s = 0.0;
                for k in 0..3 {
                    s += MM_A[i * 3 + k] * MM_B[k * 2 + j];
                }
                want.push(s);
            }
        }
    }
    check_one(f, "O", &want, 1e-5)
}

fn check_rotary(f: &Feeds) -> Result<(), String> {
    let base = 10000.0f64;
    let pos = [0i64, 1];
    let mut want = Vec::with_capacity(8);
    for r in 0..2 {
        for j in 0..2 {
            let ang = pos[r] as f64 * base.powf(-2.0 * j as f64 / 4.0);
            let (c, s) = (ang.cos(), ang.sin());
            let x0 = ROT_X[r * 4 + 2 * j];
            let x1 = ROT_X[r * 4 + 2 * j + 1];
            want.push(x0 * c - x1 * s);
            want.push(x0 * s + x1 * c);
        }
    }
    // Cos/sin are T-encoded (m=0), so the ideal-float comparison is bounded by
    // one lattice rung (~0.094%) on the table, not by the T2 mantissa.
    check_one(f, "O", &want, 1e-2)
}

fn check_argmax(f: &Feeds) -> Result<(), String> {
    // A = [0.5,-1.25,2.0, -0.75,3.5,0.125]: row maxima at col 2 and col 1.
    check_i64(f, "O", &[2, 1])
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
fn gather_build() -> Feeds {
    let mut f = feed_f(&[("A", &[2, 3], &A)]);
    f.insert(
        "I".into(),
        Value::I64(ndarray::ArrayD::from_shape_vec(IxDyn(&[2]), vec![0i64, 1]).unwrap()),
    );
    f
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
const L_F_SQUARE: &str = "IN A AS F:HW\nO = SQUARE(A)\n";
const L_F_GT: &str = "IN A AS F:HW\nIN B AS F:HW\nO = GT(A, B)\n";
const L_F_GATHER: &str = "IN A AS F:HW\nIN I AS I:H\nO = GATHER(A, I)\n";

const L_T2_ADD: &str = "CONFIG t2 24\nCONFIG bridge_f 24\nIN A\nIN B\nO = ADD(A, B)\n";
const L_T2_SUB: &str = "CONFIG t2 24\nCONFIG bridge_f 24\nIN A\nIN B\nO = SUB(A, B)\n";
const L_T2_MUL: &str = "CONFIG t2 24\nIN A\nIN B\nO = MUL(A, B)\n";
const L_T2_SQUARE: &str = "CONFIG t2 24\nIN A\nO = SQUARE(A)\n";
const L_T2_SILU: &str = "CONFIG t2 24\nIN A\nO = SILU(A)\n";
const L_T2_MATMUL: &str = "CONFIG t2 24\nCONFIG bridge_f 24\nIN A\nIN B\nO = MATMUL(A, B)\n";
const L_T2_RMSNORM: &str =
    "CONFIG t2 24\nCONFIG bridge_f 24\nCONFIG eps_ln 1e-6\nIN X\nIN W\nO = RMSNORM(X, W)\n";
const L_T2_BMM: &str = "CONFIG t2 24\nCONFIG bridge_f 24\nIN A\nIN B\nO = BATCH_MATMUL(A, B)\n";
const L_T2_ROTARY: &str =
    "CONFIG t2 24\nCONFIG bridge_f 24\nCONFIG rope_base 10000\nIN X\nIN POS\nO = ROTARY(X, POS)\n";
const L_T2_ARGMAX: &str = "CONFIG t2 24\nCONFIG bridge_f 24\nIN X\nO = ARGMAX(X, 1)\n";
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
const L_ADD_BIAS: &str =
    "CONFIG accept f32\nIN A AS F:[2,3]\nIN B AS F:[1,3]\nO = ADD_BIAS(A, B)\n";
const L_KV_STORE: &str =
    "CONFIG accept f32\nIN C AS F:[4,2]\nIN R AS F:[2,2]\nO = KV_STORE(C, R, 1)\n";
const L_QWEN_LAYER: &str = "CONFIG accept f32\n\
     CONFIG half_inputs WQKV,WO,WGU,WDOWN\n\
     CONFIG eps_rms 1e-6\n\
     CONFIG rope_base 1000000\n\
     IN X AS F:[1,3584]\nIN LN1 AS F:[3584]\nIN LN2 AS F:[3584]\n\
     IN WQKV AS F:[3584,4608]\nIN BQKV AS F:[1,4608]\n\
     IN WO AS F:[3584,3584]\nIN WGU AS F:[3584,37888]\n\
     IN WDOWN AS F:[18944,3584]\nIN KC AS F:[4096,512]\n\
     IN VC AS F:[4096,512]\nIN POS AS I:[1]\nIN LEN AS I:[1]\n\
     O = QWEN_LAYER(X, LN1, LN2, WQKV, BQKV, WO, WGU, WDOWN, KC, VC, POS, LEN)\n";
const L_KV_APPEND: &str =
    "CONFIG accept f32\nIN C AS F:[4,2]\nIN R AS F:[1,2]\nIN L AS I:[1]\nO = KV_APPEND(C, R, L)\n";
const L_QWEN_ATTN_KV: &str =
    "CONFIG accept f32\nIN Q AS F:[1,4]\nIN KN AS F:[1,2]\nIN VN AS F:[1,2]\nIN KC AS F:[3,2]\nIN VC AS F:[3,2]\nIN LEN AS I:[1]\nO = QWEN_ATTN_KV(Q, KN, VN, KC, VC, LEN, 2, 1, 2)\n";
const L_QWEN_ATTN: &str =
    "CONFIG accept f32\nIN Q AS F:[2,4]\nIN K AS F:[2,2]\nIN V AS F:[2,2]\nIN M AS F:[2,2]\nO = QWEN_ATTN(Q, K, V, M, 2, 1, 2, 2)\n";
const L_F32_ROPE: &str =
    "CONFIG accept f32\nCONFIG rope_base 10000\nIN X AS F:[2,4]\nIN POS AS I:[2]\nO = ROPE(X, POS, 2, 2)\n";
const L_F32_MATMUL_T: &str =
    "CONFIG accept f32\nIN A AS F:[2,3]\nIN B AS F:[4,3]\nO = MATMUL_T(A, B)\n";
const L_F32_RMSNORM: &str =
    "CONFIG accept f32\nCONFIG eps_rms 1e-6\nIN X AS F:[2,3]\nIN W AS F:[3]\nO = RMSNORM(X, W)\n";
const L_F32_ROTARY: &str =
    "CONFIG accept f32\nCONFIG rope_base 10000\nIN X AS F:[2,4]\nIN POS AS I:[2]\nO = ROTARY(X, POS)\n";
const L_F32_SILU: &str = "CONFIG accept f32\nIN A AS F:[2,3]\nO = SILU(A)\n";
const L_F32_SLICE: &str = "CONFIG accept f32\nIN A AS F:[2,3]\nO = SLICE(A, 1, 0, 2)\n";
const L_F32_TRANSPOSE: &str = "CONFIG accept f32\nIN A AS F:[2,3]\nO = TRANSPOSE(A)\n";
const L_F32_CONCAT: &str =
    "CONFIG accept f32\nIN A AS F:[2,2]\nIN B AS F:[2,2]\nO = CONCAT(A, B, 1)\n";
const L_MATMUL_F16: &str =
    "CONFIG accept f32\nCONFIG half_inputs B\nIN A AS F:HW\nIN B AS F:WK\nO = MATMUL_F16(A, B)\n";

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
        id: "t2_rmsnorm",
        listing: L_T2_RMSNORM,
        outputs: &["O"],
        body: Body::Values {
            build: t2_rmsnorm_build,
            check: check_rmsnorm,
        },
    },
    Witness {
        id: "t2_bmm",
        listing: L_T2_BMM,
        outputs: &["O"],
        body: Body::Values {
            build: t2_bmm_build,
            check: check_bmm,
        },
    },
    Witness {
        id: "t2_rotary",
        listing: L_T2_ROTARY,
        outputs: &["O"],
        body: Body::Values {
            build: t2_rotary_build,
            check: check_rotary,
        },
    },
    Witness {
        id: "t2_argmax",
        listing: L_T2_ARGMAX,
        outputs: &["O"],
        body: Body::Values {
            build: t2_argmax_build,
            check: check_argmax,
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
    // Target-specific T2 witnesses. The interpreter witness above is not a
    // witness for the non-FPU emitter; these build and run it and compare bytes.
    Witness {
        id: "t2_nonfpu_add",
        listing: L_T2_ADD,
        outputs: &["O"],
        body: Body::EmitsParity {
            build: t2_binary_build,
            target: "nonfpu",
            m_bits: 24,
        },
    },
    Witness {
        id: "t2_nonfpu_sub",
        listing: L_T2_SUB,
        outputs: &["O"],
        body: Body::EmitsParity {
            build: t2_binary_build,
            target: "nonfpu",
            m_bits: 24,
        },
    },
    Witness {
        id: "t2_nonfpu_mul",
        listing: L_T2_MUL,
        outputs: &["O"],
        body: Body::EmitsParity {
            build: t2_binary_build,
            target: "nonfpu",
            m_bits: 24,
        },
    },
    Witness {
        id: "t2_nonfpu_square",
        listing: L_T2_SQUARE,
        outputs: &["O"],
        body: Body::EmitsParity {
            build: t2_unary_build,
            target: "nonfpu",
            m_bits: 24,
        },
    },
    Witness {
        id: "t2_nonfpu_matmul",
        listing: L_T2_MATMUL,
        outputs: &["O"],
        body: Body::EmitsParity {
            build: t2_matmul_build,
            target: "nonfpu",
            m_bits: 24,
        },
    },
    Witness {
        id: "t2_nonfpu_rmsnorm",
        listing: L_T2_RMSNORM,
        outputs: &["O"],
        body: Body::EmitsParity {
            build: t2_rmsnorm_build,
            target: "nonfpu",
            m_bits: 24,
        },
    },
    Witness {
        id: "t2_nonfpu_bmm",
        listing: L_T2_BMM,
        outputs: &["O"],
        body: Body::EmitsParity {
            build: t2_bmm_build,
            target: "nonfpu",
            m_bits: 24,
        },
    },
    Witness {
        id: "t2_nonfpu_rotary",
        listing: L_T2_ROTARY,
        outputs: &["O"],
        body: Body::EmitsParity {
            build: t2_rotary_build,
            target: "nonfpu",
            m_bits: 24,
        },
    },
    Witness {
        id: "t2_nonfpu_argmax",
        listing: L_T2_ARGMAX,
        outputs: &["O"],
        body: Body::EmitsParity {
            build: t2_argmax_build,
            target: "nonfpu",
            m_bits: 24,
        },
    },
    Witness {
        id: "t2_nonfpu_gt",
        listing: L_T2_GT,
        outputs: &["O"],
        body: Body::EmitsParity {
            build: t2_sel_build,
            target: "nonfpu",
            m_bits: 24,
        },
    },
    Witness {
        id: "t2_nonfpu_select",
        listing: L_T2_SELECT,
        outputs: &["O"],
        body: Body::EmitsParity {
            build: t2_sel_build,
            target: "nonfpu",
            m_bits: 24,
        },
    },
    Witness {
        id: "t2_nonfpu_const",
        listing: L_T2_CONST,
        outputs: &["O"],
        body: Body::EmitsParity {
            build: t2_unary_build,
            target: "nonfpu",
            m_bits: 24,
        },
    },
    Witness {
        id: "t2_nonfpu_idx",
        listing: L_T2_IDX,
        outputs: &["O"],
        body: Body::EmitsParity {
            build: t2idx_build,
            target: "nonfpu",
            m_bits: 24,
        },
    },
    // Vulkan T2: the source is compiled locally (glslc); execution is the
    // external parity law. The witness still exercises the Vulkan lowering, so
    // a missing/refused lowering fails locally.
    Witness {
        id: "t2_vulkan_mul",
        listing: L_T2_MUL,
        outputs: &["O"],
        body: Body::Emits {
            build: t2_binary_build,
            target: "vulkan",
            must_contain: &["N_SHADER"],
        },
    },
    Witness {
        id: "t2_vulkan_square",
        listing: L_T2_SQUARE,
        outputs: &["O"],
        body: Body::Emits {
            build: t2_unary_build,
            target: "vulkan",
            must_contain: &["N_SHADER"],
        },
    },
    Witness {
        id: "t2_vulkan_silu",
        listing: L_T2_SILU,
        outputs: &["O"],
        body: Body::Emits {
            build: t2_unary_build,
            target: "vulkan",
            must_contain: &["N_SHADER"],
        },
    },
    Witness {
        id: "t2_vulkan_add",
        listing: L_T2_ADD,
        outputs: &["O"],
        body: Body::Emits {
            build: t2_binary_build,
            target: "vulkan",
            must_contain: &["N_SHADER"],
        },
    },
    Witness {
        id: "t2_vulkan_sub",
        listing: L_T2_SUB,
        outputs: &["O"],
        body: Body::Emits {
            build: t2_binary_build,
            target: "vulkan",
            must_contain: &["N_SHADER"],
        },
    },
    Witness {
        id: "t2_vulkan_matmul",
        listing: L_T2_MATMUL,
        outputs: &["O"],
        body: Body::Emits {
            build: t2_matmul_build,
            target: "vulkan",
            must_contain: &["N_SHADER"],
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
        id: "e_gather_c_f64",
        listing: L_F_GATHER,
        outputs: &["O"],
        body: Body::Emits {
            build: gather_build,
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
        id: "e_add_bias_cuda_f32",
        listing: L_ADD_BIAS,
        outputs: &["O"],
        body: Body::Emits {
            build: add_bias_build,
            target: "cuda",
            must_contain: &["float", "k_add_bias"],
        },
    },
    Witness {
        id: "e_kv_store_cuda_f32",
        listing: L_KV_STORE,
        outputs: &["O"],
        body: Body::Emits {
            build: kv_store_build,
            target: "cuda",
            must_contain: &["float", "k_kv_store"],
        },
    },
    Witness {
        id: "e_qwen_layer_hip_f32",
        listing: L_QWEN_LAYER,
        outputs: &["O"],
        body: Body::Emits {
            build: qwen_layer_build,
            target: "hip",
            must_contain: &["float", "k_qwen_layer", "hipLaunchCooperativeKernel"],
        },
    },
    Witness {
        id: "e_kv_append_cuda_f32",
        listing: L_KV_APPEND,
        outputs: &["O"],
        body: Body::Emits {
            build: kv_append_build,
            target: "cuda",
            must_contain: &["float", "k_kv_append"],
        },
    },
    Witness {
        id: "e_qwen_attn_kv_cuda_f32",
        listing: L_QWEN_ATTN_KV,
        outputs: &["O"],
        body: Body::Emits {
            build: qwen_attn_kv_build,
            target: "cuda",
            must_contain: &["float", "k_qwen_attn_kv"],
        },
    },
    Witness {
        id: "e_qwen_attn_cuda_f32",
        listing: L_QWEN_ATTN,
        outputs: &["O"],
        body: Body::Emits {
            build: qwen_attn_build,
            target: "cuda",
            must_contain: &["float", "k_qwen_attn"],
        },
    },
    Witness {
        id: "e_rope_cuda_f32",
        listing: L_F32_ROPE,
        outputs: &["O"],
        body: Body::Emits {
            build: f_rope_build,
            target: "cuda",
            must_contain: &["float", "k_rope"],
        },
    },
    Witness {
        id: "e_matmul_t_cuda_f32",
        listing: L_F32_MATMUL_T,
        outputs: &["O"],
        body: Body::Emits {
            build: f_matmul_t_build,
            target: "cuda",
            must_contain: &["float", "k_matmul_t"],
        },
    },
    Witness {
        id: "e_add_cuda_f32",
        listing: L_ADD,
        outputs: &["O"],
        body: Body::Emits {
            build: binary_build,
            target: "cuda",
            must_contain: &["float", "k_add"],
        },
    },
    Witness {
        id: "e_sub_cuda_f32",
        listing: L_SUB,
        outputs: &["O"],
        body: Body::Emits {
            build: binary_build,
            target: "cuda",
            must_contain: &["float", "k_sub"],
        },
    },
    Witness {
        id: "e_mul_cuda_f32",
        listing: L_MUL,
        outputs: &["O"],
        body: Body::Emits {
            build: binary_build,
            target: "cuda",
            must_contain: &["float", "k_mul"],
        },
    },
    Witness {
        id: "e_softmax_cuda_f32",
        listing: L_SOFTMAX,
        outputs: &["O"],
        body: Body::Emits {
            build: unary_build,
            target: "cuda",
            must_contain: &["float", "k_softmax"],
        },
    },
    Witness {
        id: "e_rmsnorm_cuda_f32",
        listing: L_F32_RMSNORM,
        outputs: &["O"],
        body: Body::Emits {
            build: f_rmsnorm_build,
            target: "cuda",
            must_contain: &["float", "k_rmsnorm"],
        },
    },
    Witness {
        id: "e_rotary_cuda_f32",
        listing: L_F32_ROTARY,
        outputs: &["O"],
        body: Body::Emits {
            build: f_rotary_build,
            target: "cuda",
            must_contain: &["float", "k_rotary"],
        },
    },
    Witness {
        id: "e_silu_cuda_f32",
        listing: L_F32_SILU,
        outputs: &["O"],
        body: Body::Emits {
            build: unary_build,
            target: "cuda",
            must_contain: &["float", "k_silu"],
        },
    },
    Witness {
        id: "e_slice_cuda_f32",
        listing: L_F32_SLICE,
        outputs: &["O"],
        body: Body::Emits {
            build: f_slice_build,
            target: "cuda",
            must_contain: &["float", "k_slice1"],
        },
    },
    Witness {
        id: "e_transpose_cuda_f32",
        listing: L_F32_TRANSPOSE,
        outputs: &["O"],
        body: Body::Emits {
            build: f_transpose_build,
            target: "cuda",
            must_contain: &["float", "k_transpose"],
        },
    },
    Witness {
        id: "e_concat_cuda_f32",
        listing: L_F32_CONCAT,
        outputs: &["O"],
        body: Body::Emits {
            build: f_concat_build,
            target: "cuda",
            must_contain: &["float", "k_concat"],
        },
    },
    Witness {
        id: "e_matmul_f16_cuda",
        listing: L_MATMUL_F16,
        outputs: &["O"],
        body: Body::Emits {
            build: matmul_build,
            target: "cuda",
            must_contain: &["float", "cublasGemmEx"],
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
        id: "r_square_c",
        listing: L_F_SQUARE,
        outputs: &["O"],
        body: Body::Refuses {
            build: unary_build,
            target: "c",
            must_contain: "SQUARE needs T",
        },
    },
    Witness {
        id: "r_square_rust",
        listing: L_F_SQUARE,
        outputs: &["O"],
        body: Body::Refuses {
            build: unary_build,
            target: "rust",
            must_contain: "SQUARE needs T",
        },
    },
    Witness {
        id: "r_square_vulkan",
        listing: L_F_SQUARE,
        outputs: &["O"],
        body: Body::Refuses {
            build: unary_build,
            target: "vulkan",
            must_contain: "SQUARE needs T",
        },
    },
    Witness {
        id: "r_gt_c",
        listing: L_F_GT,
        outputs: &["O"],
        body: Body::Refuses {
            build: binary_build,
            target: "c",
            must_contain: "GT needs same-shape T",
        },
    },
    Witness {
        id: "r_gt_rust",
        listing: L_F_GT,
        outputs: &["O"],
        body: Body::Refuses {
            build: binary_build,
            target: "rust",
            must_contain: "GT needs same-shape T",
        },
    },
    Witness {
        id: "r_gt_vulkan",
        listing: L_F_GT,
        outputs: &["O"],
        body: Body::Refuses {
            build: binary_build,
            target: "vulkan",
            must_contain: "GT needs same-shape T",
        },
    },
    Witness {
        id: "r_gather_rust",
        listing: L_F_GATHER,
        outputs: &["O"],
        body: Body::Refuses {
            build: gather_build,
            target: "rust",
            must_contain: "GATHER not yet",
        },
    },
    Witness {
        id: "r_conv_vulkan",
        listing: L_CONV,
        outputs: &["O"],
        body: Body::Refuses {
            build: conv_build,
            target: "vulkan",
            must_contain: "no lowering for CONV2D on F",
        },
    },
    Witness {
        id: "r_deconv_vulkan",
        listing: L_DECONV,
        outputs: &["O"],
        body: Body::Refuses {
            build: conv_build,
            target: "vulkan",
            must_contain: "no lowering for DECONV2D on F",
        },
    },
    Witness {
        id: "r_softmax_vulkan",
        listing: L_SOFTMAX,
        outputs: &["O"],
        body: Body::Refuses {
            build: unary_build,
            target: "vulkan",
            must_contain: "no lowering for SOFTMAX on F",
        },
    },
    Witness {
        id: "r_gelu_vulkan",
        listing: L_GELU,
        outputs: &["O"],
        body: Body::Refuses {
            build: unary_build,
            target: "vulkan",
            must_contain: "no lowering for GELU on F",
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
        ("MUL", "t2_vulkan_mul"),
        ("SQUARE", "t2_vulkan_square"),
        ("SILU", "t2_vulkan_silu"),
        ("ADD", "t2_vulkan_add"),
        ("SUB", "t2_vulkan_sub"),
        ("MATMUL", "t2_vulkan_matmul"),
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

    // T2 on the reference interpreter and the non-FPU emitter. The non-FPU
    // cells cite target-specific parity witnesses, not the interpreter witness.
    for (op, interp_id, nonfpu_id) in [
        ("ADD", "t2_add", "t2_nonfpu_add"),
        ("SUB", "t2_sub", "t2_nonfpu_sub"),
        ("MUL", "t2_mul", "t2_nonfpu_mul"),
        ("SQUARE", "t2_square", "t2_nonfpu_square"),
        ("MATMUL", "t2_matmul", "t2_nonfpu_matmul"),
        ("RMSNORM", "t2_rmsnorm", "t2_nonfpu_rmsnorm"),
        ("BATCH_MATMUL", "t2_bmm", "t2_nonfpu_bmm"),
        ("ROTARY", "t2_rotary", "t2_nonfpu_rotary"),
        ("ARGMAX", "t2_argmax", "t2_nonfpu_argmax"),
        ("GT", "t2_gt", "t2_nonfpu_gt"),
        ("SELECT", "t2_select", "t2_nonfpu_select"),
        ("T2CONST", "t2_const", "t2_nonfpu_const"),
        ("T2IDX", "t2_idx", "t2_nonfpu_idx"),
    ] {
        for (target, id) in [("interpreter", interp_id), ("nonfpu", nonfpu_id)] {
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
        "ADD_BIAS",
        Kind::F,
        Width::F32,
        "cuda",
        Status::Supported,
        "CUDA f32 row-bias add",
        Some("e_add_bias_cuda_f32"),
    );
    push(
        "KV_STORE",
        Kind::F,
        Width::F32,
        "cuda",
        Status::Supported,
        "CUDA f32 block KV cache store",
        Some("e_kv_store_cuda_f32"),
    );
    push(
        "QWEN_LAYER",
        Kind::F,
        Width::F32,
        "hip",
        Status::Supported,
        "HIP cooperative decoder layer",
        Some("e_qwen_layer_hip_f32"),
    );
    push(
        "KV_APPEND",
        Kind::F,
        Width::F32,
        "cuda",
        Status::Supported,
        "CUDA f32 in-place KV cache append",
        Some("e_kv_append_cuda_f32"),
    );
    push(
        "QWEN_ATTN_KV",
        Kind::F,
        Width::F32,
        "cuda",
        Status::Supported,
        "CUDA f32 fused Qwen2 KV attention",
        Some("e_qwen_attn_kv_cuda_f32"),
    );
    push(
        "QWEN_ATTN",
        Kind::F,
        Width::F32,
        "cuda",
        Status::Supported,
        "CUDA f32 fused Qwen2 GQA attention",
        Some("e_qwen_attn_cuda_f32"),
    );
    push(
        "ROPE",
        Kind::F,
        Width::F32,
        "cuda",
        Status::Supported,
        "CUDA f32 head-aware RoPE",
        Some("e_rope_cuda_f32"),
    );
    push(
        "MATMUL_T",
        Kind::F,
        Width::F32,
        "cuda",
        Status::Supported,
        "CUDA f32 transposed-B GEMM",
        Some("e_matmul_t_cuda_f32"),
    );
    for (op, id) in [
        ("ADD", "e_add_cuda_f32"),
        ("SUB", "e_sub_cuda_f32"),
        ("MUL", "e_mul_cuda_f32"),
        ("SOFTMAX", "e_softmax_cuda_f32"),
        ("RMSNORM", "e_rmsnorm_cuda_f32"),
        ("ROTARY", "e_rotary_cuda_f32"),
        ("SILU", "e_silu_cuda_f32"),
        ("SLICE", "e_slice_cuda_f32"),
        ("TRANSPOSE", "e_transpose_cuda_f32"),
        ("CONCAT", "e_concat_cuda_f32"),
    ] {
        push(
            op,
            Kind::F,
            Width::F32,
            "cuda",
            Status::Supported,
            "CUDA f32 lowering exists",
            Some(id),
        );
    }
    push(
        "MATMUL_F16",
        Kind::F,
        Width::F32,
        "cuda",
        Status::Supported,
        "CUDA f16-weight GEMM with f32 accumulate",
        Some("e_matmul_f16_cuda"),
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
    // Emitters that refuse an op must be Refused in the descriptor, not left to
    // the old fallback. These are the drift cases named by the review.
    for (op, target, id) in [
        ("SQUARE", "c", "r_square_c"),
        ("SQUARE", "rust", "r_square_rust"),
        ("SQUARE", "vulkan", "r_square_vulkan"),
        ("GT", "c", "r_gt_c"),
        ("GT", "rust", "r_gt_rust"),
        ("GT", "vulkan", "r_gt_vulkan"),
        ("GATHER", "rust", "r_gather_rust"),
        ("CONV2D", "vulkan", "r_conv_vulkan"),
        ("DECONV2D", "vulkan", "r_deconv_vulkan"),
        ("SOFTMAX", "vulkan", "r_softmax_vulkan"),
        ("GELU", "vulkan", "r_gelu_vulkan"),
    ] {
        push(
            op,
            Kind::F,
            Width::F64,
            target,
            Status::Refused,
            "the emitter refuses this op on F",
            Some(id),
        );
    }
    push(
        "GATHER",
        Kind::F,
        Width::F64,
        "c",
        Status::Supported,
        "portable C double gather",
        Some("e_gather_c_f64"),
    );
    // CUDA/HIP execution of these ops is not locally witnessed. They are
    // Unknown (a non-claim), not supported.
    for op in ["CONV2D", "DECONV2D", "SOFTMAX", "GELU"] {
        for target in ["cuda", "hip"] {
            push(
                op,
                Kind::F,
                Width::F32,
                target,
                Status::Unknown,
                "device execution and lowering are not locally witnessed in this slice",
                None,
            );
        }
    }
    cells
}

/// Width-aware descriptor answer. The width is part of the key: an F64 cell
/// does not answer an F32 request, and a T2 cell names its mantissa width.
pub fn descriptor_status_for(
    op: &str,
    kind: &str,
    width: Width,
    target: &str,
) -> Option<(Status, String)> {
    let op = op.trim().to_ascii_uppercase();
    let target = target.trim().to_ascii_lowercase();
    let kind = Kind::parse(kind)?;
    slice_cells()
        .into_iter()
        .find(|c| c.op == op && c.kind == kind && c.target == target && c.width == width)
        .map(|c| {
            let reason = if c.status == Status::Supported {
                format!(
                    "capability witness '{}': {}",
                    c.witness.unwrap_or("none"),
                    c.reason
                )
            } else {
                c.reason.to_string()
            };
            (c.status, reason)
        })
}

/// Width-agnostic descriptor answer. Kept for callers that do not know the
/// width; a width-aware caller must use [`descriptor_status_for`].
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

fn is_ident(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_'
}

/// True when the listing calls `op` as a mnemonic (the token is followed by
/// `(`). This is what stops a cell borrowing an unrelated witness.
pub fn listing_calls_op(listing: &str, op: &str) -> bool {
    let up = listing.to_ascii_uppercase();
    let want = op.to_ascii_uppercase();
    for (i, _) in up.match_indices(&want) {
        let before = up[..i].chars().next_back();
        if before.map(is_ident).unwrap_or(false) {
            continue;
        }
        if up[i + want.len()..].trim_start().starts_with('(') {
            return true;
        }
    }
    false
}

/// Static binding: a cell must cite a witness for its own op/kind/width/target,
/// and the witness body must match the cell status. Returns the reason it does
/// not.
pub fn binding_error(c: &Cell, w: &Witness) -> Option<String> {
    if !listing_calls_op(w.listing, c.op) {
        return Some(format!(
            "cell {}/{} on {} cites witness '{}' which does not call {}",
            c.op,
            c.kind.as_str(),
            c.target,
            w.id,
            c.op
        ));
    }
    let listing_t2 = w.listing.to_ascii_uppercase().contains("CONFIG T2");
    if c.kind == Kind::T2 && !listing_t2 {
        return Some(format!(
            "witness '{}' is an F listing, not a T2 listing",
            w.id
        ));
    }
    if c.kind != Kind::T2 && listing_t2 {
        return Some(format!(
            "witness '{}' is a T2 listing, not an F listing",
            w.id
        ));
    }
    match (c.status, &w.body) {
        (Status::Supported, Body::Refuses { .. }) => {
            Some(format!("supported cell cites refusal witness '{}'", w.id))
        }
        (Status::Refused, Body::Refuses { target, .. }) => {
            if *target != c.target {
                Some(format!(
                    "refusal witness '{}' targets '{}', not '{}'",
                    w.id, target, c.target
                ))
            } else {
                None
            }
        }
        (Status::Refused, _) => Some(format!(
            "refused cell must cite a Refuses witness, not '{}'",
            w.id
        )),
        (Status::Unknown, _) => Some(format!("unknown cell must not cite a witness ('{}')", w.id)),
        (Status::Supported, Body::Values { .. }) => {
            if c.target != "interpreter" {
                Some(format!(
                    "interpreter witness '{}' cannot witness target '{}'",
                    w.id, c.target
                ))
            } else {
                None
            }
        }
        (
            Status::Supported,
            Body::Emits {
                target,
                must_contain,
                ..
            },
        ) => {
            if *target != c.target {
                return Some(format!(
                    "emit witness '{}' targets '{}', not '{}'",
                    w.id, target, c.target
                ));
            }
            if c.kind == Kind::F {
                let want = match c.width {
                    Width::F32 => "f32",
                    Width::F64 => {
                        if *target == "c" {
                            "double"
                        } else {
                            "f64"
                        }
                    }
                    _ => return None,
                };
                let ok = must_contain
                    .iter()
                    .any(|m| m.contains(want) || (want == "f32" && m.contains("float")));
                if !ok {
                    return Some(format!(
                        "witness '{}' has no '{want}' width marker for the cell",
                        w.id
                    ));
                }
            }
            None
        }
        (Status::Supported, Body::EmitsParity { target, m_bits, .. }) => {
            if *target != c.target {
                return Some(format!(
                    "parity witness '{}' targets '{}', not '{}'",
                    w.id, target, c.target
                ));
            }
            match c.width {
                Width::T2(m) if m == *m_bits => None,
                Width::T2(m) => Some(format!(
                    "parity witness '{}' uses m_bits={m_bits}, cell declares {m}",
                    w.id
                )),
                _ => Some(format!("parity witness '{}' is T2-only", w.id)),
            }
        }
        _ => None,
    }
}

/// Every supported cell must have a bound witness; every refused cell must have
/// a bound falsifier. Returns the violations, so the test can also run a
/// negative control against a deliberately broken cell list.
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
                Some(id) => match witness(id) {
                    None => errors.push(format!(
                        "{}/{} on {} cites missing witness '{id}'",
                        c.op,
                        c.kind.as_str(),
                        c.target
                    )),
                    Some(w) => {
                        if let Some(e) = binding_error(c, w) {
                            errors.push(format!(
                                "{}/{} on {}: {e}",
                                c.op,
                                c.kind.as_str(),
                                c.target
                            ));
                        }
                    }
                },
            },
            Status::Refused => match c.witness {
                None => errors.push(format!(
                    "{}/{} on {} is refused without a falsifier",
                    c.op,
                    c.kind.as_str(),
                    c.target
                )),
                Some(id) => match witness(id) {
                    None => errors.push(format!(
                        "{}/{} on {} cites missing falsifier '{id}'",
                        c.op,
                        c.kind.as_str(),
                        c.target
                    )),
                    Some(w) => {
                        if let Some(e) = binding_error(c, w) {
                            errors.push(format!(
                                "{}/{} on {}: {e}",
                                c.op,
                                c.kind.as_str(),
                                c.target
                            ));
                        }
                    }
                },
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
                if c.witness.is_some() {
                    errors.push(format!(
                        "{}/{} on {} is unknown but cites a witness",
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

/// Run a cell: check the binding first, then run the witness. This is the only
/// entry point the tests use, so a borrowed or mistyped witness cannot pass.
pub fn run_cell(cell: &Cell) -> Result<(), String> {
    let id = cell.witness.ok_or_else(|| {
        format!(
            "{}/{} on {} has no witness",
            cell.op,
            cell.kind.as_str(),
            cell.target
        )
    })?;
    let w = witness(id).ok_or_else(|| format!("missing witness '{id}'"))?;
    if let Some(e) = binding_error(cell, w) {
        return Err(format!("binding: {e}"));
    }
    run_witness(w)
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
        Body::EmitsParity {
            build: build_feeds,
            target,
            m_bits,
        } => {
            let feeds = build_feeds();
            run_emits_parity(w, &feeds, target, *m_bits)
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

/// Emit, build and run a non-FPU T2 listing, then compare the output bytes with
/// the interpreter on the same payload. This is the target-specific T2 witness:
/// a nonfpu regression that the interpreter-only witness cannot see fails here.
fn run_emits_parity(
    w: &Witness,
    feeds: &Feeds,
    target_name: &str,
    m_bits: i64,
) -> Result<(), String> {
    let target = Target::parse(target_name).map_err(|e| e.to_string())?;
    if target != Target::NonFpu {
        return Err(format!(
            "{}: EmitsParity is implemented for nonfpu, not {target_name}",
            w.id
        ));
    }
    let reference = runtime::run_text(w.listing, &AsmOptions::new("."), feeds)
        .map_err(|e| format!("{}: interpreter refused: {e}", w.id))?;
    let opts = CompileOptions {
        target,
        outputs: w.outputs.iter().map(|s| s.to_string()).collect(),
        asm: AsmOptions::new("."),
        use_fp16: false,
    };
    let art = compile_program(w.listing, &opts, feeds.clone())
        .map_err(|e| format!("{}: emission failed: {e}", w.id))?;
    let dir = scratch_dir(w.id);
    let exe = build(&art.source, &dir, "witness", target)
        .map_err(|e| format!("{}: build failed: {e}", w.id))?;

    let mut argv: Vec<std::path::PathBuf> = Vec::new();
    for name in &art.source_inputs {
        let v = feeds
            .get(name)
            .ok_or_else(|| format!("{}: payload missing input '{name}'", w.id))?;
        argv.extend(write_planes(&dir, name, v)?);
    }
    let mut out_specs: Vec<(String, Vec<(String, Vec<u8>)>, Vec<std::path::PathBuf>)> = Vec::new();
    for name in w.outputs {
        let refv = reference
            .get(*name)
            .ok_or_else(|| format!("{}: no interpreter output '{name}'", w.id))?;
        let want = plain_bytes(refv)?;
        let paths: Vec<std::path::PathBuf> = want
            .iter()
            .map(|(suffix, _)| {
                if suffix.is_empty() {
                    dir.join(format!("{name}.bin"))
                } else {
                    dir.join(format!("{name}_{suffix}.bin"))
                }
            })
            .collect();
        argv.extend(paths.iter().cloned());
        out_specs.push(((*name).to_string(), want, paths));
    }
    let status = Command::new(&exe)
        .args(&argv)
        .status()
        .map_err(|e| format!("{}: run failed: {e}", w.id))?;
    if !status.success() {
        let _ = std::fs::remove_dir_all(&dir);
        return Err(format!(
            "{}: emitted {} program exited {:?}",
            w.id,
            target_name,
            status.code()
        ));
    }
    for (name, want, paths) in out_specs {
        for ((suffix, want_bytes), path) in want.iter().zip(paths.iter()) {
            let got = std::fs::read(path)
                .map_err(|e| format!("{}: read {}: {e}", w.id, path.display()))?;
            if &got != want_bytes {
                let _ = std::fs::remove_dir_all(&dir);
                return Err(format!(
                    "{}: {name}{} bytes differ from the interpreter ({} vs {} bytes)",
                    w.id,
                    if suffix.is_empty() {
                        String::new()
                    } else {
                        format!("[{suffix}]")
                    },
                    got.len(),
                    want_bytes.len()
                ));
            }
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
    let _ = m_bits;
    Ok(())
}

fn scratch_dir(tag: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "jotnar-witness-{}-{}-{}",
        std::process::id(),
        tag.replace(|c: char| !c.is_ascii_alphanumeric(), "_"),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn write_planes(dir: &Path, name: &str, v: &Value) -> Result<Vec<std::path::PathBuf>, String> {
    let mut out = Vec::new();
    for (suffix, bytes) in plain_bytes(v)? {
        let p = if suffix.is_empty() {
            dir.join(format!("{name}.bin"))
        } else {
            dir.join(format!("{name}_{suffix}.bin"))
        };
        std::fs::write(&p, &bytes).map_err(|e| format!("write {}: {e}", p.display()))?;
        out.push(p);
    }
    Ok(out)
}

/// The emitted nonfpu argv wire for one value: T2 is four planes in s,e,m,z
/// order; I64/Bool are 8-byte little-endian; U8 is one byte.
fn plain_bytes(v: &Value) -> Result<Vec<(String, Vec<u8>)>, String> {
    match v {
        Value::Triple(t) => {
            let m = t.m.as_ref().ok_or("T2 value has no mantissa plane")?;
            Ok(vec![
                ("s".into(), t.s.iter().map(|x| *x as u8).collect()),
                (
                    "e".into(),
                    t.e.iter().flat_map(|x| x.to_le_bytes()).collect(),
                ),
                ("m".into(), m.iter().flat_map(|x| x.to_le_bytes()).collect()),
                ("z".into(), t.z.iter().copied().collect()),
            ])
        }
        Value::I64(a) => Ok(vec![(
            String::new(),
            a.iter().flat_map(|x| x.to_le_bytes()).collect(),
        )]),
        Value::Bool(a) => Ok(vec![(
            String::new(),
            a.iter().flat_map(|x| (*x as i64).to_le_bytes()).collect(),
        )]),
        Value::U8(a) => Ok(vec![(String::new(), a.iter().copied().collect())]),
        other => Err(format!("unsupported parity output {other:?}")),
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
    fn every_witness_runs_on_its_cell() {
        let mut failures = Vec::new();
        for c in slice_cells() {
            if c.status == Status::Unknown {
                continue;
            }
            if let Err(e) = run_cell(&c) {
                failures.push(format!("{}/{} on {}: {e}", c.op, c.kind.as_str(), c.target));
            }
        }
        assert!(failures.is_empty(), "{}", failures.join("\n"));
    }

    fn find_cell(op: &str, target: &str) -> Cell {
        slice_cells()
            .into_iter()
            .find(|c| c.op == op && c.target == target && c.kind == Kind::F)
            .expect("cell")
    }

    #[test]
    fn borrowed_witness_is_rejected() {
        // MATMUL/Rust/F64 must not accept the ADD witness.
        let mut c = find_cell("MATMUL", "rust");
        c.witness = Some("e_add_rust_f64");
        let errors = coverage_errors(&[c.clone()]);
        assert!(
            errors.iter().any(|e| e.contains("does not call MATMUL")),
            "{errors:?}"
        );
        let err = run_cell(&c).unwrap_err();
        assert!(err.contains("does not call MATMUL"), "{err}");
    }

    #[test]
    fn supported_cell_citing_a_refusal_is_rejected() {
        let mut c = find_cell("MATMUL", "rust");
        c.witness = Some("r_nonfpu_matmul");
        let errors = coverage_errors(&[c.clone()]);
        assert!(
            errors.iter().any(|e| e.contains("refusal witness")),
            "{errors:?}"
        );
        assert!(run_cell(&c).is_err());
    }

    #[test]
    fn width_marker_is_bound_to_the_cell() {
        // An f64 cell cannot use the f32 emit witness.
        let mut c = find_cell("MATMUL", "rust");
        c.witness = Some("e_matmul_rust_f32");
        let errors = coverage_errors(&[c.clone()]);
        assert!(
            errors.iter().any(|e| e.contains("width marker")),
            "{errors:?}"
        );
    }
}
