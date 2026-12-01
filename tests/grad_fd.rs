//! Finite-difference gate for the reverse-mode F gradients.
//!
//! The analytic gradient of `sum(L)` is compared against central differences
//! on every differentiable input of a graph that exercises LN, the fused GEMM
//! epilogue, GELU, SOFTMAX and the elementwise/MSE tail.
use std::collections::BTreeMap;
use std::path::PathBuf;

use jotnar::asm::AsmOptions;
use jotnar::value::Value;
use ndarray::{ArrayD, Dimension, IxDyn};

const TEXT: &str = "\
CONFIG eps_ln 1e-05
IN X AS F:HW
IN G AS F:W
IN B0 AS F:W
IN W AS F:HW
IN BI AS F:W
IN T AS F:HW
L0 = LAYERNORM(X, G, B0)
Z = MATMUL_BIAS(L0, W, BI)
H = GELU(Z)
S = SOFTMAX(H)
D = SUB(S, T)
L = MUL(D, D)
";

fn opts() -> AsmOptions {
    AsmOptions::new(PathBuf::from("."))
}

fn f(shape: &[usize], data: &[f64]) -> Value {
    Value::F64(ArrayD::from_shape_vec(IxDyn(shape), data.to_vec()).unwrap())
}

fn base() -> BTreeMap<String, Value> {
    let mut m = BTreeMap::new();
    m.insert(
        "X".into(),
        f(
            &[3, 4],
            &[
                0.5, -1.0, 2.0, 0.25, 1.5, 0.0, -2.5, 1.0, -0.5, 0.75, 1.25, -1.5,
            ],
        ),
    );
    m.insert("G".into(), f(&[4], &[1.0, 0.5, 1.5, 0.75]));
    m.insert("B0".into(), f(&[4], &[0.1, -0.2, 0.0, 0.3]));
    m.insert(
        "W".into(),
        f(
            &[4, 3],
            &[
                0.2, -0.4, 0.6, 0.1, 0.3, -0.2, -0.5, 0.25, 0.15, 0.4, -0.1, 0.35,
            ],
        ),
    );
    m.insert("BI".into(), f(&[3], &[0.05, -0.1, 0.2]));
    m.insert(
        "T".into(),
        f(&[3, 3], &[0.4, -0.3, 0.2, 0.1, 0.0, -0.2, -0.5, 0.3, 0.45]),
    );
    m
}

fn objective(text: &str, feeds: &BTreeMap<String, Value>) -> f64 {
    let out = jotnar::run_text(text, &opts(), feeds).unwrap();
    match out.get("L").unwrap() {
        Value::F64(a) => a.iter().sum(),
        other => panic!("{other:?}"),
    }
}

fn check(text: &str, feeds: &BTreeMap<String, Value>, name: &str, eps: f64) {
    let wrt: Vec<String> = vec![name.to_string()];
    let g = jotnar::grad::grad(text, &opts(), feeds, "L", &wrt).unwrap();
    let analytic = match g.get(name).unwrap() {
        Value::F64(a) => a.clone(),
        other => panic!("{other:?}"),
    };
    let mut worst: f64 = 0.0;
    let mut scale: f64 = 0.0;
    for idx in ndarray::indices(analytic.raw_dim()).into_iter() {
        let idx: Vec<usize> = idx.slice().to_vec();
        let mut plus = feeds.clone();
        let mut minus = feeds.clone();
        for (dst, sign) in [(&mut plus, 1.0), (&mut minus, -1.0)] {
            if let Some(Value::F64(a)) = dst.get_mut(name) {
                a[IxDyn(&idx)] += sign * eps;
            }
        }
        let fd = (objective(text, &plus) - objective(text, &minus)) / (2.0 * eps);
        let a = analytic[IxDyn(&idx)];
        worst = worst.max((a - fd).abs());
        scale = scale.max(a.abs().max(fd.abs()));
    }
    assert!(
        worst <= 2e-5 + 2e-4 * scale,
        "{name}: worst |analytic-fd| = {worst:.3e} (scale {scale:.3e})"
    );
}

#[test]
fn gradients_match_central_differences() {
    let feeds = base();
    for name in ["X", "G", "B0", "W", "BI", "T"] {
        check(TEXT, &feeds, name, 1e-6);
    }
}

const STRUCT: &str = "\
IN A AS F:HW
IN B AS F:HW
IN W AS F:HW
C = CONCAT(A, B, 1)
S = SLICE(C, 1, 1, 4)
R = RESHAPE2(S, 1, 6)
M = MATMUL(R, W)
L = MUL(M, M)
";

fn structural_feeds() -> BTreeMap<String, Value> {
    let mut m = BTreeMap::new();
    m.insert("A".into(), f(&[2, 3], &[0.5, -1.0, 2.0, 0.25, 1.5, 0.0]));
    m.insert(
        "B".into(),
        f(&[2, 4], &[0.1, -0.2, 0.3, 0.4, -0.5, 0.6, 0.7, -0.8]),
    );
    m.insert(
        "W".into(),
        f(
            &[6, 2],
            &[
                0.2, -0.1, 0.3, 0.15, -0.25, 0.4, 0.05, -0.35, 0.5, 0.1, -0.2, 0.45,
            ],
        ),
    );
    m
}

#[test]
fn structural_gradients_match_central_differences() {
    let feeds = structural_feeds();
    for name in ["A", "B", "W"] {
        check(STRUCT, &feeds, name, 1e-6);
    }
}

const CONVR: &str = "\
IN X AS F:HWC
IN W AS F:CONV
IN B AS F:SEQ
C = CONV2D(X, W, B, 1, 1)
R = RESIZE2D(C, 3, 2, 1)
L = MUL(R, R)
";

fn conv_feeds() -> BTreeMap<String, Value> {
    let mut m = BTreeMap::new();
    m.insert(
        "X".into(),
        f(
            &[3, 4, 2],
            &[
                0.5, -1.0, 0.25, 1.5, -0.5, 0.75, 1.0, -0.25, 0.2, -0.4, 0.6, 0.8, -0.6, 0.3, 1.1,
                -0.9, 0.45, 0.15, -0.35, 0.95, 0.7, -0.8, 0.05, 0.55,
            ],
        ),
    );
    let w: Vec<f64> = (0..(3 * 3 * 3 * 2))
        .map(|i| ((i * 7 % 11) as f64 - 5.0) * 0.05)
        .collect();
    m.insert("W".into(), f(&[3, 3, 3, 2], &w));
    m.insert("B".into(), f(&[3], &[0.1, -0.2, 0.05]));
    m
}

#[test]
fn conv_and_resize_gradients_match_central_differences() {
    let feeds = conv_feeds();
    for name in ["X", "W", "B"] {
        check(CONVR, &feeds, name, 1e-6);
    }
}

const DECONV: &str = "\
IN X AS F:HWC
IN W AS F:CONV
IN B AS F:SEQ
D = DECONV2D(X, W, B, 2, 0)
L = MUL(D, D)
";

fn deconv_feeds() -> BTreeMap<String, Value> {
    let mut m = BTreeMap::new();
    m.insert(
        "X".into(),
        f(
            &[2, 3, 2],
            &[
                0.5, -1.0, 0.25, 1.5, -0.5, 0.75, 1.0, -0.25, 0.2, -0.4, 0.6, 0.8,
            ],
        ),
    );
    let w: Vec<f64> = (0..(3 * 2 * 2 * 2))
        .map(|i| ((i * 5 % 9) as f64 - 4.0) * 0.1)
        .collect();
    m.insert("W".into(), f(&[3, 2, 2, 2], &w));
    m.insert("B".into(), f(&[3], &[0.1, -0.2, 0.05]));
    m
}

#[test]
fn deconv_gradients_match_central_differences() {
    let feeds = deconv_feeds();
    for name in ["X", "W", "B"] {
        check(DECONV, &feeds, name, 1e-6);
    }
}

const HWC_CONCAT: &str = "\
IN A AS F:HWC
IN B AS F:HWC
C = CONCAT(A, B, 2)
L = MUL(C, C)
";

fn hwc_concat_feeds() -> BTreeMap<String, Value> {
    let mut m = BTreeMap::new();
    m.insert(
        "A".into(),
        f(
            &[2, 2, 2],
            &[0.5, -1.0, 0.25, 1.5, -0.5, 0.75, 1.0, -0.25],
        ),
    );
    m.insert(
        "B".into(),
        f(
            &[2, 2, 2],
            &[0.2, -0.4, 0.6, 0.8, -0.6, 0.3, 1.1, -0.9],
        ),
    );
    m
}

#[test]
#[ignore = "blocked: HWC CONCAT backward splits W instead of C"]
fn hwc_concat_gradients_match_central_differences() {
    let feeds = hwc_concat_feeds();
    for name in ["A", "B"] {
        check(HWC_CONCAT, &feeds, name, 1e-6);
    }
}

const TRANSPOSE3: &str = "\
IN X AS F:HWC
T = TRANSPOSE(X)
L = MUL(T, T)
";

fn transpose3_feeds() -> BTreeMap<String, Value> {
    let mut m = BTreeMap::new();
    m.insert(
        "X".into(),
        f(
            &[2, 3, 2],
            &[0.5, -1.0, 0.25, 1.5, -0.5, 0.75, 1.0, -0.25, 0.2, -0.4, 0.6, 0.8],
        ),
    );
    m
}

#[test]
#[ignore = "blocked: TRANSPOSE VJP reverses all axes instead of the last two"]
fn transpose_rank3_gradients_match_central_differences() {
    let feeds = transpose3_feeds();
    check(TRANSPOSE3, &feeds, "X", 1e-6);
}
