//! Float (F) interpreter coverage: the ops the CNN/transformer path emits.
//!
//! These were T-only before; the emitters had F paths but the reference
//! interpreter refused them, so there was no forward oracle inside Jotnar.
use std::collections::BTreeMap;
use std::path::PathBuf;

use jotnar::asm::AsmOptions;
use jotnar::value::Value;
use ndarray::{ArrayD, IxDyn};

fn opts() -> AsmOptions {
    AsmOptions::new(PathBuf::from("."))
}

fn f(shape: &[usize], data: &[f64]) -> Value {
    Value::F64(ArrayD::from_shape_vec(IxDyn(shape), data.to_vec()).unwrap())
}

fn run(text: &str, feeds: &[(&str, Value)]) -> BTreeMap<String, Value> {
    let mut m: BTreeMap<String, Value> = BTreeMap::new();
    for (k, v) in feeds {
        m.insert((*k).to_string(), v.clone());
    }
    jotnar::run_text(text, &opts(), &m).unwrap()
}

fn f64s(v: &Value) -> Vec<f64> {
    match v {
        Value::F64(a) => a.iter().copied().collect(),
        other => panic!("expected F64, got {other:?}"),
    }
}

#[test]
fn float_elementwise_and_silu_run() {
    let got = run(
        "IN A AS F:HW\nIN B AS F:HW\nS = SILU(A)\nOUT = ADD(S, B)\n",
        &[
            ("A", f(&[2, 2], &[1.0, -2.0, 0.0, 3.0])),
            ("B", f(&[2, 2], &[0.5, 0.5, 0.5, 0.5])),
        ],
    );
    let out = f64s(got.get("OUT").unwrap());
    // silu(1) = 0.7310586, silu(-2) = -0.2384058, silu(0) = 0, silu(3) = 2.8577224
    let want = [
        0.5 + 0.7310585786300049,
        0.5 - 0.2384058440442086,
        0.5,
        0.5 + 2.8577223804673043,
    ];
    for (g, w) in out.iter().zip(want) {
        assert!((g - w).abs() < 1e-12, "silu+add: {g} vs {w}");
    }
}

#[test]
fn float_attention_primitives_run() {
    let got = run(
        "IN A AS F:HW\nS = SOFTMAX(A)\nT = TRANSPOSE(A)\nU = GELU(A)\n",
        &[("A", f(&[2, 3], &[0.5, -1.0, 2.0, 1.5, 0.0, -2.5]))],
    );
    let s = f64s(got.get("S").unwrap());
    assert!((s[0] + s[1] + s[2] - 1.0).abs() < 1e-12);
    assert!((s[3] + s[4] + s[5] - 1.0).abs() < 1e-12);
    let t = f64s(got.get("T").unwrap());
    assert_eq!(t, vec![0.5, 1.5, -1.0, 0.0, 2.0, -2.5]);
    // same Abramowitz & Stegun approximation the emitters use
    fn erf(x: f64) -> f64 {
        let s = x.signum();
        let x = x.abs();
        let t = 1.0 / (1.0 + 0.3275911 * x);
        let y = 1.0
            - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
                + 0.254829592)
                * t
                * (-x * x).exp();
        s * y
    }
    let u = f64s(got.get("U").unwrap());
    for (x, g) in [0.5, -1.0, 2.0, 1.5, 0.0, -2.5].iter().zip(&u) {
        let w = 0.5 * x * (1.0 + erf(x / std::f64::consts::SQRT_2));
        assert!((g - w).abs() < 1e-12, "gelu({x}) {g} vs {w}");
    }
}

#[test]
fn float_layernorm_then_matmul_runs() {
    let got = run(
        "CONFIG eps_ln 1e-05\nIN X AS F:HW\nIN W AS F:W\nIN B AS F:W\nIN M AS F:HW\n\
         L = LAYERNORM(X, W, B)\nOUT = MATMUL(L, M)\n",
        &[
            ("X", f(&[2, 3], &[1.0, 2.0, 3.0, -1.0, 0.0, 1.0])),
            ("W", f(&[3], &[1.0, 1.0, 1.0])),
            ("B", f(&[3], &[0.0, 0.0, 0.0])),
            ("M", f(&[3, 2], &[1.0, 0.0, 0.0, 1.0, 1.0, 1.0])),
        ],
    );
    let l = f64s(got.get("L").unwrap());
    // each row is zero-mean with unit variance (eps only shrinks it slightly)
    for row in 0..2 {
        let r = &l[row * 3..(row + 1) * 3];
        let m: f64 = r.iter().sum::<f64>() / 3.0;
        let var: f64 = r.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / 3.0;
        assert!(m.abs() < 1e-9, "row {row} mean {m}");
        assert!((var - 1.0).abs() < 1e-3, "row {row} var {var}");
    }
    let out = f64s(got.get("OUT").unwrap());
    // M = [[1,0],[0,1],[1,1]]: out[:,0] = L[:,0]+L[:,2], out[:,1] = L[:,1]+L[:,2]
    assert!((out[0] - (l[0] + l[2])).abs() < 1e-12, "{out:?} {l:?}");
    assert!((out[1] - (l[1] + l[2])).abs() < 1e-12, "{out:?} {l:?}");
}
