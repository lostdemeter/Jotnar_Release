//! The float and training lanes are F-only. Integer streams are refused, not
//! coerced through `Value::as_f64`.

use std::collections::BTreeMap;
use std::path::PathBuf;

use jotnar::asm::AsmOptions;
use jotnar::value::Value;
use ndarray::{ArrayD, IxDyn};

fn opts() -> AsmOptions {
    AsmOptions::new(PathBuf::from("."))
}

fn i(v: &[i64]) -> Value {
    Value::I64(ArrayD::from_shape_vec(IxDyn(&[v.len()]), v.to_vec()).unwrap())
}

#[test]
fn training_ops_refuse_integer_streams() {
    let mut f: BTreeMap<String, Value> = BTreeMap::new();
    f.insert("D".into(), i(&[1, 2]));
    let err = jotnar::run_text("IN D AS I:W\nA, B = ADD_BWD(D)\n", &opts(), &f).unwrap_err();
    assert!(
        format!("{err:?}").contains("F-only"),
        "expected an F-only refusal, got {err:?}"
    );
}

#[test]
fn float_elementwise_refuses_integer_streams() {
    let mut f: BTreeMap<String, Value> = BTreeMap::new();
    f.insert("A".into(), i(&[1, 2]));
    f.insert("B".into(), i(&[3, 4]));
    let err =
        jotnar::run_text("IN A AS I:W\nIN B AS I:W\nO = ADD(A, B)\n", &opts(), &f).unwrap_err();
    assert!(
        format!("{err:?}").contains("F-only"),
        "expected an F-only refusal, got {err:?}"
    );
}
