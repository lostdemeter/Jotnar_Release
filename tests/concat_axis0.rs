//! CONCAT axis 0 is a geometry move, not an arithmetic one.
//!
//! The T2 reference and the C/NonFpu emitter are the anchor; this test covers
//! the F64 C path, where the emitter uses a bulk plane copy. The result must
//! be bit-identical to the interpreter.

use std::fs;
use std::process::Command;

use jotnar::asm::AsmOptions;
use jotnar::codegen::{build, compile_program, CompileOptions, Target};
use jotnar::payload::Feeds;
use jotnar::value::Value;
use ndarray::{ArrayD, IxDyn};

fn f64_value(shape: &[usize], data: &[f64]) -> Value {
    Value::F64(ArrayD::from_shape_vec(IxDyn(shape), data.to_vec()).unwrap())
}

fn write_f64(path: &std::path::Path, data: &[f64]) {
    let mut bytes = Vec::with_capacity(data.len() * 8);
    for v in data {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    fs::write(path, bytes).unwrap();
}

fn read_f64(path: &std::path::Path, n: usize) -> Vec<f64> {
    let bytes = fs::read(path).unwrap();
    bytes
        .chunks_exact(8)
        .take(n)
        .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

#[test]
fn c_concat_axis_zero_f64_matches_interpreter() {
    let listing = "IN A AS F:[2,3]\nIN B AS F:[1,3]\nC = CONCAT(A, B, 0)\n";
    let mut f = Feeds::new();
    f.insert(
        "A".into(),
        f64_value(&[2, 3], &[0.5, -1.25, 2.0, -0.75, 3.5, 0.125]),
    );
    f.insert("B".into(), f64_value(&[1, 3], &[0.25, 0.75, -1.5]));
    let expected = jotnar::run_text(listing, &AsmOptions::new("."), &f).expect("interpreter");
    let opts = CompileOptions {
        target: Target::C,
        outputs: vec!["C".into()],
        asm: AsmOptions::new("."),
        use_fp16: false,
    };
    let art = compile_program(listing, &opts, f.clone()).expect("compile C axis 0");
    let dir = tempfile::tempdir().unwrap();
    let exe = build(&art.source, dir.path(), "concat0f", Target::C).expect("build");
    let a_path = dir.path().join("A.bin");
    let b_path = dir.path().join("B.bin");
    let c_path = dir.path().join("C.bin");
    let a = match f.get("A").unwrap() {
        Value::F64(a) => a.iter().copied().collect::<Vec<_>>(),
        _ => unreachable!(),
    };
    let b = match f.get("B").unwrap() {
        Value::F64(b) => b.iter().copied().collect::<Vec<_>>(),
        _ => unreachable!(),
    };
    write_f64(&a_path, &a);
    write_f64(&b_path, &b);
    let status = Command::new(&exe)
        .args([
            a_path.to_string_lossy().into_owned(),
            b_path.to_string_lossy().into_owned(),
            c_path.to_string_lossy().into_owned(),
        ])
        .status()
        .expect("run");
    assert!(status.success());
    let got = read_f64(&c_path, 9);
    let want = match expected.get("C").unwrap() {
        Value::F64(a) => a.iter().copied().collect::<Vec<_>>(),
        _ => unreachable!(),
    };
    assert_eq!(
        got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        want.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
}
