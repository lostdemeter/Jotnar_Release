//! Explicit lane/width is a preflight contract, not a certificate footnote.
//!
//! These tests exercise the public, locally runnable surface: `CONFIG lane` /
//! `CONFIG f_width` parsing, the target/width refusal, and the guarantee that a
//! listing without the new keys keeps its old behavior.

use std::path::PathBuf;

use jotnar::asm::AsmOptions;
use jotnar::codegen::{compile_program, CompileOptions, Target};
use jotnar::lane::{self, Lane};
use jotnar::payload::Feeds;
use jotnar::value::Value;
use ndarray::{ArrayD, IxDyn};

fn feeds() -> Feeds {
    let mut f = Feeds::new();
    f.insert(
        "A".into(),
        Value::F64(
            ArrayD::from_shape_vec(IxDyn(&[2, 3]), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap(),
        ),
    );
    f.insert(
        "B".into(),
        Value::F64(
            ArrayD::from_shape_vec(IxDyn(&[3, 2]), vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0]).unwrap(),
        ),
    );
    f
}

fn opts(target: Target) -> CompileOptions {
    CompileOptions {
        target,
        outputs: vec!["O".into()],
        asm: AsmOptions::new(PathBuf::from(".")),
        use_fp16: false,
    }
}

const BASE: &str = "IN A AS F:HW\nIN B AS F:WK\nO = MATMUL(A, B)\n";

#[test]
fn default_float_listing_is_unchanged() {
    let art = compile_program(BASE, &opts(Target::Rust), feeds()).expect("default f64");
    assert!(
        art.source.contains("f64"),
        "the default Rust lane stays f64"
    );
}

#[test]
fn explicit_f32_lane_emits_f32_helpers() {
    let listing = format!("CONFIG lane acceptance\nCONFIG f_width 32\n{BASE}");
    let art = compile_program(&listing, &opts(Target::Rust), feeds()).expect("f32 rust");
    assert!(
        art.source.contains("f32"),
        "the explicit f32 lane must use f32"
    );
}

#[test]
fn accept_f32_and_f_width_32_are_the_same_claim() {
    let mut config = jotnar::Config::new();
    config.insert("f_width", "32");
    lane::normalize(&mut config).unwrap();
    assert_eq!(config.get("accept"), Some("f32"));
}

#[test]
fn target_width_mismatch_refuses_before_emission() {
    // C writes double; an explicit f32 request must refuse, not silently widen.
    let listing = format!("CONFIG f_width 32\n{BASE}");
    let err = compile_program(&listing, &opts(Target::C), feeds()).unwrap_err();
    assert!(
        err.to_string().contains("not realizable on target 'c'"),
        "unexpected error: {err}"
    );

    // CUDA is f32; an explicit f64 request must refuse.
    let listing = format!("CONFIG f_width 64\n{BASE}");
    let err = compile_program(&listing, &opts(Target::Cuda), feeds()).unwrap_err();
    assert!(
        err.to_string().contains("not realizable on target 'cuda'"),
        "unexpected error: {err}"
    );
}

#[test]
fn exact_float_refuses() {
    let listing = format!("CONFIG lane exact\n{BASE}");
    let err = compile_program(&listing, &opts(Target::Rust), feeds()).unwrap_err();
    assert!(
        err.to_string().contains("float stream"),
        "unexpected: {err}"
    );
}

#[test]
fn nonfpu_refuses_every_float_width() {
    let err = compile_program(
        &format!("CONFIG f_width 32\n{BASE}"),
        &opts(Target::NonFpu),
        feeds(),
    )
    .unwrap_err();
    assert!(err.to_string().contains("nonfpu"), "unexpected: {err}");
    let err = compile_program(BASE, &opts(Target::NonFpu), feeds()).unwrap_err();
    assert!(err.to_string().contains("nonfpu"), "unexpected: {err}");
}

#[test]
fn resolve_records_the_lane_and_residuals() {
    let mut c = jotnar::Config::new();
    c.insert("lane", "acceptance");
    c.insert("f_width", "32");
    let spec = lane::resolve(&c, false, true, "rust").unwrap();
    assert_eq!(spec.lane, Lane::Acceptance);
    assert_eq!(spec.representation, "F32");
    assert!(spec.residuals.contains(&"f32_rounding"));
    let lines = lane::residual_boundaries(&spec, 2);
    assert!(lines.iter().any(|l| l.contains("F32 lane rounds")));
    assert!(lines.iter().any(|l| l.contains("FMA")));
}

#[test]
fn rust_step_refuses_f32() {
    let listing = format!("CONFIG f_width 32\n{BASE}");
    let err = compile_program(&listing, &opts(Target::RustStep), feeds()).unwrap_err();
    assert!(
        err.to_string().contains("not realizable"),
        "unexpected: {err}"
    );
    // f64 rust-step is the existing path.
    assert!(compile_program(BASE, &opts(Target::RustStep), feeds()).is_ok());
}

#[test]
fn t2_with_float_stream_refuses() {
    let mut c = jotnar::Config::new();
    c.insert("t2", "24");
    let err = lane::resolve(&c, true, true, "nonfpu").unwrap_err();
    assert!(err.to_string().contains("T2 and F"), "unexpected: {err}");
}

#[test]
fn f32_payload_counts_as_float() {
    let mut f = Feeds::new();
    f.insert(
        "A".into(),
        Value::F32(ArrayD::from_shape_vec(IxDyn(&[2]), vec![1.0f32, 2.0]).unwrap()),
    );
    let bound = jotnar::asm::assemble("IN A\nO = ADD(A, A)\n", &AsmOptions::new(".")).unwrap();
    assert!(lane::has_float(&bound, Some(&f)));
}

#[test]
fn t2_remains_exact_and_widthless() {
    let mut c = jotnar::Config::new();
    c.insert("t2", "24");
    let spec = lane::resolve(&c, true, false, "nonfpu").unwrap();
    assert_eq!(spec.lane, Lane::Exact);
    assert_eq!(spec.representation, "T2(m_bits=24)");
}
