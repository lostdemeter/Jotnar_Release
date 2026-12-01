//! NEON is an explicit optimization of the f32 acceptance lane, and every
//! emitted input is length-checked before a kernel runs.
//!
//! The kernels themselves only execute on aarch64; these tests cover the
//! config contract and the input gate on the host. `device/run.sh` is the
//! aarch64 gate.

use std::path::PathBuf;
use std::process::Command;

use jotnar::asm::AsmOptions;
use jotnar::codegen::{build, compile_program, CompileOptions, Target};
use jotnar::payload::Feeds;
use jotnar::value::Value;
use ndarray::{ArrayD, IxDyn};

const LISTING: &str = "\
CONFIG accept f32
IN A AS F:W
IN B AS F:W
O = ADD(A, B)
";

fn feeds() -> Feeds {
    let mut f = Feeds::new();
    for (n, v) in [("A", [1.0f64, 2.0]), ("B", [3.0, 4.0])] {
        f.insert(
            n.into(),
            Value::F64(ArrayD::from_shape_vec(IxDyn(&[2]), v.to_vec()).unwrap()),
        );
    }
    f
}

fn opts() -> CompileOptions {
    CompileOptions {
        target: Target::Rust,
        outputs: vec!["O".into()],
        asm: AsmOptions::new(PathBuf::from(".")),
        use_fp16: false,
    }
}

#[test]
fn neon_requires_f32_acceptance() {
    let listing = LISTING.replace("CONFIG accept f32\n", "CONFIG neon on\n");
    let err = compile_program(&listing, &opts(), feeds()).unwrap_err();
    assert!(
        err.to_string().contains("requires CONFIG accept f32"),
        "unexpected error: {err}"
    );
}

#[test]
fn emitted_program_refuses_a_short_input() {
    let art = compile_program(LISTING, &opts(), feeds()).expect("compile");
    assert!(
        art.source.contains("__expect_len"),
        "the emitted program must length-check inputs"
    );
    let dir = tempfile::tempdir().unwrap();
    let exe = build(&art.source, dir.path(), "neon_gate", Target::Rust).expect("build");

    let a = dir.path().join("A.f32");
    let b = dir.path().join("B.f32");
    let o = dir.path().join("O.f32");
    // A is deliberately one element short of the declared W=2.
    std::fs::write(&a, 1.0f32.to_le_bytes()).unwrap();
    std::fs::write(&b, {
        let mut v = Vec::new();
        for x in [3.0f32, 4.0] {
            v.extend_from_slice(&x.to_le_bytes());
        }
        v
    })
    .unwrap();

    let out = Command::new(&exe)
        .args([
            a.to_string_lossy().as_ref(),
            b.to_string_lossy().as_ref(),
            o.to_string_lossy().as_ref(),
        ])
        .output()
        .expect("run");
    assert_eq!(out.status.code(), Some(2), "short input must exit 2");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("expected 2"),
        "the refusal must name the expected length: {stderr}"
    );
    assert!(!o.exists(), "no output may be written for a refused input");
}
