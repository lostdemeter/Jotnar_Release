//! The emit path must agree with v2 on `io-shadow`.
//!
//! A listing that rebinds a declared input used to build locally and then fail
//! upstream. The emitter reused the input storage, so the mistake was invisible
//! until the listing crossed the MCP boundary.

use jotnar::asm::AsmOptions;
use jotnar::codegen::{compile_program, CompileOptions, Target};
use jotnar::payload::Feeds;
use jotnar::value::Value;
use ndarray::{ArrayD, IxDyn};

fn x_feeds() -> Feeds {
    let mut f = Feeds::new();
    f.insert(
        "X".into(),
        Value::I64(ArrayD::from_shape_vec(IxDyn(&[2]), vec![1, 2]).unwrap()),
    );
    f
}

fn opts(outputs: Vec<String>) -> CompileOptions {
    CompileOptions {
        target: Target::NonFpu,
        outputs,
        asm: AsmOptions::new("."),
        use_fp16: false,
    }
}

#[test]
fn emit_refuses_an_instruction_output_that_rebinds_an_input() {
    let text = "IN X AS I:[2]\nY = IADD(X, X)\nX = IADD(Y, Y)\n";
    let err = compile_program(text, &opts(vec!["X".into()]), x_feeds())
        .expect_err("rebinding a declared input must be refused");
    let msg = err.to_string();
    assert!(msg.contains("io-shadow"), "{msg}");
    assert!(msg.contains('X'), "{msg}");
}

#[test]
fn emit_still_accepts_a_distinct_output_name() {
    let text = "IN X AS I:[2]\nY = IADD(X, X)\nZ = IADD(Y, Y)\n";
    compile_program(text, &opts(vec!["Z".into()]), x_feeds()).expect("distinct output");
}
