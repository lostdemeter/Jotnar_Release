//! Opt-in fixed-point scale tags (`CONFIG scale_tag 1`).
//!
//! The tag is a static contract: a tagged stream that reaches a consumer with
//! the wrong scale is a `verify` error, and the product rule makes the
//! `m × m = m²` bug unrepresentable rather than audited.

use jotnar::asm::{self, AsmOptions};

fn verify(text: &str) -> Result<(), String> {
    let opts = AsmOptions::new(".");
    asm::verify(text, &opts)
        .map(|_| ())
        .map_err(|e| e.to_string())
}

#[test]
fn scale_requires_the_opt_in_config() {
    let e = verify("IN A AS I:HW\nSCALE A 2\nOUT = IADD(A, A)\n").unwrap_err();
    assert!(e.contains("scale_tag"), "{e}");
}

#[test]
fn product_of_two_tagged_operands_is_their_product() {
    let text = "\
CONFIG scale_tag 1
IN A AS I:HW
IN B AS I:HW
SCALE A 2
SCALE B 2
P = IMUL(A, B)
SCALE P 4
OUT = IADD(P, P)
";
    verify(text).unwrap();
}

#[test]
fn a_product_declared_at_the_wrong_scale_is_refused() {
    let text = "\
CONFIG scale_tag 1
IN A AS I:HW
IN B AS I:HW
SCALE A 2
SCALE B 2
P = IMUL(A, B)
SCALE P 2
OUT = IADD(P, P)
";
    let e = verify(text).unwrap_err();
    assert!(e.contains("producer is @4"), "{e}");
}

#[test]
fn rescale_is_the_only_scale_changer() {
    let text = "\
CONFIG scale_tag 1
IN A AS I:HW
SCALE A 2
R = RESCALE(A, 8)
SCALE R 8
OUT = IADD(R, R)
";
    verify(text).unwrap();
}

#[test]
fn additive_operands_must_share_a_tag() {
    let text = "\
CONFIG scale_tag 1
IN A AS I:HW
IN B AS I:HW
SCALE A 2
SCALE B 4
OUT = IADD(A, B)
";
    let e = verify(text).unwrap_err();
    assert!(e.contains("tag mismatch"), "{e}");
}

#[test]
fn a_scalar_literal_is_dimensionless() {
    let text = "\
CONFIG scale_tag 1
IN A AS I:HW
SCALE A 2
P = IMUL(A, 3)
SCALE P 2
OUT = IADD(P, P)
";
    verify(text).unwrap();
}

#[test]
fn an_exact_move_preserves_the_tag() {
    let text = "\
CONFIG scale_tag 1
IN A AS I:HW
IN IDX AS I:HW
SCALE A 2
G = GATHER(A, IDX)
SCALE G 2
OUT = IADD(G, G)
";
    verify(text).unwrap();
}

#[test]
fn an_unhandled_op_refuses_a_tagged_operand() {
    let text = "\
CONFIG scale_tag 1
IN A AS I:HW
SCALE A 2
OUT = ISHL(A, 1)
";
    let e = verify(text).unwrap_err();
    assert!(e.contains("no scale rule"), "{e}");
}

#[test]
fn scale_off_is_a_parse_error() {
    let text = "\
CONFIG scale_tag 0
IN A AS I:HW
SCALE A 2
OUT = IADD(A, A)
";
    let e = verify(text).unwrap_err();
    assert!(e.contains("scale_tag"), "{e}");
}

#[test]
fn scale_of_an_unknown_stream_is_refused() {
    let text = "\
CONFIG scale_tag 1
IN A AS I:HW
SCALE Q 2
OUT = IADD(A, A)
";
    let e = verify(text).unwrap_err();
    assert!(e.contains("no input, state, or producer"), "{e}");
}
