//! The capability descriptor is executable: every claimed cell has a bound
//! witness, every refused cell rejects its falsifier, and a borrowed witness is
//! not accepted.

use jotnar::capability::{coverage_errors, run_cell, slice_cells, Cell, Kind, Status, Width};

fn cell(op: &str, target: &str) -> Cell {
    slice_cells()
        .into_iter()
        .find(|c| c.op == op && c.target == target && c.kind == Kind::F)
        .expect("cell")
}

#[test]
fn declared_slice_has_no_unwitnessed_cell() {
    let errors = coverage_errors(&slice_cells());
    assert!(errors.is_empty(), "{}", errors.join("\n"));
}

#[test]
fn every_claimed_cell_runs_and_every_refusal_refuses() {
    let mut failures = Vec::new();
    for c in slice_cells() {
        if c.status == Status::Unknown {
            continue;
        }
        if let Err(e) = run_cell(&c) {
            failures.push(format!(
                "{}/{} on {} ({}): {e}",
                c.op,
                c.kind.as_str(),
                c.target,
                c.status.as_str()
            ));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn supported_cell_without_a_witness_is_a_failure() {
    let broken = vec![Cell {
        op: "ADD",
        kind: Kind::T2,
        width: Width::T2(24),
        target: "vulkan",
        status: Status::Supported,
        reason: "synthetic",
        witness: None,
    }];
    let errors = coverage_errors(&broken);
    assert_eq!(errors.len(), 1, "{errors:?}");
    assert!(errors[0].contains("has no witness"));
}

#[test]
fn borrowed_witness_is_rejected_with_a_reason() {
    // MATMUL must not accept the ADD witness.
    let mut c = cell("MATMUL", "rust");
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
fn supported_cell_citing_a_refusal_is_rejected_with_a_reason() {
    let mut c = cell("MATMUL", "rust");
    c.witness = Some("r_nonfpu_matmul");
    let errors = coverage_errors(&[c.clone()]);
    assert!(
        errors.iter().any(|e| e.contains("refusal witness")),
        "{errors:?}"
    );
    assert!(run_cell(&c).is_err());
}

#[test]
fn a_witness_that_cannot_say_no_is_not_a_witness() {
    // Corrupt the ADD witness to compute SUB instead. The expected values stay
    // ADD's, so the check must fail.
    let good = jotnar::capability::witness("f_add").expect("f_add");
    let broken = jotnar::capability::Witness {
        id: "corrupt_add",
        listing: "IN A AS F:HW\nIN B AS F:HW\nO = SUB(A, B)\n",
        outputs: good.outputs,
        body: match &good.body {
            jotnar::capability::Body::Values { build, check } => jotnar::capability::Body::Values {
                build: *build,
                check: *check,
            },
            _ => unreachable!(),
        },
    };
    assert!(
        jotnar::capability::run_witness(&broken).is_err(),
        "a wrong op must fail the witness"
    );
}
