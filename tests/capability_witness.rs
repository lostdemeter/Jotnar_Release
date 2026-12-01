//! The capability descriptor is executable: every claimed cell has a witness,
//! every refused cell rejects its falsifier, and the witness can say no.

use jotnar::capability::{
    coverage_errors, run_witness, slice_cells, witness, Body, Cell, Kind, Status, Width,
};

#[test]
fn declared_slice_has_no_unwitnessed_cell() {
    let errors = coverage_errors(&slice_cells());
    assert!(errors.is_empty(), "{}", errors.join("\n"));
}

#[test]
fn every_claimed_cell_runs_and_every_refusal_refuses() {
    let mut failures = Vec::new();
    for cell in slice_cells() {
        let Some(id) = cell.witness else {
            continue;
        };
        let w = witness(id).unwrap_or_else(|| panic!("missing witness '{id}'"));
        if let Err(e) = run_witness(w) {
            failures.push(format!(
                "{}/{} on {} ({}): {e}",
                cell.op,
                cell.kind.as_str(),
                cell.target,
                cell.status.as_str()
            ));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn supported_cell_without_a_witness_is_a_failure() {
    // The negative control for the coverage gate itself: the synthetic cell is
    // supported, has no witness, and must be reported.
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
fn a_witness_that_cannot_say_no_is_not_a_witness() {
    // Corrupt the ADD witness to compute SUB instead. The expected values stay
    // ADD's, so the check must fail.
    let good = witness("f_add").expect("f_add");
    let broken = jotnar::capability::Witness {
        id: "corrupt_add",
        listing: "IN A AS F:HW\nIN B AS F:HW\nO = SUB(A, B)\n",
        outputs: good.outputs,
        body: match &good.body {
            Body::Values { build, check } => Body::Values {
                build: *build,
                check: *check,
            },
            _ => unreachable!(),
        },
    };
    assert!(
        run_witness(&broken).is_err(),
        "a wrong op must fail the witness"
    );
}
