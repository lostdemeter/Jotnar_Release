use std::collections::BTreeMap;
use std::path::PathBuf;

use jotnar::asm::{self, AsmOptions};
use jotnar::lattice;
use jotnar::value::Value;
use ndarray::ArrayD;

fn opts() -> AsmOptions {
    AsmOptions::new(PathBuf::from("."))
}

#[test]
fn kind_star_layout_means_any_geometry_of_that_kind() {
    // `I:*` is the documented "integer stream of any shape" pattern. A declared
    // I:HW operand must unify with it; a float stream must not.
    let report = asm::verify("IN A AS I:HW\nOUT = IADD(A, A)\n", &opts()).unwrap();
    assert!(report.errors.is_empty(), "{:?}", report.errors);
    assert_eq!(
        report.layouts.get("A").map(String::as_str),
        Some("I:HW"),
        "the declared geometry must survive"
    );

    let mismatch = asm::verify("IN A AS F:HW\nOUT = IADD(A, A)\n", &opts()).unwrap();
    assert!(
        mismatch.errors.iter().any(|e| e.contains("kind mismatch")),
        "{:?}",
        mismatch.errors
    );
}

#[test]
fn unknown_mnemonic_is_loud() {
    let err = asm::assemble("IN a\nOUT = NOPE(a)\n", &opts()).unwrap_err();
    assert!(err.to_string().contains("unknown mnemonic"), "{err}");
}

#[test]
fn arity_mismatch_is_loud() {
    let err = asm::assemble("IN a\nOUT = ADD(a)\n", &opts()).unwrap_err();
    assert!(err.to_string().contains("wants 2 args"), "{err}");
}

#[test]
fn use_before_def_is_loud() {
    let err = asm::assemble("IN a\nOUT = ADD(a, b)\n", &opts()).unwrap_err();
    assert!(err.to_string().contains("not defined yet"), "{err}");
}

#[test]
fn def_call_namespaces_internal_streams() {
    let text = "\
IN a
DEF twice(x) -> (y)
  T = ADD(x, x)
  y = ADD(T, x)
END
OUT = CALL twice(a)
";
    let bound = asm::assemble(text, &opts()).unwrap();
    let mns: Vec<&str> = bound.instrs.iter().map(|i| i.mn.as_str()).collect();
    assert_eq!(mns, vec!["ADD", "ADD"]);
    assert_eq!(bound.instrs[0].outs, vec!["twice#1.T"]);
    assert_eq!(bound.instrs[1].outs, vec!["OUT"]);
}

#[test]
fn repeat_unrolls_without_break() {
    let text = "IN a\nREPEAT 3\nOUT = ADD(a, a)\nEND\n";
    let bound = asm::assemble(text, &opts()).unwrap();
    assert_eq!(bound.instrs.len(), 3);
}

#[test]
fn repeat_keeps_a_loop_when_break_is_present() {
    let text = "IN a\nREPEAT 3\nOUT = ADD(a, a)\nBREAK OUT\nEND\n";
    let bound = asm::assemble(text, &opts()).unwrap();
    assert!(bound.instrs.iter().any(|i| i.is_repeat()));
    assert!(bound.instrs.iter().any(|i| i.is_break()));
}

#[test]
fn verify_reports_layout_conflict() {
    let text = "IN a AS F:SEQ\nOUT = SQRT(a)\n";
    let report = asm::verify(text, &opts()).unwrap();
    assert_eq!(report.errors.len(), 1);
    assert!(
        report.errors[0].contains("layout mismatch"),
        "{:?}",
        report.errors
    );
}

#[test]
fn verify_reports_coverage_honestly() {
    let text = "IN a\nOUT = ADD(a, a)\n";
    let report = asm::verify(text, &opts()).unwrap();
    assert!(report.errors.is_empty());
    assert_eq!(report.resolved, 0);
    assert_eq!(report.total, 2);
}

#[test]
fn runtime_break_exits_the_loop() {
    let text = "\
IN zero
REPEAT 10
  OUT = IADD(zero, 1)
  BREAK OUT
END
";
    let mut feeds = BTreeMap::new();
    feeds.insert(
        "zero".to_string(),
        Value::I64(ArrayD::from_elem(ndarray::IxDyn(&[1]), 0i64)),
    );
    let got = jotnar::run_text(text, &opts(), &feeds).unwrap();
    match got.get("OUT").unwrap() {
        Value::I64(a) => assert_eq!(*a.iter().next().unwrap(), 1),
        other => panic!("unexpected {other:?}"),
    }
}

#[test]
fn runtime_triples_add_is_exact_on_twins() {
    let text = "IN a AS T:HW\nOUT = ADD(a, a)\n";
    let t = lattice::encode(&ArrayD::from_elem(ndarray::IxDyn(&[2, 2]), 0.25f64));
    let mut feeds = BTreeMap::new();
    feeds.insert("a".to_string(), Value::Triple(t));
    let got = jotnar::run_text(text, &opts(), &feeds).unwrap();
    let out = got.get("OUT").unwrap().triple("OUT").unwrap();
    // 0.25 + 0.25 = 0.5; the lattice bridge is exact for these.
    let dec = lattice::decode(&out.s, &out.e);
    let z = out.z.iter().copied().collect::<Vec<_>>();
    for (v, zz) in dec.iter().zip(z.iter()) {
        assert!((v * (1.0 - *zz as f64) - 0.5).abs() < 1e-3, "{v}");
    }
}

#[test]
fn config_overrides_scales() {
    let text = "CONFIG m_acc 40000\nCONFIG m_cov 40000\nIN a AS T:SEQ\nOUT = ADD(a, a)\n";
    let bound = asm::assemble(text, &opts()).unwrap();
    assert_eq!(bound.config.get_i64("m_acc"), Some(40000));
}

#[test]
fn in_as_applies_to_all_names() {
    let bound = asm::assemble("IN a, b AS T:SEQ\nOUT = ADD(a, b)\n", &opts()).unwrap();
    assert_eq!(bound.inputs.len(), 2);
    assert_eq!(bound.inputs[0].layout.as_deref(), Some("T:SEQ"));
    assert_eq!(bound.inputs[1].layout.as_deref(), Some("T:SEQ"));
}

#[test]
fn duplicate_in_is_loud() {
    let err = asm::assemble("IN a\nIN a\nOUT = ADD(a, a)\n", &opts()).unwrap_err();
    assert!(err.to_string().contains("duplicate IN"), "{err}");
}

#[test]
fn call_arity_is_loud() {
    let text = "IN a\nDEF f(x) -> (y)\ny = ADD(x, x)\nEND\nOUT = CALL f(a, a)\n";
    let err = asm::assemble(text, &opts()).unwrap_err();
    assert!(err.to_string().contains("wants 1 args"), "{err}");
}

#[test]
fn recursive_call_is_loud() {
    let text = "IN a\nDEF f(x) -> (y)\ny = CALL f(x)\nEND\nOUT = CALL f(a)\n";
    let err = asm::assemble(text, &opts()).unwrap_err();
    assert!(err.to_string().contains("recursive CALL"), "{err}");
}

#[test]
fn call_site_layout_contract_is_loud() {
    let text = "IN a AS T:SEQ\nDEF f(x AS F:SEQ) -> (y)\ny = x\nEND\nOUT = CALL f(a)\n";
    let err = asm::assemble(text, &opts()).unwrap_err();
    assert!(err.to_string().contains("violates formal"), "{err}");
}

#[test]
fn state_must_be_assigned() {
    let err = asm::assemble("IN a\nSTATE a\nOUT = ADD(a, a)\n", &opts()).unwrap_err();
    assert!(err.to_string().contains("never assigned as OUT"), "{err}");
}

#[test]
fn duplicate_state_is_loud() {
    let err = asm::assemble("IN a\nSTATE a\nSTATE a\nOUT = a\n", &opts()).unwrap_err();
    assert!(err.to_string().contains("duplicate STATE"), "{err}");
}

#[test]
fn break_outside_repeat_is_loud() {
    let err = asm::assemble("IN a\nBREAK a\nOUT = ADD(a, a)\n", &opts()).unwrap_err();
    assert!(err.to_string().contains("BREAK outside REPEAT"), "{err}");
}

#[test]
fn payload_roundtrip_preserves_values() {
    use jotnar::payload::{feeds_from_json, feeds_to_json};
    let mut feeds = BTreeMap::new();
    feeds.insert(
        "x".to_string(),
        Value::I64(
            ArrayD::from_shape_vec(ndarray::IxDyn(&[2]), vec![1, -9_007_199_254_740_993]).unwrap(),
        ),
    );
    let t = lattice::encode(&ArrayD::from_elem(ndarray::IxDyn(&[2]), 0.3f64));
    feeds.insert("t".to_string(), Value::Triple(t));
    let json = feeds_to_json(&feeds, None).unwrap();
    let back = feeds_from_json(&json).unwrap();
    match back.get("x").unwrap() {
        Value::I64(a) => {
            assert_eq!(
                &a.iter().copied().collect::<Vec<_>>(),
                &[1, -9_007_199_254_740_993]
            )
        }
        other => panic!("{other:?}"),
    }
}

#[test]
fn runtime_repeat_threads_streams() {
    let text = "\
IN x
STATE x
REPEAT 3
x = IADD(x, 1)
END
OUT = IADD(x, 0)
";
    let mut feeds = BTreeMap::new();
    feeds.insert(
        "x".to_string(),
        Value::I64(ArrayD::from_elem(ndarray::IxDyn(&[1]), 0i64)),
    );
    let got = jotnar::run_text(text, &opts(), &feeds).unwrap();
    match got.get("OUT").unwrap() {
        Value::I64(a) => assert_eq!(*a.iter().next().unwrap(), 3),
        other => panic!("unexpected {other:?}"),
    }
}

#[test]
fn extended_integer_family_runs() {
    let text = "\
IN a
IN b
IN s
IN c
SA = SADD(a, b)
MX = IMAX(a, b)
SR = ISAR(a, s)
QU = IDIVU(a, b)
RM = IMODU(a, b)
EQ = IEQ(a, b)
LT = ILT(a, b)
SE = ISELECT(c, a, b)
";
    let a =
        ArrayD::from_shape_vec(ndarray::IxDyn(&[4]), vec![1i64, -1, i64::MAX, i64::MIN]).unwrap();
    let b = ArrayD::from_shape_vec(ndarray::IxDyn(&[4]), vec![2i64, -2, 1, -1]).unwrap();
    let s = ArrayD::from_shape_vec(ndarray::IxDyn(&[4]), vec![0i64, 1, 2, 3]).unwrap();
    let c = ArrayD::from_shape_vec(ndarray::IxDyn(&[4]), vec![0i64, 1, -1, 0]).unwrap();
    let mut feeds = BTreeMap::new();
    for (name, arr) in [("a", a), ("b", b), ("s", s), ("c", c)] {
        feeds.insert(name.to_string(), Value::I64(arr));
    }
    let got = jotnar::run_text(text, &opts(), &feeds).unwrap();
    let i = |name: &str| -> Vec<i64> {
        match got.get(name).unwrap() {
            Value::I64(a) => a.iter().copied().collect(),
            other => panic!("{name}: {other:?}"),
        }
    };
    assert_eq!(i("SA"), vec![3, -3, i64::MAX, i64::MIN]);
    assert_eq!(i("MX"), vec![2, -1, i64::MAX, -1]);
    assert_eq!(i("SR"), vec![1, -1, i64::MAX >> 2, i64::MIN >> 3]);
    assert_eq!(i("QU"), vec![0, 1, i64::MAX, 0]);
    assert_eq!(i("RM"), vec![1, 1, 0, i64::MIN]);
    assert_eq!(i("EQ"), vec![0, 0, 0, 0]);
    assert_eq!(i("LT"), vec![1, 0, 0, 1]);
    assert_eq!(i("SE"), vec![2, -1, i64::MAX, -1]);
}

#[test]
fn nested_calls_expand_innermost_first() {
    let text = "IN a AS F:COL\nIN b AS F:COL\nIN c AS F:COL\nOUT = DIV(SUB(a, b), c)\n";
    let bound = asm::assemble(text, &opts()).unwrap();
    let mns: Vec<&str> = bound.instrs.iter().map(|i| i.mn.as_str()).collect();
    assert_eq!(mns, vec!["SUB", "DIV"]);
    assert_eq!(bound.instrs[1].args[0], bound.instrs[0].outs[0]);
    assert_eq!(bound.instrs[1].outs, vec!["OUT"]);
    let report = asm::verify(text, &opts()).unwrap();
    assert!(report.errors.is_empty(), "{:?}", report.errors);
}

#[test]
fn constants_and_aliases_expand_without_a_stream() {
    let text = "\
CONST K = 2.0
IN X AS F:HW
LET TWO = K
OUT = RESCALE(X, TWO)
";
    let bound = asm::assemble(text, &opts()).unwrap();
    // The constant and alias add no instructions and no streams.
    assert_eq!(bound.instrs.len(), 1);
    assert_eq!(bound.instrs[0].args[1], "2.0");
    assert_eq!(bound.input_names(), vec!["X"]);

    let aliased = "\
CONFIG t2 24
IN TAU AS T2:HW
TAU_ALIAS = TAU
OUT = MUL(TAU, TAU_ALIAS)
";
    let bound = asm::assemble(aliased, &opts()).unwrap();
    assert_eq!(bound.instrs.len(), 1);
    assert_eq!(bound.instrs[0].args[1], "TAU");
    assert_eq!(bound.input_names(), vec!["TAU"]);
}

#[test]
fn t2_layout_is_an_alias_for_t_plus_config() {
    let text = "CONFIG t2 24\nIN A AS T2:HW\nIN B AS T2:HW\nOUT = MUL(A, B)\n";
    let report = asm::verify(text, &opts()).unwrap();
    assert!(report.errors.is_empty(), "{:?}", report.errors);
    assert_eq!(report.layouts.get("A").map(String::as_str), Some("T:HW"));
    assert_eq!(report.layouts.get("OUT").map(String::as_str), Some("T:HW"));

    let err = asm::assemble("IN A AS T2:HW\nOUT = MUL(A, A)\n", &opts()).unwrap_err();
    assert!(err.to_string().contains("CONFIG t2"), "{err}");
}

#[test]
fn gather_infers_literal_output_geometry() {
    let text = "IN T AS T:[5,3]\nIN I AS I:[4]\nOUT = GATHER(T, I)\n";
    let report = asm::verify(text, &opts()).unwrap();
    assert!(report.errors.is_empty(), "{:?}", report.errors);
    assert_eq!(
        report.layouts.get("OUT").map(String::as_str),
        Some("T:[4,3]")
    );
    assert_eq!(report.resolved, report.total);
}

#[test]
fn gather_symbolic_geometry_is_reported_as_unresolved() {
    let text = "IN T AS T:HW\nIN I AS I:IDX\nOUT = GATHER(T, I)\n";
    let report = asm::verify(text, &opts()).unwrap();
    assert_eq!(
        report.layouts.get("OUT").map(String::as_str),
        Some("UNKNOWN")
    );
    assert!(report.resolved < report.total);
}

#[test]
fn unknown_mnemonic_suggests_a_neighbour() {
    let err = asm::assemble("IN a\nOUT = AD(a, a)\n", &opts()).unwrap_err();
    assert!(err.to_string().contains("did you mean ADD"), "{err}");
}

#[test]
fn input_layout_shorthand_accepts_one_name() {
    for text in [
        "IN A AS F:HW\nOUT = RELU(A)\n",
        "IN A F:HW\nOUT = RELU(A)\n",
        "IN A: F:HW\nOUT = RELU(A)\n",
        "IN A F:[2,3]\nOUT = RELU(A)\n",
    ] {
        let bound = asm::assemble(text, &opts()).unwrap();
        assert_eq!(bound.inputs.len(), 1, "{text:?}");
        assert_eq!(bound.inputs[0].name, "A", "{text:?}");
        assert_eq!(
            bound.inputs[0].layout.as_deref(),
            Some(if text.contains("[2,3]") {
                "F:[2,3]"
            } else {
                "F:HW"
            }),
            "{text:?}"
        );
    }
}

#[test]
fn bad_in_name_names_the_as_form() {
    let err = asm::assemble("IN A, B F:HW\nOUT = ADD(A, B)\n", &opts()).unwrap_err();
    let msg = err.to_string();
    assert!(msg.contains("bad IN name"), "{msg}");
    assert!(msg.contains("IN NAME AS KIND:GEOM"), "{msg}");
}

#[test]
fn out_declaration_names_the_implicit_output_rule() {
    let err = asm::assemble("IN A AS F:HW\nOUT RES AS F:HW\n", &opts()).unwrap_err();
    let msg = err.to_string();
    assert!(msg.contains("OUT is not a declaration"), "{msg}");
    assert!(msg.contains("left of '='"), "{msg}");
    assert!(msg.contains("IN NAME AS KIND:GEOM"), "{msg}");
}

#[test]
fn alias_cannot_rebind_a_declared_input() {
    let text = "IN A AS F:SEQ\nIN B AS F:SEQ\nLET A = B\nOUT = ADD(A, B)\n";
    let err = asm::assemble(text, &opts()).unwrap_err();
    let msg = err.to_string();
    assert!(msg.contains("rebinds a declared stream"), "{msg}");
    assert!(msg.contains("LET 'A'"), "{msg}");
}

#[test]
fn constant_cannot_collide_with_an_input_or_alias() {
    let err =
        asm::assemble("IN A AS F:SEQ\nCONST A = 1.0\nOUT = ADD(A, A)\n", &opts()).unwrap_err();
    assert!(
        err.to_string().contains("rebinds a declared stream"),
        "{err}"
    );

    let err =
        asm::assemble("CONST A = 1.0\nIN A AS F:SEQ\nOUT = ADD(A, A)\n", &opts()).unwrap_err();
    assert!(
        err.to_string()
            .contains("collides with a previous constant"),
        "{err}"
    );
}

#[test]
fn reserved_generated_names_are_refused() {
    let err = asm::assemble("IN __expr1 AS F:SEQ\nOUT = RELU(__expr1)\n", &opts()).unwrap_err();
    assert!(err.to_string().contains("reserved '__'"), "{err}");

    let err = asm::assemble("IN A AS F:SEQ\n__expr1 = ADD(A, A)\n", &opts()).unwrap_err();
    assert!(err.to_string().contains("reserved '__'"), "{err}");
}

#[test]
fn t2_formal_requires_config_and_matches_t2_call_site() {
    let ok = "\
CONFIG t2 24
IN a AS T2:HW
DEF f(x AS T2:HW) -> (y)
y = MUL(x, x)
END
OUT = CALL f(a)
";
    let bound = asm::assemble(ok, &opts()).unwrap();
    assert_eq!(bound.instrs.len(), 1);

    let no_config = "\
DEF f(x AS T2:HW) -> (y)
y = MUL(x, x)
END
IN a AS T:HW
OUT = CALL f(a)
";
    let err = asm::assemble(no_config, &opts()).unwrap_err();
    assert!(err.to_string().contains("CONFIG t2"), "{err}");
}

#[test]
fn output_cannot_collide_with_an_alias() {
    let let_alias = "IN A AS F:SEQ\nLET B = A\nB = MUL(A, A)\nOUT = ADD(B, B)\n";
    let err = asm::assemble(let_alias, &opts()).unwrap_err();
    let msg = err.to_string();
    assert!(msg.contains("collides with a constant or alias"), "{msg}");

    let bare_alias = "IN A AS F:SEQ\nB = A\nB = MUL(A, A)\nOUT = ADD(B, B)\n";
    let err = asm::assemble(bare_alias, &opts()).unwrap_err();
    assert!(
        err.to_string()
            .contains("collides with a constant or alias"),
        "{err}"
    );
}

#[test]
fn concat_axis_zero_equal_rows_narrows() {
    let text = "CONFIG t2 24\nIN A AS T:[2,3]\nIN B AS T:[2,3]\nC = CONCAT(A, B, 0)\n";
    let report = asm::verify(text, &opts()).unwrap();
    assert!(report.errors.is_empty(), "{:?}", report.errors);
    assert_eq!(report.layouts.get("C").map(String::as_str), Some("T:[4,3]"));
}

#[test]
fn concat_axis_zero_unequal_rows_narrows() {
    let text = "CONFIG t2 24\nIN A AS T:[2,3]\nIN B AS T:[1,3]\nC = CONCAT(A, B, 0)\n";
    let report = asm::verify(text, &opts()).unwrap();
    assert!(report.errors.is_empty(), "{:?}", report.errors);
    assert_eq!(report.layouts.get("C").map(String::as_str), Some("T:[3,3]"));
}

#[test]
fn concat_axis_zero_width_mismatch_is_refused() {
    let text = "CONFIG t2 24\nIN A AS T:[2,3]\nIN B AS T:[1,4]\nC = CONCAT(A, B, 0)\n";
    let report = asm::verify(text, &opts()).unwrap();
    assert!(
        report.errors.iter().any(|e| e.contains("CONCAT geometry")),
        "{:?}",
        report.errors
    );
}

#[test]
fn slice_out_of_range_is_refused() {
    let text = "CONFIG t2 24\nIN A AS T:[2,3]\nC = SLICE(A, 1, 0, 4)\n";
    let report = asm::verify(text, &opts()).unwrap();
    assert!(
        report.errors.iter().any(|e| e.contains("SLICE geometry")),
        "{:?}",
        report.errors
    );
}

#[test]
fn concat_axis_one_still_verifies() {
    let text = "CONFIG t2 24\nIN A AS T:[2,3]\nIN B AS T:[2,3]\nC = CONCAT(A, B, 1)\n";
    let report = asm::verify(text, &opts()).unwrap();
    assert!(report.errors.is_empty(), "{:?}", report.errors);
}

#[test]
fn concat_kind_mismatch_is_refused() {
    let text = "CONFIG t2 24\nIN A AS T:[2,3]\nIN B AS I:[2,3]\nC = CONCAT(A, B, 1)\n";
    let report = asm::verify(text, &opts()).unwrap();
    assert!(!report.errors.is_empty());
}

#[test]
fn concat_axis_one_chains() {
    let text = "CONFIG t2 24\nIN A AS T:[2,3]\nIN B AS T:[2,3]\nC = CONCAT(A, B, 1)\nD = CONCAT(C, A, 1)\n";
    let report = asm::verify(text, &opts()).unwrap();
    assert!(report.errors.is_empty(), "{:?}", report.errors);
}

#[test]
fn config_widths_are_validated_at_assembly_time() {
    // `check` must be the first gate: these used to pass `check` and only fail
    // at `emit` (phi_core::t2::check_widths).
    for bad in [
        "CONFIG t2 0\nIN A AS T:4\n",
        "CONFIG t2 31\nIN A AS T:4\n",
        "CONFIG t2 abc\nIN A AS T:4\n",
        "CONFIG t2 24.5\nIN A AS T:4\n",
        "CONFIG bridge_f 13\nIN A AS F:4\n",
        "CONFIG bridge_f 63\nIN A AS F:4\n",
    ] {
        let e = asm::assemble(bad, &opts()).unwrap_err();
        assert!(e.to_string().contains("CONFIG"), "{bad:?} -> {e}");
    }
    for ok in [
        "CONFIG t2 1\nIN A AS T:4\n",
        "CONFIG t2 30\nIN A AS T:4\n",
        "CONFIG bridge_f 14\nIN A AS F:4\n",
        "CONFIG bridge_f 62\nIN A AS F:4\n",
    ] {
        asm::assemble(ok, &opts()).unwrap_or_else(|e| panic!("{ok:?} rejected: {e}"));
    }
}
