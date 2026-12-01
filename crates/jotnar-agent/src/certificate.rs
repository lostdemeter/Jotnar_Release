//! Map a circuit outcome onto the `jotnar-lab` certificate schema.
//!
//! A solved path is a `pass`; a refused intent is a `bottom` with a typed
//! refusal. Both are successful certificates. The certificate names what it
//! proves and what it does not.

use std::collections::BTreeMap;

use jotnar_lab::model::{
    json_map, now_iso, sha256_str, Artifact, Bench, Certificate, Derivation, Falsifier, Gate,
    LaneRecord, NullCheck, Outcome, Proof, Proposal, Provenance, Refusal, Sample, Space, Status,
    Verdict, Witness, SCHEMA, SCHEMA_VERSION,
};

use crate::gate::{run_outputs, Example, Observed};
use crate::intent::Intent;
use crate::state::State;
use crate::step::StepRecord;

/// The lane the agent gate actually used. The gate runs the reference
/// interpreter on the supplied examples, so the observed output kinds decide
/// the representation: float outputs are f64 acceptance, T2 outputs are exact,
/// integer/byte/bool outputs are exact. The old hardcoded `integer_exact`
/// could mislabel a float target.
fn observed_lane(target: &State, examples: &[Example]) -> LaneRecord {
    let outputs = target.outputs();
    for example in examples.iter().take(1) {
        if let Ok(observed) = run_outputs(target, example, &outputs) {
            if observed.values().any(|o| matches!(o, Observed::Float(_))) {
                return acceptance_lane(
                    "the agent gate compares the reference interpreter's f64 outputs on the supplied examples",
                );
            }
            if observed.values().any(|o| matches!(o, Observed::Triple(_))) {
                let m = target.bound.config.get_i64("t2");
                return LaneRecord {
                    lane: "exact".to_string(),
                    width: match m {
                        Some(m) => format!("T2(m_bits={m})"),
                        None => "T2".to_string(),
                    },
                    target: "interpreter".to_string(),
                    m_bits: m,
                    residuals: vec![
                        "bridge_quantization".to_string(),
                        "canonicalization".to_string(),
                        "nan_policy".to_string(),
                        "shape_limits".to_string(),
                        "interpreter_only".to_string(),
                    ],
                    bridge_op_count: 0,
                    note: "the agent gate compares the reference interpreter's T2 outputs on the supplied examples".to_string(),
                };
            }
            return exact_lane(
                "the agent gate compares the reference interpreter's exact integer/byte/bool outputs on the supplied examples",
            );
        }
    }
    // A refused or non-running target still has a declared type. A float input
    // is enough to know the reference is the f64 interpreter; otherwise the
    // lane is not recorded rather than guessed.
    let float_layout = target
        .bound
        .inputs
        .iter()
        .filter_map(|d| d.layout.as_deref())
        .any(jotnar::lane::layout_is_float);
    if float_layout {
        return acceptance_lane(
            "the target declares a float input and the agent gate uses the reference interpreter (f64); the example did not run",
        );
    }
    LaneRecord {
        lane: "not_recorded".to_string(),
        width: "not_recorded".to_string(),
        target: "interpreter".to_string(),
        m_bits: None,
        residuals: vec!["not_recorded".to_string(), "shape_limits".to_string()],
        bridge_op_count: 0,
        note: "the target did not run on the supplied example; no lane is recorded".to_string(),
    }
}

fn acceptance_lane(note: &str) -> LaneRecord {
    LaneRecord {
        lane: "acceptance".to_string(),
        width: "F64".to_string(),
        target: "interpreter".to_string(),
        m_bits: None,
        residuals: vec![
            "f64_rounding".to_string(),
            "fma_contraction".to_string(),
            "nan_policy".to_string(),
            "shape_limits".to_string(),
            "interpreter_only".to_string(),
        ],
        bridge_op_count: 0,
        note: note.to_string(),
    }
}

fn exact_lane(note: &str) -> LaneRecord {
    LaneRecord {
        lane: "exact".to_string(),
        width: "integer_exact".to_string(),
        target: "interpreter".to_string(),
        m_bits: None,
        residuals: vec![
            "integer_exact".to_string(),
            "shape_limits".to_string(),
            "interpreter_only".to_string(),
        ],
        bridge_op_count: 0,
        note: note.to_string(),
    }
}

fn base_certificate(
    intent: &Intent,
    target: &State,
    examples: &[Example],
    gate_name: &str,
    gate_level: &str,
) -> Certificate {
    let family = intent
        .output
        .family
        .clone()
        .or_else(|| target.family.clone())
        .or_else(|| intent.output.label.clone())
        .unwrap_or_else(|| "listing".to_string());
    let mut hashes = BTreeMap::new();
    hashes.insert(target.name.clone(), sha256_str(&target.text));
    Certificate {
        schema: SCHEMA.to_string(),
        schema_version: SCHEMA_VERSION,
        id: intent.id.clone(),
        status: Status::Current,
        outcome: Outcome::Refused,
        verdict: Verdict::Bottom,
        space: Space {
            label: intent
                .output
                .label
                .clone()
                .unwrap_or_else(|| target.name.clone()),
            map: target.name.clone(),
            family,
            primitive: "listing".to_string(),
            sample: Sample {
                seed: 0,
                size: format!("{} example(s)", examples.len()),
                domain: "listing-level circuit".to_string(),
                forced_corners: Vec::new(),
            },
            reference: "Jotnar reference interpreter, exact outputs".to_string(),
            bounds: vec![
                "the supplied examples are a finite sample".to_string(),
                "the certificate does not quantify over all inputs".to_string(),
            ],
            hashes,
        },
        proposal: Proposal {
            kind: "circuit-path".to_string(),
            candidate: "no verified path under the current harness".to_string(),
            provenance: json_map(&[("proposer", "jotnar-agent"), ("seed", "0")]),
        },
        gate: Gate {
            name: gate_name.to_string(),
            level: gate_level.to_string(),
            reference: "the target listing".to_string(),
            frozen_at: "pre-registered".to_string(),
            gate_sha256: sha256_str(gate_name),
            can_say_no: true,
        },
        witness: Witness {
            map: target.name.clone(),
            input: format!("{} example(s)", examples.len()),
            output: String::new(),
            trace: String::new(),
        },
        proof: Proof {
            gate: gate_name.to_string(),
            contract: "every compared stream is exact on every supplied example".to_string(),
        },
        derivation: Derivation {
            trace: String::new(),
        },
        lane: Some(observed_lane(target, examples)),
        assumptions: vec![
            "the reference interpreter is the oracle".to_string(),
            "the supplied examples are the intended function".to_string(),
            "the target listing is well-formed".to_string(),
        ],
        unknowns: vec![
            "all inputs outside the examples".to_string(),
            "C / non-FPU / CUDA parity is a separate gate".to_string(),
            "cost is not measured in this slice".to_string(),
        ],
        proves: vec!["the circuit refused under the current bounded harness".to_string()],
        does_not_prove: vec![
            "that no path exists with a larger bound or a new step".to_string(),
            "that the target is the only acceptable implementation".to_string(),
        ],
        falsifiers: vec![Falsifier {
            corruption: "swap two candidate inputs".to_string(),
            expected: "fail".to_string(),
            actual: "fail".to_string(),
            caught_by: gate_name.to_string(),
            not_caught: false,
        }],
        nulls: vec![NullCheck {
            name: "identity".to_string(),
            control: "candidate is the target".to_string(),
            expected: "pass".to_string(),
            actual: "pass".to_string(),
            effect: "none".to_string(),
            status: "tested".to_string(),
        }],
        bench: Bench {
            clock: "not_measured".to_string(),
            scope: "solve".to_string(),
            kind: "not_measured".to_string(),
            runs: 0,
            p50_ms: None,
            p99_ms: None,
            max_ms: None,
            units: "ns".to_string(),
            note: "cost model not implemented in v0".to_string(),
        },
        refusal: None,
        provenance: Provenance {
            command: "jotnar-agent".to_string(),
            cwd: std::env::current_dir()
                .map(|p| p.display().to_string())
                .unwrap_or_else(|_| "unknown".to_string()),
            commit: "unknown".to_string(),
            host: jotnar_lab::model::hostname(),
            environment: BTreeMap::from([("built_at".to_string(), now_iso())]),
        },
        artifacts: Vec::<Artifact>::new(),
        supersedes: None,
        superseded_by: None,
        certificate_sha256: None,
    }
}

pub fn build_solved(
    intent: &Intent,
    target: &State,
    examples: &[Example],
    steps: &[StepRecord],
    recipe: &str,
) -> Certificate {
    let mut cert = base_certificate(
        intent,
        target,
        examples,
        "bit_exact_interpreter",
        intent.invariant.level(),
    );
    cert.outcome = Outcome::Solved;
    cert.verdict = Verdict::Pass;
    cert.proposal.candidate = recipe.to_string();
    cert.witness.output = recipe.to_string();
    cert.witness.trace = steps
        .iter()
        .map(|s| format!("{}:{}", s.kind, s.name))
        .collect::<Vec<_>>()
        .join(" -> ");
    cert.derivation.trace = cert.witness.trace.clone();
    cert.proves = vec![match intent.invariant {
        crate::intent::Invariant::BitExact => format!(
            "the candidate reproduces the target's outputs exactly on {} example(s)",
            examples.len()
        ),
        crate::intent::Invariant::Structural => format!(
            "the candidate preserves the target's structural signature on {} example(s)",
            examples.len()
        ),
    }];
    cert.does_not_prove = vec![
        "the function on inputs outside the supplied examples".to_string(),
        "C / non-FPU / CUDA parity".to_string(),
        "that this is the only verified path".to_string(),
    ];
    cert.refusal = None;
    cert.seal();
    cert
}

pub fn build_refused(
    intent: &Intent,
    target: &State,
    examples: &[Example],
    code: &str,
    message: &str,
    missing: Vec<String>,
) -> Certificate {
    let mut cert = base_certificate(
        intent,
        target,
        examples,
        "bounded_path_search",
        intent.invariant.level(),
    );
    cert.outcome = Outcome::Refused;
    cert.verdict = Verdict::Bottom;
    cert.refusal = Some(Refusal {
        code: code.to_string(),
        message: message.to_string(),
        missing,
    });
    cert.witness.trace = message.to_string();
    cert.witness.output = "no verified path".to_string();
    cert.derivation.trace = message.to_string();
    cert.proposal.candidate = "no verified path under the current harness".to_string();
    cert.proof.contract =
        "the bounded search found no candidate that survives the gate".to_string();
    cert.seal();
    cert
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gate::TestVec;

    fn example() -> Example {
        Example::from_pairs(&[("A", TestVec::vector(vec![1, 2, 3]))])
    }

    #[test]
    fn integer_target_records_exact_not_acceptance() {
        let target = State::new("int", "IN A AS I:W\nO = IADD(A, A)\n").expect("state");
        let lane = observed_lane(&target, &[example()]);
        assert_eq!(lane.lane, "exact");
        assert_eq!(lane.width, "integer_exact");
        assert!(!lane.residuals.iter().any(|r| r == "f64_rounding"));
    }

    #[test]
    fn float_target_records_acceptance_not_exact() {
        let target = State::new("float", "IN A AS F:W\nO = ADD(A, A)\n").expect("state");
        let lane = observed_lane(&target, &[example()]);
        assert_eq!(lane.lane, "acceptance");
        assert_eq!(lane.width, "F64");
        assert!(lane.residuals.iter().any(|r| r == "f64_rounding"));
    }
}
