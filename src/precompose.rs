//! Whole-graph projection–weight precomposition ("precompose").
//!
//! ```text
//! M = OP(X, R);  Y = OP(M, W)   ->   Y = OP(X, RW),   RW = R * W
//! ```
//!
//! This is the compiler-level S1 fold from `docs/GEOMETRIC_DOWNCAST.md` §5: the
//! seedless projection `R` and the weight `W` are declared inputs, so the
//! optimizer needs their **values** (the build payload) to form `RW`. The fold
//! deletes the `(m,n)` intermediate and one matrix multiply, at the cost of a
//! stored `(k,p)` weight.
//!
//! Lanes:
//!
//! * `IMATMUL` — **exact**. The op is i64 wrapping arithmetic, i.e. `Z/2^64`,
//!   where matrix multiplication is associative and distributive; the folded
//!   graph is byte-identical. The pass still gates on byte parity, so a
//!   counterexample is a refusal, not a silent rewrite.
//! * `MATMUL` / `MATMUL_F16` — **acceptance**. Float reassociation changes
//!   rounding, so the caller must declare a bound (`bound`); every candidate is
//!   gated **against the original listing** (not the previous step), so the
//!   accepted graph's cumulative residual is bounded. Without a declared bound
//!   the float fold is skipped.
//!
//! Every applied fold adds a generated input (`PC{n}_RW`) to the listing and to
//! the fed payload; the caller must persist the extended payload next to the
//! reduced listing. A refusal leaves the graph and payload untouched.
//!
//! Preconditions, all declared rather than proved:
//!
//! * `R` and `W` are **constant weights**. The pass sees them as inputs; a
//!   caller that varies them between runs invalidates the fold. A `STATE`
//!   weight is refused (it changes between loop steps). The pass is
//!   single-run/value-sampled and is not loop-aware: repeat/break graphs are
//!   skipped.
//! * For the float lane, the bound is measured on the **supplied payload**
//!   (including its `X`), so a dummy `X` gives a vacuous gate. It is a sample
//!   bound, not a uniform bound over all activations.
//! * `R`/`W` may be F64 or F32 (mixed kinds are skipped); `MATMUL_F16` also
//!   folds, and the generated weight is added to `CONFIG half_inputs`. F16
//!   emission itself is CUDA/HIP-only; the CUDA/HIP f16 storage rounding is
//!   outside the interpreter gate.
//! * An acceptance bound below four ulps of the outputs is refused as not
//!   meaningful: a bound at the f64 rounding floor would certify noise.
//! * A weight named in `CONFIG serve_input`/`serve_inputs` is not folded: it is
//!   part of the external serving contract, and pruning it would leave
//!   `serve_output(s)` dangling.
//! * `IMATMUL` is exact under the op's wrapping `Z/2^64` arithmetic; the gate
//!   still checks byte parity and declines on a counterexample.

use std::collections::HashSet;
use std::fmt;

use ndarray::{ArrayD, IxDyn};
use serde_json::Value as Json;

use crate::asm::{self, AsmOptions};
use crate::downcast::{self, Lane};
use crate::error::Result;
use crate::ir::{BoundProgram, InDecl};
use crate::payload::Feeds;
use crate::value::Value as JValue;

#[derive(Clone, Debug, Default)]
pub struct Report {
    /// Folds applied.
    pub folded: usize,
    /// Exact (`IMATMUL`) folds among `folded`.
    pub exact: usize,
    /// Candidates the gate declined (float residual over the bound, or a
    /// counterexample to the exact claim).
    pub refused: usize,
    pub bound: Option<f64>,
    /// Worst residual among the **accepted** folds.
    pub max_abs: f64,
    /// Worst residual among the **refused** candidates (diagnostic; a refused
    /// candidate is over the bound by definition).
    pub refused_max_abs: f64,
    /// Generated input names still present in the final payload.
    pub added: Vec<String>,
    /// User-declared inputs the fold made dead.
    pub pruned: Vec<String>,
    /// Candidate-level skips (e.g. mixed R/W kinds).
    pub skipped: usize,
    /// Whole-pass skip reason (loop graph, level < 2, ...).
    pub skip_reason: Option<String>,
    /// Reason for the most recent refusal (e.g. a sub-ulp bound).
    pub refusal_reason: Option<String>,
}

impl fmt::Display for Report {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(reason) = &self.skip_reason {
            return write!(f, "precompose: skipped: {reason}");
        }
        write!(
            f,
            "precompose: folded {} (exact {}), refused {}",
            self.folded, self.exact, self.refused
        )?;
        if self.skipped > 0 {
            write!(f, ", skipped {}", self.skipped)?;
        }
        if let Some(b) = self.bound {
            write!(f, ", bound {b:.3e}")?;
        }
        if self.folded > 0 {
            write!(f, ", max|Δ| {:.3e}", self.max_abs)?;
        }
        if self.refused > 0 {
            write!(f, ", refused max|Δ| {:.3e}", self.refused_max_abs)?;
        }
        if !self.added.is_empty() {
            write!(f, ", new inputs {}", self.added.join(","))?;
        }
        if !self.pruned.is_empty() {
            write!(f, ", pruned inputs {}", self.pruned.join(","))?;
        }
        if let Some(reason) = &self.refusal_reason {
            write!(f, ", last refusal: {reason}")?;
        }
        Ok(())
    }
}

struct Fold {
    program: BoundProgram,
    feeds: Feeds,
    name: String,
    /// The inner op's output, used to skip a refused candidate on a rescan.
    inner: String,
    output: String,
    lane: Lane,
    pruned: Vec<String>,
}

/// Apply precomposition at `opt` level >= 2.
///
/// `feeds` is extended in place with every folded weight. Returns the (possibly
/// unchanged) listing text. `outputs` are the streams the gate compares; the
/// consumer's own output is always added.
pub fn apply(
    text: &str,
    asm_opts: &AsmOptions,
    feeds: &mut Feeds,
    outputs: &[String],
    level: u8,
    bound: Option<f64>,
) -> Result<(String, Report)> {
    let mut report = Report {
        bound,
        ..Report::default()
    };
    if let Some(b) = bound {
        if !b.is_finite() || b < 0.0 {
            return Err(crate::error::Error::runtime(format!(
                "precompose: bound must be finite and >= 0 (got {b})"
            )));
        }
    }
    if level < 2 {
        return Ok((text.to_string(), report));
    }
    let mut current = text.to_string();
    let original = current.clone();
    let mut program = asm::assemble(&current, asm_opts)?;
    if program
        .instrs
        .iter()
        .any(|i| i.is_repeat() || i.is_end() || i.is_break())
    {
        // The pass is single-run/value-sampled and not loop-aware; the general
        // optimizer refuses these graphs too.
        report.skip_reason = Some("repeat/break graphs are not optimized yet".to_string());
        return Ok((text.to_string(), report));
    }
    let original_inputs: HashSet<String> =
        program.inputs.iter().map(|d| d.name.clone()).collect();
    let mut refused: HashSet<String> = HashSet::new();
    // Every input the folds made dead (including generated intermediates), for
    // the sidecar cleanup. `report.pruned` only names user-declared inputs.
    let mut dead: Vec<String> = Vec::new();

    loop {
        let candidate = match try_fold(&program, feeds, outputs, bound, &refused, &mut report.skipped)? {
            Some(f) => f,
            None => break,
        };
        let reduced = crate::opt::serialize(&candidate.program);
        let mut ropts = asm_opts.clone();
        ropts.origin = Some("<precompose candidate>".to_string());
        asm::assemble(&reduced, &ropts)?;

        let mut targets = outputs.to_vec();
        if !targets.contains(&candidate.output) {
            targets.push(candidate.output.clone());
        }
        // Gate the *composition*: every candidate is compared with the
        // original listing, so the accepted graph's cumulative residual is
        // bounded, not just each step's. (A composition of certified parts is
        // not certified.)
        let gate = downcast::gate_check(
            &original,
            &reduced,
            asm_opts,
            &candidate.feeds,
            &targets,
            candidate.lane,
            bound,
        )?;
        let measured = gate["max_abs"].as_f64().unwrap_or(f64::INFINITY);
        if gate["passed"] == true {
            program = candidate.program;
            *feeds = candidate.feeds;
            current = reduced;
            report.folded += 1;
            if candidate.lane == Lane::Exact {
                report.exact += 1;
            }
            report.max_abs = report.max_abs.max(measured);
            report.added.push(candidate.name);
            dead.extend(candidate.pruned.iter().cloned());
            for name in candidate.pruned {
                if original_inputs.contains(&name) && !report.pruned.contains(&name) {
                    report.pruned.push(name);
                }
            }
        } else {
            // Decline this candidate and keep looking at the rest of the graph.
            refused.insert(candidate.inner);
            report.refused += 1;
            report.refused_max_abs = report.refused_max_abs.max(measured);
            report.refusal_reason = gate["reason"].as_str().map(str::to_string);
        }
    }

    if report.folded > 0 {
        asm::assemble(&current, asm_opts)?;
        // The extended payload is for the reduced artifact: drop every input
        // the folds made dead (user-declared weights and generated
        // intermediates consumed by a later fold).
        for name in &dead {
            feeds.remove(name);
        }
        // A generated weight that no longer exists is not a new input.
        report.added.retain(|n| feeds.contains_key(n));
    }
    Ok((current, report))
}

/// Find the first foldable `OP(OP(X,R),W)` whose operands are input weights.
fn try_fold(
    program: &BoundProgram,
    feeds: &Feeds,
    outputs: &[String],
    bound: Option<f64>,
    refused: &HashSet<String>,
    skipped: &mut usize,
) -> Result<Option<Fold>> {
    let inputs: HashSet<&str> = program.inputs.iter().map(|d| d.name.as_str()).collect();
    let states: HashSet<&str> = program.state.iter().map(String::as_str).collect();
    // A weight named as a serve input is part of the external serving contract;
    // pruning it would leave serve_output(s) dangling. Do not fold it.
    let mut serve_named: HashSet<&str> = HashSet::new();
    if let Some(n) = program.config.get("serve_input") {
        serve_named.insert(n.trim());
    }
    if let Some(list) = program.config.get("serve_inputs") {
        for n in list.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            serve_named.insert(n);
        }
    }
    for (i, inner) in program.instrs.iter().enumerate() {
        if inner.outs.len() != 1 || inner.args.len() != 2 {
            continue;
        }
        let lane = match inner.mn.as_str() {
            "IMATMUL" => Lane::Exact,
            "MATMUL" | "MATMUL_F16" => Lane::Acceptance,
            _ => continue,
        };
        if lane == Lane::Acceptance && bound.is_none() {
            // A float fold without a declared bound is not a claim.
            continue;
        }
        let x = &inner.args[0];
        let r = &inner.args[1];
        let m = &inner.outs[0];
        if refused.contains(m)
            || !inputs.contains(r.as_str())
            || !feeds.contains_key(r)
            || states.contains(r.as_str())
            || serve_named.contains(r.as_str())
            || outputs.contains(r)
            || outputs.contains(m)
        {
            continue;
        }
        let uses = program
            .instrs
            .iter()
            .filter(|ins| ins.args.iter().any(|a| a == m))
            .count();
        if uses != 1 {
            continue;
        }
        let (j, outer) = match program
            .instrs
            .iter()
            .enumerate()
            .find(|(_, ins)| ins.args.iter().any(|a| a == m))
        {
            Some(x) => x,
            None => continue,
        };
        if outer.mn != inner.mn || outer.args.len() != 2 || outer.args[0] != *m {
            continue;
        }
        let w = &outer.args[1];
        if !inputs.contains(w.as_str())
            || !feeds.contains_key(w)
            || states.contains(w.as_str())
            || serve_named.contains(w.as_str())
            || outputs.contains(w)
        {
            continue;
        }
        let output = outer.outs[0].clone();
        let r_name = r.clone();
        let w_name = w.clone();

        let (folded_value, layout) = match lane {
            Lane::Exact => {
                let (a, b) = match (feeds.get(r), feeds.get(w)) {
                    (Some(JValue::I64(a)), Some(JValue::I64(b))) => (a, b),
                    _ => continue,
                };
                if a.ndim() != 2 || b.ndim() != 2 {
                    continue;
                }
                let (k, n) = (a.shape()[0], a.shape()[1]);
                let (n2, p) = (b.shape()[0], b.shape()[1]);
                if n != n2 {
                    continue;
                }
                (JValue::I64(matmul_i64(a, b)), format!("I:[{k},{p}]"))
            }
            Lane::Acceptance => {
                // MATMUL promotes F32/F64 to F64 in the interpreter, so the
                // folded weight is computed in f64 and stored in the same kind
                // as R/W. F32 storage rounding is part of the gated residual.
                let (a, b, store_f32) = match (feeds.get(r), feeds.get(w)) {
                    (Some(JValue::F64(a)), Some(JValue::F64(b))) => {
                        (a.clone(), b.clone(), false)
                    }
                    (Some(JValue::F32(a)), Some(JValue::F32(b))) => (
                        a.mapv(|x| x as f64),
                        b.mapv(|x| x as f64),
                        true,
                    ),
                    _ => {
                        // Mixed R/W kinds (or a non-float kind) are visible as
                        // a skip, not silently indistinguishable from no match.
                        *skipped += 1;
                        continue;
                    }
                };
                if a.ndim() != 2 || b.ndim() != 2 {
                    continue;
                }
                let (k, n) = (a.shape()[0], a.shape()[1]);
                let (n2, p) = (b.shape()[0], b.shape()[1]);
                if n != n2 {
                    continue;
                }
                let rw = matmul_f64(&a, &b);
                let value = if store_f32 {
                    JValue::F32(rw.mapv(|x| x as f32))
                } else {
                    JValue::F64(rw)
                };
                (value, format!("F:[{k},{p}]"))
            }
        };

        let mut used: HashSet<String> = program.inputs.iter().map(|d| d.name.clone()).collect();
        for ins in &program.instrs {
            used.extend(ins.outs.iter().cloned());
            used.extend(ins.args.iter().cloned());
        }
        let mut n = 0usize;
        let name = loop {
            let candidate = format!("PC{n}_RW");
            if !used.contains(&candidate) && !feeds.contains_key(&candidate) {
                break candidate;
            }
            n += 1;
        };

        let mut program = program.clone();
        program.inputs.push(InDecl {
            name: name.clone(),
            layout: Some(layout),
        });
        program.instrs[j].args = vec![x.clone(), name.clone()];
        program.instrs.remove(i);
        if inner.mn == "MATMUL_F16" {
            // The CUDA/HIP emitters require a MATMUL_F16 weight in
            // CONFIG half_inputs; the generated folded weight inherits it.
            let list = program
                .config
                .get("half_inputs")
                .map(str::to_string)
                .unwrap_or_default();
            let mut names: Vec<&str> = list
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .collect();
            if !names.contains(&name.as_str()) {
                names.push(&name);
            }
            program.config.insert("half_inputs", names.join(","));
        }
        let pruned = prune_inputs(&mut program, &[r_name.as_str(), w_name.as_str()]);
        let mut feeds = feeds.clone();
        feeds.insert(name.clone(), folded_value);
        return Ok(Some(Fold {
            program,
            feeds,
            name,
            inner: m.clone(),
            output,
            lane,
            pruned,
        }));
    }
    Ok(None)
}

/// Remove IN declarations that no instruction uses. Also drops them from the
/// input-list CONFIG keys (`half_inputs`, `ipc_share`, `serve_inputs`) and from
/// Remove only the named inputs if the fold made them dead (unused and not
/// state). Also drop them from the input-list CONFIG keys (`half_inputs`,
/// `ipc_share`, `serve_inputs`) — removing the key entirely when the list
/// becomes empty, since `CONFIG key` with no value cannot be re-parsed — and
/// from dead SCALE tags.
fn prune_inputs(program: &mut BoundProgram, names: &[&str]) -> Vec<String> {
    let used: HashSet<String> = program
        .instrs
        .iter()
        .flat_map(|i| i.args.iter().cloned())
        .collect();
    let state: HashSet<String> = program.state.iter().cloned().collect();
    let mut keep = Vec::with_capacity(program.inputs.len());
    let mut pruned = Vec::new();
    for d in &program.inputs {
        let dead = names.iter().any(|n| *n == d.name)
            && !used.contains(&d.name)
            && !state.contains(&d.name);
        keep.push(!dead);
        if dead {
            pruned.push(d.name.clone());
        }
    }
    if pruned.is_empty() {
        return pruned;
    }
    let mut i = 0;
    program.inputs.retain(|_| {
        let k = keep[i];
        i += 1;
        k
    });
    for key in ["half_inputs", "ipc_share", "serve_inputs"] {
        let Some(list) = program.config.get(key).map(str::to_string) else {
            continue;
        };
        let kept: Vec<&str> = list
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty() && !pruned.iter().any(|p| p.as_str() == *s))
            .collect();
        if kept.is_empty() {
            program.config.remove(key);
        } else {
            program.config.insert(key, kept.join(","));
        }
    }
    program
        .scales
        .retain(|name, _| !pruned.iter().any(|p| p.as_str() == name.as_str()));
    pruned
}

fn matmul_i64(a: &ArrayD<i64>, b: &ArrayD<i64>) -> ArrayD<i64> {
    let (m, k) = (a.shape()[0], a.shape()[1]);
    let (_, n) = (b.shape()[0], b.shape()[1]);
    let mut out = ArrayD::from_elem(IxDyn(&[m, n]), 0i64);
    for i in 0..m {
        for j in 0..n {
            let mut acc: i64 = 0;
            for t in 0..k {
                acc = acc.wrapping_add(a[[i, t]].wrapping_mul(b[[t, j]]));
            }
            out[[i, j]] = acc;
        }
    }
    out
}

fn matmul_f64(a: &ArrayD<f64>, b: &ArrayD<f64>) -> ArrayD<f64> {
    let (m, k) = (a.shape()[0], a.shape()[1]);
    let (_, n) = (b.shape()[0], b.shape()[1]);
    let mut out = ArrayD::from_elem(IxDyn(&[m, n]), 0.0f64);
    for i in 0..m {
        for j in 0..n {
            let mut acc = 0.0f64;
            for t in 0..k {
                acc += a[[i, t]] * b[[t, j]];
            }
            out[[i, j]] = acc;
        }
    }
    out
}

/// JSON view for a caller that wants to report or persist the result.
pub fn report_json(report: &Report) -> Json {
    serde_json::json!({
        "folded": report.folded,
        "exact": report.exact,
        "refused": report.refused,
        "bound": report.bound,
        "max_abs": report.max_abs,
        "refused_max_abs": report.refused_max_abs,
        "added": report.added,
        "pruned": report.pruned,
        "skipped": report.skipped,
        "skip_reason": report.skip_reason,
        "refusal_reason": report.refusal_reason,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn opts() -> AsmOptions {
        AsmOptions::new(".")
    }

    fn feeds(v: Json) -> Feeds {
        crate::payload::feeds_from_json(&v).unwrap()
    }

    fn i64_value(text: &str, feeds: &Feeds, name: &str) -> i64 {
        let out = crate::runtime::run_text(text, &opts(), feeds).unwrap();
        match out.get(name) {
            Some(JValue::I64(a)) => a.iter().next().copied().unwrap(),
            other => panic!("expected I64 {name}, got {other:?}"),
        }
    }

    #[test]
    fn imatmul_fold_is_exact_and_removes_the_intermediate() {
        let text = "IN X AS I:1x2\nIN R AS I:2x3\nIN W AS I:3x1\nM = IMATMUL(X, R)\nY = IMATMUL(M, W)\n";
        let mut f = feeds(serde_json::json!({"streams": {
            "X": {"kind": "I", "shape": [1, 2], "data": [1, 2]},
            "R": {"kind": "I", "shape": [2, 3], "data": [1, 2, 3, 4, 5, 6]},
            "W": {"kind": "I", "shape": [3, 1], "data": [1, 1, 1]}
        }}));
        let before = i64_value(text, &f, "Y");
        let (reduced, report) = apply(text, &opts(), &mut f, &["Y".into()], 2, None).unwrap();
        assert_eq!(report.folded, 1, "{report}");
        assert_eq!(report.exact, 1, "{report}");
        assert_eq!(report.added, vec!["PC0_RW".to_string()]);
        assert_eq!(report.pruned, vec!["R".to_string(), "W".to_string()]);
        assert!(reduced.contains("IN PC0_RW AS I:[2,1]"), "{reduced}");
        assert!(reduced.contains("Y = IMATMUL(X, PC0_RW)"), "{reduced}");
        assert!(!reduced.contains("M = IMATMUL"), "{reduced}");
        assert!(!reduced.contains("IN R AS"), "{reduced}");
        assert!(!reduced.contains("IN W AS"), "{reduced}");
        assert_eq!(i64_value(&reduced, &f, "Y"), before);
    }

    #[test]
    fn float_fold_needs_a_bound_and_the_bound_can_say_no() {
        let text = "IN X AS F:1x2\nIN R AS F:2x2\nIN W AS F:2x1\nM = MATMUL(X, R)\nY = MATMUL(M, W)\n";
        let base = feeds(serde_json::json!({"streams": {
            "X": {"kind": "F", "shape": [1, 2], "data": [0.1, 0.1]},
            "R": {"kind": "F", "shape": [2, 2], "data": [0.1, 0.1, 0.1, 0.1]},
            "W": {"kind": "F", "shape": [2, 1], "data": [0.1, 0.3]}
        }}));

        // No bound: not a claim, so no fold.
        let mut f = base.clone();
        let (reduced, report) = apply(text, &opts(), &mut f, &["Y".into()], 2, None).unwrap();
        assert_eq!(report.folded, 0, "{report}");
        assert_eq!(report.refused, 0, "{report}");
        assert_eq!(reduced, text);

        // A sub-ulp bound is not a gate: the pass refuses before measuring.
        let mut f = base.clone();
        let (_, report) = apply(text, &opts(), &mut f, &["Y".into()], 2, Some(0.0)).unwrap();
        assert_eq!(report.folded, 0, "{report}");
        assert_eq!(report.refused, 1, "{report}");
        assert_eq!(report.refused_max_abs, 0.0, "{report}");

        // A meaningful bound with a real residual (overflow: the folded weight
        // is Inf, the original is finite) must be refused with the measured
        // residual, not just the floor.
        let overflow = feeds(serde_json::json!({"streams": {
            "X": {"kind": "F", "shape": [1, 2], "data": [1e-200, 1e-200]},
            "R": {"kind": "F", "shape": [2, 2], "data": [1e200, 0.0, 0.0, 1e200]},
            "W": {"kind": "F", "shape": [2, 1], "data": [1e200, 1e200]}
        }}));
        let mut f = overflow.clone();
        let (_, report) = apply(text, &opts(), &mut f, &["Y".into()], 2, Some(1e190)).unwrap();
        assert_eq!(report.folded, 0, "{report}");
        assert_eq!(report.refused, 1, "{report}");
        assert!(report.refused_max_abs.is_infinite(), "{report}");

        // A loose declared bound accepts it and records the measured residual.
        let mut f = base.clone();
        let (reduced, report) =
            apply(text, &opts(), &mut f, &["Y".into()], 2, Some(1e-15)).unwrap();
        assert_eq!(report.folded, 1, "{report}");
        assert_eq!(report.exact, 0, "{report}");
        assert!(report.max_abs > 0.0 && report.max_abs <= 1e-15, "{report}");
        assert!(reduced.contains("Y = MATMUL(X, PC0_RW)"), "{reduced}");
        assert!(reduced.contains("IN PC0_RW AS F:[2,1]"), "{reduced}");
        assert!(!reduced.contains("IN R AS"), "{reduced}");
        assert!(!reduced.contains("IN W AS"), "{reduced}");
    }

    #[test]
    fn a_shared_intermediate_is_not_folded() {
        let text = "IN X AS F:1x2\nIN R AS F:2x2\nIN W AS F:2x1\nM = MATMUL(X, R)\nY = MATMUL(M, W)\nZ = ADD(M, M)\n";
        let mut f = feeds(serde_json::json!({"streams": {
            "X": {"kind": "F", "shape": [1, 2], "data": [1.0, 2.0]},
            "R": {"kind": "F", "shape": [2, 2], "data": [1.0, 0.0, 0.0, 1.0]},
            "W": {"kind": "F", "shape": [2, 1], "data": [1.0, 1.0]}
        }}));
        let (reduced, report) =
            apply(text, &opts(), &mut f, &["Y".into(), "Z".into()], 2, Some(1.0)).unwrap();
        assert_eq!(report.folded, 0, "{report}");
        assert_eq!(reduced, text);
    }

    #[test]
    fn level_one_does_not_fold() {
        let text = "IN X AS I:1x2\nIN R AS I:2x1\nIN W AS I:1x1\nM = IMATMUL(X, R)\nY = IMATMUL(M, W)\n";
        let mut f = feeds(serde_json::json!({"streams": {
            "X": {"kind": "I", "shape": [1, 2], "data": [1, 2]},
            "R": {"kind": "I", "shape": [2, 1], "data": [1, 1]},
            "W": {"kind": "I", "shape": [1, 1], "data": [1]}
        }}));
        let (reduced, report) = apply(text, &opts(), &mut f, &["Y".into()], 1, None).unwrap();
        assert_eq!(report.folded, 0);
        assert_eq!(reduced, text);
    }
}

#[cfg(test)]
mod regression_tests {
    use super::*;

    fn opts() -> AsmOptions {
        AsmOptions::new(".")
    }

    fn feeds(v: Json) -> Feeds {
        crate::payload::feeds_from_json(&v).unwrap()
    }

    fn i_feed() -> Json {
        serde_json::json!({"streams": {
            "X": {"kind": "I", "shape": [1, 2], "data": [1, 2]},
            "R": {"kind": "I", "shape": [2, 2], "data": [1, 2, 3, 4]},
            "W": {"kind": "I", "shape": [2, 1], "data": [1, 1]}
        }})
    }

    #[test]
    fn an_emptied_config_list_is_removed_not_emitted_blank() {
        let text = "CONFIG half_inputs R,W\nCONFIG ipc_share R,W\nIN X AS I:1x2\nIN R AS I:2x2\nIN W AS I:2x1\nM = IMATMUL(X, R)\nY = IMATMUL(M, W)\n";
        let mut f = feeds(i_feed());
        let (reduced, report) = apply(text, &opts(), &mut f, &["Y".into()], 2, None).unwrap();
        assert_eq!(report.folded, 1, "{report}");
        for key in ["half_inputs", "ipc_share"] {
            assert!(!reduced.contains(key), "{key} survived as a blank CONFIG: {reduced}");
        }
        opts(); // keep the helper used
        crate::asm::assemble(&reduced, &opts()).expect("reduced listing must assemble");
    }

    #[test]
    fn a_serve_named_weight_blocks_the_fold() {
        // serve_input(s) is the external serving contract; pruning it would
        // leave serve_output(s) dangling, so the weight is not folded.
        for cfg in ["CONFIG serve_input R\n", "CONFIG serve_inputs R,W\n"] {
            let text = format!("{cfg}IN X AS I:1x2\nIN R AS I:2x2\nIN W AS I:2x1\nM = IMATMUL(X, R)\nY = IMATMUL(M, W)\n");
            let mut f = feeds(i_feed());
            let (reduced, report) = apply(&text, &opts(), &mut f, &["Y".into()], 2, None).unwrap();
            assert_eq!(report.folded, 0, "{cfg}: {report}");
            assert_eq!(reduced, text, "{cfg}");
        }
    }

    #[test]
    fn a_state_weight_is_not_folded() {
        let text = "STATE R\nIN X AS I:1x2\nIN R AS I:2x2\nIN W AS I:2x1\nM = IMATMUL(X, R)\nY = IMATMUL(M, W)\nR = IADD(R, R)\n";
        let mut f = feeds(i_feed());
        let (reduced, report) = apply(text, &opts(), &mut f, &["Y".into()], 2, None).unwrap();
        assert_eq!(report.folded, 0, "{report}");
        assert_eq!(reduced, text);
    }

    #[test]
    fn a_repeat_graph_is_skipped() {
        let text = "IN X AS I:1x2\nIN R AS I:2x2\nIN W AS I:2x1\nIN LIMIT AS I:1\nREPEAT LIMIT\n  M = IMATMUL(X, R)\n  Y = IMATMUL(M, W)\nEND\n";
        let mut f = feeds(serde_json::json!({"streams": {
            "X": {"kind": "I", "shape": [1, 2], "data": [1, 2]},
            "R": {"kind": "I", "shape": [2, 2], "data": [1, 2, 3, 4]},
            "W": {"kind": "I", "shape": [2, 1], "data": [1, 1]},
            "LIMIT": {"kind": "I", "shape": [1], "data": [2]}
        }}));
        let (reduced, report) = apply(text, &opts(), &mut f, &["Y".into()], 2, None).unwrap();
        assert_eq!(report.folded, 0, "{report}");
        assert!(report.skip_reason.is_some(), "{report}");
        assert_eq!(reduced, text);
    }

    #[test]
    fn only_the_folded_weights_are_pruned() {
        let text = "IN X AS I:1x2\nIN R AS I:2x2\nIN W AS I:2x1\nIN V AS I:1x1\nM = IMATMUL(X, R)\nY = IMATMUL(M, W)\n";
        let mut f = feeds(serde_json::json!({"streams": {
            "X": {"kind": "I", "shape": [1, 2], "data": [1, 2]},
            "R": {"kind": "I", "shape": [2, 2], "data": [1, 2, 3, 4]},
            "W": {"kind": "I", "shape": [2, 1], "data": [1, 1]},
            "V": {"kind": "I", "shape": [1, 1], "data": [7]}
        }}));
        let (reduced, report) = apply(text, &opts(), &mut f, &["Y".into()], 2, None).unwrap();
        assert_eq!(report.pruned, vec!["R".to_string(), "W".to_string()]);
        assert!(reduced.contains("IN V AS I:1x1"), "{reduced}");
        assert!(f.contains_key("V"), "unrelated payload stream must survive");
    }

    #[test]
    fn a_weight_requested_as_an_output_blocks_the_fold() {
        let text = "IN X AS I:1x2\nIN R AS I:2x2\nIN W AS I:2x1\nM = IMATMUL(X, R)\nY = IMATMUL(M, W)\n";
        let mut f = feeds(i_feed());
        let (reduced, report) =
            apply(text, &opts(), &mut f, &["Y".into(), "R".into()], 2, None).unwrap();
        assert_eq!(report.folded, 0, "{report}");
        assert_eq!(reduced, text);
    }

    #[test]
    fn the_report_separates_accepted_and_refused_residuals() {
        let text = "IN X AS I:1x2\nIN R AS I:2x2\nIN W AS I:2x1\nIN U AS F:1x2\nIN P AS F:2x2\nIN Q AS F:2x1\nM = IMATMUL(X, R)\nY1 = IMATMUL(M, W)\nN = MATMUL(U, P)\nY2 = MATMUL(N, Q)\n";
        let mut f = feeds(serde_json::json!({"streams": {
            "X": {"kind": "I", "shape": [1, 2], "data": [1, 2]},
            "R": {"kind": "I", "shape": [2, 2], "data": [1, 2, 3, 4]},
            "W": {"kind": "I", "shape": [2, 1], "data": [1, 1]},
            "U": {"kind": "F", "shape": [1, 2], "data": [1e-200, 1e-200]},
            "P": {"kind": "F", "shape": [2, 2], "data": [1e200, 0.0, 0.0, 1e200]},
            "Q": {"kind": "F", "shape": [2, 1], "data": [1e200, 1e200]}
        }}));
        let (_, report) =
            apply(text, &opts(), &mut f, &["Y1".into(), "Y2".into()], 2, Some(1e190)).unwrap();
        assert_eq!(report.folded, 1, "{report}");
        assert_eq!(report.exact, 1, "{report}");
        assert_eq!(report.refused, 1, "{report}");
        assert_eq!(report.max_abs, 0.0, "{report}");
        assert!(report.refused_max_abs.is_infinite(), "{report}");
    }
}

#[cfg(test)]
mod kind_tests {
    use super::*;

    fn opts() -> AsmOptions {
        AsmOptions::new(".")
    }

    fn feeds(v: Json) -> Feeds {
        crate::payload::feeds_from_json(&v).unwrap()
    }

    #[test]
    fn f32_matmul_fold_is_gated_and_keeps_the_kind() {
        let text = "IN X AS F:1x2\nIN R AS F:2x2\nIN W AS F:2x1\nM = MATMUL(X, R)\nY = MATMUL(M, W)\n";
        let mut f = feeds(serde_json::json!({"streams": {
            "X": {"kind": "F32", "shape": [1, 2], "data": [0.1, 0.1]},
            "R": {"kind": "F32", "shape": [2, 2], "data": [0.1, 0.1, 0.1, 0.1]},
            "W": {"kind": "F32", "shape": [2, 1], "data": [0.1, 0.3]}
        }}));
        let f0 = f.clone();
        let (reduced, report) =
            apply(text, &opts(), &mut f, &["Y".into()], 2, Some(1e-3)).unwrap();
        assert_eq!(report.folded, 1, "{report}");
        assert!(reduced.contains("IN PC0_RW AS F:[2,1]"), "{reduced}");
        match f.get("PC0_RW") {
            Some(JValue::F32(_)) => {}
            other => panic!("expected an F32 folded weight, got {other:?}"),
        }
        crate::asm::assemble(&reduced, &opts()).expect("reduced must assemble");
        // The F32 storage rounding is inside the measured residual. The gate
        // needs both the original weights and the folded one.
        let mut gp = f.clone();
        for (k, v) in &f0 {
            gp.entry(k.clone()).or_insert_with(|| v.clone());
        }
        let g = downcast_gate(text, &reduced, &gp);
        assert_eq!(g["passed"], true, "{g}");
    }

    fn downcast_gate(original: &str, reduced: &str, feeds: &Feeds) -> Json {
        downcast::gate_check(
            original,
            reduced,
            &opts(),
            feeds,
            &["Y".into()],
            Lane::Acceptance,
            Some(1e-3),
        )
        .unwrap()
    }

    #[test]
    fn matmul_f16_registers_the_folded_weight_as_half() {
        let text = "CONFIG half_inputs R,W\nIN X AS F:1x2\nIN R AS F:2x2\nIN W AS F:2x1\nM = MATMUL_F16(X, R)\nY = MATMUL_F16(M, W)\n";
        let mut f = feeds(serde_json::json!({"streams": {
            "X": {"kind": "F32", "shape": [1, 2], "data": [1.0, 2.0]},
            "R": {"kind": "F32", "shape": [2, 2], "data": [0.5, 0.0, 0.0, 0.5]},
            "W": {"kind": "F32", "shape": [2, 1], "data": [1.0, 1.0]}
        }}));
        let (reduced, report) =
            apply(text, &opts(), &mut f, &["Y".into()], 2, Some(1e-3)).unwrap();
        assert_eq!(report.folded, 1, "{report}");
        assert!(
            reduced.contains("CONFIG half_inputs PC0_RW"),
            "generated weight must be half-listed: {reduced}"
        );
        assert!(!reduced.contains("half_inputs R,W"), "{reduced}");
        assert!(reduced.contains("Y = MATMUL_F16(X, PC0_RW)"), "{reduced}");
        crate::asm::assemble(&reduced, &opts()).expect("reduced must assemble");
    }
}

#[cfg(test)]
mod composition_tests {
    use super::*;

    fn opts() -> AsmOptions {
        AsmOptions::new(".")
    }

    fn feeds(v: Json) -> Feeds {
        crate::payload::feeds_from_json(&v).unwrap()
    }

    // The reported reproducer: a 3-matmul chain whose per-step residual is
    // below 6.66e-16 but whose two-fold composition is 8.88e-16.
    fn case() -> ( &'static str, Json ) {
        let text = "IN X AS F:1x3\nIN R1 AS F:3x3\nIN R2 AS F:3x3\nIN R3 AS F:3x3\nM1 = MATMUL(X, R1)\nM2 = MATMUL(M1, R2)\nY = MATMUL(M2, R3)\n";
        let payload = serde_json::json!({"streams":{
            "X":{"kind":"F64","shape":[1,3],"data":[-0.26705216894187694,0.7063895322572766,-0.3846068147112756]},
            "R1":{"kind":"F64","shape":[3,3],"data":[0.9000817112320803,0.5643451296847755,-1.1726449936648313,1.4455919954532441,0.21242712837694047,0.730048820546265,1.2617719358489972,-0.9747583323013593,-0.08473721062979711]},
            "R2":{"kind":"F64","shape":[3,3],"data":[-0.8216979687446299,-0.9423727322045078,0.26597954616759883,0.3397911075270968,1.3314034936167187,1.3855406418634504,-0.021358303443520313,-0.837064725742036,3.2006894162813992]},
            "R3":{"kind":"F64","shape":[3,3],"data":[2.1478824372684033,-0.1066647719360443,-0.9301549437927054,-0.4236743688132561,0.2809610458129779,1.1315512191882606,0.9693832320769645,0.43541520455856003,-0.2471257314529981]}}});
        (text, payload)
    }

    fn composition_gate(text: &str, reduced: &str, after: &Feeds, before: &Feeds, bound: f64) -> Json {
        let mut gp = after.clone();
        for (k, v) in before {
            gp.entry(k.clone()).or_insert_with(|| v.clone());
        }
        downcast::gate_check(
            text,
            reduced,
            &opts(),
            &gp,
            &["Y".to_string()],
            Lane::Acceptance,
            Some(bound),
        )
        .unwrap()
    }

    #[test]
    fn a_multi_fold_composition_is_gated_against_the_original() {
        let (text, payload) = case();
        let before = feeds(payload);

        // A bound below one ulp of the output is not a gate: it is refused
        // rather than certified on a rounding coincidence.
        let sub_ulp = 6.661338147750939e-16;
        let mut f = before.clone();
        let (reduced, report) =
            apply(text, &opts(), &mut f, &["Y".into()], 2, Some(sub_ulp)).unwrap();
        assert_eq!(report.folded, 0, "{report}");
        assert!(report.refused >= 1, "{report}");
        assert_eq!(reduced, text);

        // A meaningful bound: both folds apply and the *composition* is gated
        // against the original listing.
        let mut f = before.clone();
        let (reduced, report) = apply(text, &opts(), &mut f, &["Y".into()], 2, Some(1e-12)).unwrap();
        assert_eq!(report.folded, 2, "{report}");
        let g = composition_gate(text, &reduced, &f, &before, 1e-12);
        assert_eq!(g["passed"], true, "{g}");
        assert!(g["max_abs"].as_f64().unwrap() <= 1e-12, "{g}");
    }
}

#[cfg(test)]
mod mixed_kind_tests {
    use super::*;

    #[test]
    fn mixed_rw_kinds_are_reported_as_a_skip() {
        let text = "IN X AS F:1x2\nIN R AS F:2x2\nIN W AS F:2x1\nM = MATMUL(X, R)\nY = MATMUL(M, W)\n";
        let mut f = crate::payload::feeds_from_json(&serde_json::json!({"streams": {
            "X": {"kind": "F", "shape": [1, 2], "data": [1.0, 2.0]},
            "R": {"kind": "F32", "shape": [2, 2], "data": [1.0, 2.0, 3.0, 4.0]},
            "W": {"kind": "F", "shape": [2, 1], "data": [1.0, 1.0]}
        }}))
        .unwrap();
        let (reduced, report) =
            apply(text, &AsmOptions::new("."), &mut f, &["Y".into()], 2, Some(1e-3)).unwrap();
        assert_eq!(report.folded, 0, "{report}");
        assert_eq!(report.skipped, 1, "{report}");
        assert_eq!(reduced, text);
    }
}
