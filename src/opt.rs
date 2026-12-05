//! Conservative graph optimizations for Jotnar listings.
//!
//! The optimizer is text-to-text so every backend sees the same reduced
//! graph. It only applies rewrites that are safe without a numeric model:
//!
//! * DCE removes instructions whose outputs are unused and whose op is pure.
//! * CSE merges identical pure, single-output instructions.
//! * Double `TRANSPOSE` is eliminated (`T(T(X)) = X`).
//! * `MATMUL` + a 1-D broadcast bias becomes `MATMUL_BIAS`.
//!
//! Float reassociation is deliberately not attempted here.

use std::collections::{HashMap, HashSet};
use std::fmt;

use crate::asm::{self, AsmOptions};
use crate::error::{Error, Result};
use crate::ir::{BoundInstr, BoundProgram};

#[derive(Clone, Debug, Default)]
pub struct OptReport {
    pub level: u8,
    pub before: usize,
    pub after: usize,
    pub dce: usize,
    pub cse: usize,
    pub double_transpose: usize,
    pub matmul_bias: usize,
    pub transpose_matmul: usize,
    pub head_rope: usize,
    pub skipped: Option<String>,
}

impl fmt::Display for OptReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(reason) = &self.skipped {
            return write!(f, "opt={} skipped: {reason}", self.level);
        }
        write!(
            f,
            "opt={} instructions {} -> {} (dce {}, cse {}, transpose {}, transpose_matmul {}, head_rope {}, matmul_bias {})",
            self.level,
            self.before,
            self.after,
            self.dce,
            self.cse,
            self.double_transpose,
            self.transpose_matmul,
            self.head_rope,
            self.matmul_bias
        )
    }
}

/// Optimize a listing and return the reduced text plus a report.
pub fn optimize_text(
    text: &str,
    asm_opts: &AsmOptions,
    level: u8,
    outputs: &[String],
) -> Result<(String, OptReport)> {
    let mut program = asm::assemble(text, asm_opts)?;
    let before = program.instrs.len();
    let mut report = OptReport {
        level,
        before,
        after: before,
        ..OptReport::default()
    };
    if level == 0 {
        return Ok((text.to_string(), report));
    }
    if !program.state.is_empty() {
        report.skipped = Some("state streams are not optimized yet".into());
        return Ok((text.to_string(), report));
    }
    if program
        .instrs
        .iter()
        .any(|i| i.is_repeat() || i.is_end() || i.is_break())
    {
        report.skipped = Some("repeat/break graphs are not optimized yet".into());
        return Ok((text.to_string(), report));
    }

    // Level 1: canonical cleanup.
    report.dce += dce(&mut program, outputs);
    report.double_transpose += eliminate_double_transpose(&mut program, outputs);
    // These rewrites target the F lane. T2 has its own ROTARY/MATMUL paths.
    let has_t2 = program.config.get("t2").is_some();
    if !has_t2 {
        report.transpose_matmul += fuse_transpose_matmul(&mut program, outputs);
        report.head_rope += fuse_head_rope(&mut program, outputs);
    }
    report.cse += cse(&mut program, outputs);
    report.dce += dce(&mut program, outputs);

    // Level 2: local algebraic fusion.
    if level >= 2 {
        if !has_t2 {
            report.matmul_bias += fuse_matmul_bias(&mut program, outputs);
        }
        report.cse += cse(&mut program, outputs);
        report.dce += dce(&mut program, outputs);
    }

    let reduced = serialize(&program);
    // The reduced text must still assemble; otherwise the pass is a bug.
    asm::assemble(&reduced, asm_opts)?;
    report.after = program.instrs.len();
    Ok((reduced, report))
}

fn is_pure(mn: &str) -> bool {
    matches!(
        mn,
        "ADD"
            | "SUB"
            | "MUL"
            | "DIV"
            | "NEG"
            | "ABS"
            | "SQUARE"
            | "SQRT"
            | "EXP"
            | "LOG"
            | "SIN"
            | "COS"
            | "TANH"
            | "MATMUL"
            | "MATMUL_F16"
            | "MATMUL_T"
            | "MATMUL_BIAS"
            | "MATMUL_BIAS_RESIDUAL"
            | "MATMUL_BIAS_GELU"
            | "BATCH_MATMUL"
            | "IMATMUL"
            | "IADD"
            | "ISUB"
            | "IMUL"
            | "IDIVU"
            | "IMODU"
            | "ISHL"
            | "ISHR"
            | "RMSNORM"
            | "LAYERNORM"
            | "ROTARY"
            | "ROPE"
            | "SOFTMAX"
            | "SOFTMAX_WIDE"
            | "SILU"
            | "GELU"
            | "RELU"
            | "SWIGLU"
            | "SELF_ATTN"
            | "ATTN"
            | "LINEAR_ATTN"
            | "CONCAT"
            | "SLICE"
            | "TRANSPOSE"
            | "RESHAPE2"
            | "RESHAPE3"
            | "GATHER"
            | "SELECT"
            | "GT"
            | "LT"
            | "LE"
            | "GE"
            | "EQ"
            | "NE"
            | "ARGMAX"
            | "TOPK"
            | "SUM"
            | "MEAN"
            | "T2CONST"
            | "T2IDX"
            | "I2F"
            | "F2I"
            | "T2I"
    )
}

fn dce(program: &mut BoundProgram, outputs: &[String]) -> usize {
    let mut live: HashSet<String> = outputs.iter().cloned().collect();
    live.extend(program.state.iter().cloned());
    let mut keep = vec![false; program.instrs.len()];
    for (i, ins) in program.instrs.iter().enumerate().rev() {
        let used = ins.outs.iter().any(|o| live.contains(o));
        if used || !is_pure(&ins.mn) {
            keep[i] = true;
            for a in &ins.args {
                live.insert(a.clone());
            }
            for o in &ins.outs {
                live.insert(o.clone());
            }
        }
    }
    let before = program.instrs.len();
    let mut i = 0;
    program.instrs.retain(|_| {
        let k = keep[i];
        i += 1;
        k
    });
    before - program.instrs.len()
}

fn cse(program: &mut BoundProgram, outputs: &[String]) -> usize {
    let output_set: HashSet<&str> = outputs.iter().map(|s| s.as_str()).collect();
    let mut subst: HashMap<String, String> = HashMap::new();
    let mut seen: HashMap<(String, Vec<String>), String> = HashMap::new();
    let mut kept: Vec<BoundInstr> = Vec::with_capacity(program.instrs.len());
    let mut removed = 0usize;

    for mut ins in program.instrs.drain(..) {
        for a in &mut ins.args {
            *a = resolve(a, &subst);
        }
        if ins.outs.len() == 1 && is_pure(&ins.mn) && !output_set.contains(ins.outs[0].as_str()) {
            let key = (ins.mn.clone(), ins.args.clone());
            if let Some(prev) = seen.get(&key) {
                subst.insert(ins.outs[0].clone(), prev.clone());
                removed += 1;
                continue;
            }
            seen.insert(key, ins.outs[0].clone());
        }
        kept.push(ins);
    }
    program.instrs = kept;
    removed
}

fn resolve(name: &str, subst: &HashMap<String, String>) -> String {
    let mut cur = name.to_string();
    let mut hops = 0;
    while let Some(next) = subst.get(&cur) {
        cur = next.clone();
        hops += 1;
        if hops > 64 {
            break;
        }
    }
    cur
}

fn eliminate_double_transpose(program: &mut BoundProgram, outputs: &[String]) -> usize {
    let output_set: HashSet<&str> = outputs.iter().map(|s| s.as_str()).collect();
    let input_set: HashSet<String> = program
        .input_names()
        .into_iter()
        .map(str::to_string)
        .collect();
    let mut removed = 0usize;
    loop {
        let mut uses: HashMap<String, usize> = HashMap::new();
        for ins in &program.instrs {
            for a in &ins.args {
                *uses.entry(a.clone()).or_default() += 1;
            }
        }
        let mut change = None;
        'outer: for i in 0..program.instrs.len() {
            let first = &program.instrs[i];
            if first.mn != "TRANSPOSE" || first.outs.len() != 1 {
                continue;
            }
            let t = &first.outs[0];
            if output_set.contains(t.as_str()) {
                continue;
            }
            for j in (i + 1)..program.instrs.len() {
                let second = &program.instrs[j];
                if second.mn == "TRANSPOSE"
                    && second.outs.len() == 1
                    && second.args.len() == 1
                    && &second.args[0] == t
                {
                    let b = &second.outs[0];
                    if output_set.contains(b.as_str())
                        || input_set.contains(b.as_str())
                        || uses.get(t).copied().unwrap_or(0) != 1
                    {
                        continue;
                    }
                    change = Some((i, j, t.clone(), b.clone(), first.args[0].clone()));
                    break 'outer;
                }
            }
        }
        let Some((i, j, _t, b, a)) = change else {
            break;
        };
        for ins in &mut program.instrs {
            for arg in &mut ins.args {
                if arg == &b {
                    *arg = a.clone();
                }
            }
        }
        program.instrs.remove(j);
        program.instrs.remove(i);
        removed += 2;
    }
    removed
}

fn fuse_head_rope(program: &mut BoundProgram, outputs: &[String]) -> usize {
    use std::collections::BTreeMap;
    let output_set: HashSet<&str> = outputs.iter().map(|s| s.as_str()).collect();
    let input_set: HashSet<String> = program
        .input_names()
        .into_iter()
        .map(str::to_string)
        .collect();
    let mut uses: HashMap<String, usize> = HashMap::new();
    for ins in &program.instrs {
        for a in &ins.args {
            *uses.entry(a.clone()).or_default() += 1;
        }
    }
    let slice_by_out: HashMap<String, usize> = program
        .instrs
        .iter()
        .enumerate()
        .filter(|(_, i)| {
            i.mn == "SLICE" && i.outs.len() == 1 && i.args.len() == 4 && i.args[1] == "1"
        })
        .map(|(idx, i)| (i.outs[0].clone(), idx))
        .collect();

    // (source, pos) -> (rotary index, slice index, lo, hi)
    let mut groups: BTreeMap<(String, String), Vec<(usize, usize, i64, i64)>> = BTreeMap::new();
    for (ri, ins) in program.instrs.iter().enumerate() {
        if ins.mn != "ROTARY" || ins.args.len() != 2 || ins.outs.len() != 1 {
            continue;
        }
        let Some(&si) = slice_by_out.get(&ins.args[0]) else {
            continue;
        };
        let sl = &program.instrs[si];
        let Ok(lo) = sl.args[2].parse::<i64>() else {
            continue;
        };
        let Ok(hi) = sl.args[3].parse::<i64>() else {
            continue;
        };
        if hi <= lo || (hi - lo) % 2 != 0 || output_set.contains(sl.outs[0].as_str()) {
            continue;
        }
        groups
            .entry((sl.args[0].clone(), ins.args[1].clone()))
            .or_default()
            .push((ri, si, lo, hi));
    }

    let mut remove: HashSet<usize> = HashSet::new();
    let mut rewrite: HashMap<usize, (String, i64, i64)> = HashMap::new();
    let mut insert_before: HashMap<usize, BoundInstr> = HashMap::new();
    let mut used: HashSet<String> = input_set.clone();
    for ins in &program.instrs {
        used.extend(ins.outs.iter().cloned());
        used.extend(ins.args.iter().cloned());
    }
    let mut fresh = 0usize;
    let mut count = 0usize;
    for ((x, pos), items) in groups {
        let width = (items[0].3 - items[0].2) as i64;
        if items.iter().any(|(_, _, lo, hi)| hi - lo != width) {
            continue;
        }
        let mut unique: Vec<(i64, i64)> = items.iter().map(|(_, _, lo, hi)| (*lo, *hi)).collect();
        unique.sort();
        unique.dedup();
        let mut expect = 0i64;
        let mut ok = true;
        for (lo, hi) in &unique {
            if *lo != expect {
                ok = false;
                break;
            }
            expect = *hi;
        }
        if !ok || unique.len() < 2 || expect % width != 0 {
            continue;
        }
        let nh = expect / width;
        if nh <= 0 {
            continue;
        }
        let Some(&(first, _, _, _)) = items.iter().min_by_key(|(ri, _, _, _)| *ri) else {
            continue;
        };
        let mut name = format!("_opt_rope{fresh}");
        fresh += 1;
        while used.contains(&name) {
            name = format!("_opt_rope{fresh}");
            fresh += 1;
        }
        used.insert(name.clone());
        let rope = BoundInstr {
            outs: vec![name.clone()],
            mn: "ROPE".into(),
            args: vec![x.clone(), pos.clone(), nh.to_string(), width.to_string()],
            line: String::new(),
            sig: None,
        };
        insert_before.insert(first, rope);
        for (ri, si, lo, hi) in items {
            if remove.insert(si) {
                count += 1;
            }
            rewrite.insert(ri, (name.clone(), lo, hi));
            count += 1;
        }
    }
    if remove.is_empty() {
        return 0;
    }
    let mut out = Vec::with_capacity(program.instrs.len());
    for (idx, mut ins) in program.instrs.drain(..).enumerate() {
        if remove.contains(&idx) {
            continue;
        }
        if let Some(rope) = insert_before.remove(&idx) {
            out.push(rope);
        }
        if let Some((name, lo, hi)) = rewrite.remove(&idx) {
            ins.mn = "SLICE".into();
            ins.args = vec![name, "1".into(), lo.to_string(), hi.to_string()];
        }
        out.push(ins);
    }
    program.instrs = out;
    count
}

fn fuse_transpose_matmul(program: &mut BoundProgram, outputs: &[String]) -> usize {
    let output_set: HashSet<&str> = outputs.iter().map(|s| s.as_str()).collect();
    let input_set: HashSet<String> = program
        .input_names()
        .into_iter()
        .map(str::to_string)
        .collect();
    let mut removed = 0usize;
    loop {
        let mut uses: HashMap<String, usize> = HashMap::new();
        for ins in &program.instrs {
            for a in &ins.args {
                *uses.entry(a.clone()).or_default() += 1;
            }
        }
        let mut change = None;
        'outer: for i in 0..program.instrs.len() {
            let tr = &program.instrs[i];
            if tr.mn != "TRANSPOSE" || tr.outs.len() != 1 || tr.args.len() != 1 {
                continue;
            }
            let t = &tr.outs[0];
            if output_set.contains(t.as_str())
                || input_set.contains(t.as_str())
                || uses.get(t).copied().unwrap_or(0) != 1
            {
                continue;
            }
            for j in (i + 1)..program.instrs.len() {
                let mm = &program.instrs[j];
                if mm.mn == "MATMUL" && mm.outs.len() == 1 && mm.args.len() == 2 && &mm.args[1] == t
                {
                    change = Some((i, j, mm.args[0].clone(), tr.args[0].clone()));
                    break 'outer;
                }
            }
        }
        let Some((i, j, a, b)) = change else {
            break;
        };
        program.instrs[j].mn = "MATMUL_T".into();
        program.instrs[j].args = vec![a, b];
        program.instrs.remove(i);
        removed += 1;
    }
    removed
}

fn fuse_matmul_bias(program: &mut BoundProgram, outputs: &[String]) -> usize {
    let output_set: HashSet<&str> = outputs.iter().map(|s| s.as_str()).collect();
    let input_set: HashSet<String> = program
        .input_names()
        .into_iter()
        .map(str::to_string)
        .collect();
    let one_dim_inputs: HashSet<String> = program
        .inputs
        .iter()
        .filter(|d| d.layout.as_deref().map(is_one_dim_layout).unwrap_or(false))
        .map(|d| d.name.clone())
        .collect();
    let mut removed = 0usize;
    loop {
        let mut uses: HashMap<String, usize> = HashMap::new();
        for ins in &program.instrs {
            for a in &ins.args {
                *uses.entry(a.clone()).or_default() += 1;
            }
        }
        let mut change = None;
        'outer: for i in 0..program.instrs.len() {
            let mm = &program.instrs[i];
            if mm.mn != "MATMUL" || mm.outs.len() != 1 || mm.args.len() != 2 {
                continue;
            }
            let m = &mm.outs[0];
            if output_set.contains(m.as_str()) || uses.get(m).copied().unwrap_or(0) != 1 {
                continue;
            }
            for j in (i + 1)..program.instrs.len() {
                let add = &program.instrs[j];
                if add.mn != "ADD" || add.args.len() != 2 || add.outs.len() != 1 {
                    continue;
                }
                let bias = if &add.args[0] == m {
                    &add.args[1]
                } else if &add.args[1] == m {
                    &add.args[0]
                } else {
                    continue;
                };
                if !one_dim_inputs.contains(bias) || input_set.contains(add.outs[0].as_str()) {
                    continue;
                }
                change = Some((
                    i,
                    j,
                    mm.args[0].clone(),
                    mm.args[1].clone(),
                    bias.clone(),
                    add.outs[0].clone(),
                ));
                break 'outer;
            }
        }
        let Some((i, j, a, b, bias, out)) = change else {
            break;
        };
        program.instrs[i].mn = "MATMUL_BIAS".into();
        program.instrs[i].outs = vec![out];
        program.instrs[i].args = vec![a, b, bias];
        program.instrs.remove(j);
        removed += 1;
    }
    removed
}

fn is_one_dim_layout(layout: &str) -> bool {
    let Some((_, geom)) = layout.split_once(':') else {
        return false;
    };
    let geom = geom.trim();
    let Some(inner) = geom.strip_prefix('[').and_then(|s| s.strip_suffix(']')) else {
        return false;
    };
    let parts: Vec<&str> = inner
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    parts.len() == 1 && parts[0].parse::<usize>().is_ok()
}

fn serialize(program: &BoundProgram) -> String {
    // Nested expressions become synthetic `__exprN` streams during assembly.
    // The parser reserves the `__` prefix for user listings, so rename them
    // to ordinary internal names when writing the reduced text back out.
    let mut synthetic: Vec<String> = Vec::new();
    for ins in &program.instrs {
        for n in ins.outs.iter().chain(ins.args.iter()) {
            if n.starts_with("__") && !synthetic.contains(n) {
                synthetic.push(n.clone());
            }
        }
    }
    synthetic.sort();
    let mut used: HashSet<String> = program.inputs.iter().map(|i| i.name.clone()).collect();
    used.extend(program.state.iter().cloned());
    for ins in &program.instrs {
        for n in ins.outs.iter().chain(ins.args.iter()) {
            if !n.starts_with("__") {
                used.insert(n.clone());
            }
        }
    }
    let mut prefix = "_opt_tmp".to_string();
    while used.iter().any(|n| n.starts_with(&prefix)) {
        prefix.push('x');
    }
    let rename: HashMap<String, String> = synthetic
        .into_iter()
        .enumerate()
        .map(|(i, n)| (n, format!("{prefix}{i}")))
        .collect();
    let rn = |n: &str| rename.get(n).cloned().unwrap_or_else(|| n.to_string());

    let mut out = String::new();
    for (k, v) in program.config.iter() {
        out.push_str(&format!("CONFIG {k} {v}\n"));
    }
    if !program.state.is_empty() {
        out.push_str(&format!("STATE {}\n", program.state.join(", ")));
    }
    for i in &program.inputs {
        match &i.layout {
            Some(layout) => out.push_str(&format!("IN {} AS {}\n", i.name, layout)),
            None => out.push_str(&format!("IN {}\n", i.name)),
        }
    }
    for ins in &program.instrs {
        if ins.is_repeat() || ins.is_end() || ins.is_break() {
            out.push_str(&ins.line);
            out.push('\n');
            continue;
        }
        let outs: Vec<String> = ins.outs.iter().map(|n| rn(n)).collect();
        let args: Vec<String> = ins.args.iter().map(|n| rn(n)).collect();
        out.push_str(&outs.join(", "));
        out.push_str(" = ");
        out.push_str(&ins.mn);
        out.push('(');
        out.push_str(&args.join(", "));
        out.push_str(")\n");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::asm::AsmOptions;

    fn opts() -> AsmOptions {
        AsmOptions::new(".")
    }

    fn run(text: &str, outputs: &[&str], level: u8) -> (String, OptReport) {
        let outs: Vec<String> = outputs.iter().map(|s| s.to_string()).collect();
        optimize_text(text, &opts(), level, &outs).unwrap()
    }

    #[test]
    fn dce_removes_dead_work() {
        let text = "IN A AS F:[2,2]\nIN B AS F:[2,2]\nD = MUL(A, B)\nO = ADD(A, B)\n";
        let (reduced, report) = run(text, &["O"], 1);
        assert_eq!(report.dce, 1);
        assert!(!reduced.contains("D = MUL"));
        assert!(reduced.contains("O = ADD"));
    }

    #[test]
    fn cse_merges_identical_expressions() {
        let text =
            "IN A AS F:[2,2]\nIN B AS F:[2,2]\nX = ADD(A, B)\nY = ADD(A, B)\nO = MUL(X, Y)\n";
        let (reduced, report) = run(text, &["O"], 1);
        assert!(report.cse >= 1);
        assert_eq!(reduced.matches("ADD(A, B)").count(), 1);
        assert!(reduced.contains("O = MUL(X, X)"));
    }

    #[test]
    fn double_transpose_is_eliminated() {
        let text = "IN A AS F:[2,3]\nT = TRANSPOSE(A)\nB = TRANSPOSE(T)\nO = ADD(B, B)\n";
        let (reduced, report) = run(text, &["O"], 1);
        assert!(report.double_transpose >= 2);
        assert!(!reduced.contains("TRANSPOSE"));
        assert!(reduced.contains("O = ADD(A, A)"));
    }

    #[test]
    fn matmul_bias_fuses_one_dim_bias() {
        let text =
            "IN A AS F:[2,3]\nIN W AS F:[3,4]\nIN B AS F:[4]\nM = MATMUL(A, W)\nO = ADD(M, B)\n";
        let (reduced, report) = run(text, &["O"], 2);
        assert!(report.matmul_bias >= 1);
        assert!(reduced.contains("O = MATMUL_BIAS(A, W, B)"));
        assert!(!reduced.contains("MATMUL(A, W)"));
    }

    #[test]
    fn head_rope_fuses_contiguous_slices() {
        let text = "IN X AS F:[2,4]\nIN POS AS I:[2]\nA = ROTARY(SLICE(X, 1, 0, 2), POS)\nB = ROTARY(SLICE(X, 1, 2, 4), POS)\nO = ADD(A, B)\n";
        let (reduced, report) = run(text, &["O"], 1);
        assert!(report.head_rope >= 2);
        assert!(reduced.contains("ROPE(X, POS, 2, 2)"));
        assert!(!reduced.contains("ROTARY"));
        assert!(reduced.contains("SLICE(_opt_rope0, 1, 0, 2)"));
    }

    #[test]
    fn transpose_into_matmul_fuses() {
        let text = "IN A AS F:[2,3]\nIN B AS F:[4,3]\nT = TRANSPOSE(B)\nO = MATMUL(A, T)\n";
        let (reduced, report) = run(text, &["O"], 1);
        assert!(report.transpose_matmul >= 1);
        assert!(reduced.contains("O = MATMUL_T(A, B)"));
        assert!(!reduced.contains("TRANSPOSE"));
    }

    #[test]
    fn level_zero_is_unchanged() {
        let text = "IN A AS F:[2,2]\nX = ADD(A, A)\nO = MUL(X, X)\n";
        let (reduced, report) = run(text, &["O"], 0);
        assert_eq!(report.after, report.before);
        assert_eq!(reduced, text);
    }
}
