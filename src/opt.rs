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
    pub attn_fused: usize,
    pub skipped: Option<String>,
}

impl fmt::Display for OptReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(reason) = &self.skipped {
            return write!(f, "opt={} skipped: {reason}", self.level);
        }
        write!(
            f,
            "opt={} instructions {} -> {} (dce {}, cse {}, transpose {}, transpose_matmul {}, head_rope {}, attn_fused {}, matmul_bias {})",
            self.level,
            self.before,
            self.after,
            self.dce,
            self.cse,
            self.double_transpose,
            self.transpose_matmul,
            self.head_rope,
            self.attn_fused,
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

    // Level 3: composite recognition. A chunk can hold several layers, so
    // keep recognizing until no more attention blocks match.
    if level >= 3 && !has_t2 {
        for _ in 0..64 {
            let n = fuse_qwen_attention(&mut program);
            if n == 0 {
                break;
            }
            report.attn_fused += n;
            report.cse += cse(&mut program, outputs);
            report.dce += dce(&mut program, outputs);
        }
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
            | "QWEN_ATTN"
            | "QWEN_ATTN_KV"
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

fn is_qk_temp(
    program: &BoundProgram,
    def: &HashMap<String, usize>,
    name: &str,
) -> Option<(String, String)> {
    let i = *def.get(name)?;
    let ins = &program.instrs[i];
    match ins.mn.as_str() {
        "MATMUL_T" if ins.args.len() == 2 => Some((ins.args[0].clone(), ins.args[1].clone())),
        "MATMUL" if ins.args.len() == 2 => {
            let kt = *def.get(&ins.args[1])?;
            let tr = &program.instrs[kt];
            if tr.mn == "TRANSPOSE" && tr.args.len() == 1 {
                Some((ins.args[0].clone(), tr.args[0].clone()))
            } else {
                None
            }
        }
        _ => None,
    }
}

fn parse_square_layout(layout: &str) -> Option<i64> {
    let (_, geom) = layout.split_once(':')?;
    let inner = geom.trim().strip_prefix('[')?.strip_suffix(']')?;
    let parts: Vec<&str> = inner.split(',').map(str::trim).collect();
    if parts.len() != 2 {
        return None;
    }
    let a = parts[0].parse::<i64>().ok()?;
    let b = parts[1].parse::<i64>().ok()?;
    (a == b && a > 0).then_some(a)
}

fn fuse_qwen_attention(program: &mut BoundProgram) -> usize {
    let mut def: HashMap<String, usize> = HashMap::new();
    for (i, ins) in program.instrs.iter().enumerate() {
        if ins.outs.len() == 1 {
            def.entry(ins.outs[0].clone()).or_insert(i);
        }
    }

    // Find the output projection whose first operand is a CONCAT chain.
    let mut o_idx = None;
    let mut cc = String::new();
    for (i, ins) in program.instrs.iter().enumerate() {
        if (ins.mn == "MATMUL_F16" || ins.mn == "MATMUL") && ins.args.len() == 2 {
            if let Some(&j) = def.get(&ins.args[0]) {
                if program.instrs[j].mn == "CONCAT" {
                    o_idx = Some(i);
                    cc = ins.args[0].clone();
                    break;
                }
            }
        }
    }
    let Some(o_idx) = o_idx else { return 0 };

    // Walk the concat chain and collect A0..A{n-1}.
    let mut heads: Vec<String> = Vec::new();
    let mut cc_idx: Vec<usize> = Vec::new();
    let mut cur = cc;
    for _ in 0..128 {
        let Some(&i) = def.get(&cur) else { break };
        let ins = &program.instrs[i];
        if ins.mn != "CONCAT" || ins.args.len() != 3 || ins.args[2] != "1" {
            break;
        }
        cc_idx.push(i);
        heads.push(ins.args[1].clone());
        let prev = ins.args[0].clone();
        if let Some(&j) = def.get(&prev) {
            if program.instrs[j].mn == "CONCAT" {
                cur = prev;
            } else {
                heads.push(prev);
                break;
            }
        } else {
            heads.push(prev);
            break;
        }
    }
    heads.reverse();
    if heads.len() < 2 {
        return 0;
    }

    let mut remove: HashSet<usize> = cc_idx.iter().copied().collect();
    let mut qrot: Option<String> = None;
    let mut krot: Option<String> = None;
    let mut vstream: Option<String> = None;
    let mut mask: Option<String> = None;
    let mut nh: i64 = 0;
    let mut kvh: i64 = 0;
    let mut dh: i64 = 0;

    for (h, ah) in heads.iter().enumerate() {
        let Some(&ai) = def.get(ah) else { return 0 };
        let a = &program.instrs[ai];
        if a.mn != "MATMUL" || a.args.len() != 2 {
            return 0;
        }
        let Some(&pi) = def.get(&a.args[0]) else {
            return 0;
        };
        let p = &program.instrs[pi];
        if p.mn != "SOFTMAX" || p.args.len() != 1 {
            return 0;
        }
        let Some(&sci) = def.get(&p.args[0]) else {
            return 0;
        };
        let sc = &program.instrs[sci];
        if sc.mn != "ADD" || sc.args.len() != 2 {
            return 0;
        }
        let (temp, mname) = if is_qk_temp(program, &def, &sc.args[0]).is_some() {
            (sc.args[0].clone(), sc.args[1].clone())
        } else if is_qk_temp(program, &def, &sc.args[1]).is_some() {
            (sc.args[1].clone(), sc.args[0].clone())
        } else {
            return 0;
        };
        let Some((qname, kname)) = is_qk_temp(program, &def, &temp) else {
            return 0;
        };
        if mask.as_ref().is_some_and(|m| m != &mname) {
            return 0;
        }
        mask = Some(mname);

        let Some(&qi) = def.get(&qname) else { return 0 };
        let Some(&ki) = def.get(&kname) else { return 0 };
        let Some(&vi) = def.get(&a.args[1]) else {
            return 0;
        };
        let qs = &program.instrs[qi];
        let ks = &program.instrs[ki];
        let vs = &program.instrs[vi];
        for (sl, what) in [(qs, "Q"), (ks, "K"), (vs, "V")] {
            if sl.mn != "SLICE" || sl.args.len() != 4 || sl.args[1] != "1" {
                return 0;
            }
            if what != "Q" && sl.args[0] == qname {
                return 0;
            }
        }
        if qrot.is_none() {
            qrot = Some(qs.args[0].clone());
            krot = Some(ks.args[0].clone());
            vstream = Some(vs.args[0].clone());
            let Some(&qri) = def.get(qs.args[0].as_str()) else {
                return 0;
            };
            let Some(&kri) = def.get(ks.args[0].as_str()) else {
                return 0;
            };
            let qr = &program.instrs[qri];
            let kr = &program.instrs[kri];
            if qr.mn != "ROPE" || kr.mn != "ROPE" || qr.args.len() != 4 || kr.args.len() != 4 {
                return 0;
            }
            let Ok(nh0) = qr.args[2].parse::<i64>() else {
                return 0;
            };
            let Ok(dh0) = qr.args[3].parse::<i64>() else {
                return 0;
            };
            let Ok(kvh0) = kr.args[2].parse::<i64>() else {
                return 0;
            };
            let Ok(kdh0) = kr.args[3].parse::<i64>() else {
                return 0;
            };
            if nh0 <= 0 || kvh0 <= 0 || dh0 <= 0 || kdh0 != dh0 || nh0 % kvh0 != 0 {
                return 0;
            }
            nh = nh0;
            kvh = kvh0;
            dh = dh0;
        }
        if qs.args[0] != *qrot.as_ref().unwrap()
            || ks.args[0] != *krot.as_ref().unwrap()
            || vs.args[0] != *vstream.as_ref().unwrap()
        {
            return 0;
        }
        let per = nh / kvh;
        let qlo = (h as i64) * dh;
        let qhi = qlo + dh;
        let g = (h as i64) / per;
        let klo = g * dh;
        let khi = klo + dh;
        if qs.args[2] != qlo.to_string() || qs.args[3] != qhi.to_string() {
            return 0;
        }
        if ks.args[2] != klo.to_string() || ks.args[3] != khi.to_string() {
            return 0;
        }
        if vs.args[2] != klo.to_string() || vs.args[3] != khi.to_string() {
            return 0;
        }
        // Record every instruction that belongs to this head.
        for idx in [ai, pi, sci, def[&temp], qi, ki, vi] {
            remove.insert(idx);
        }
    }
    if heads.len() as i64 != nh {
        return 0;
    }
    let Some(mask) = mask else { return 0 };
    let Some(qrot) = qrot else { return 0 };
    let Some(krot) = krot else { return 0 };
    let Some(vstream) = vstream else { return 0 };
    let s = program
        .inputs
        .iter()
        .find(|i| i.name == mask)
        .and_then(|i| i.layout.as_deref())
        .and_then(parse_square_layout);
    let Some(s) = s else { return 0 };

    // No removed stream may be read outside the fused region, except for the
    // final concat feeding the output projection, which we rewrite.
    let final_cc = cc_idx.first().copied();
    for (idx, ins) in program.instrs.iter().enumerate() {
        if remove.contains(&idx) {
            continue;
        }
        for (ai, arg) in ins.args.iter().enumerate() {
            if let Some(&producer) = def.get(arg) {
                if remove.contains(&producer) {
                    if idx == o_idx && ai == 0 && Some(producer) == final_cc {
                        continue;
                    }
                    return 0;
                }
            }
        }
    }

    let mut used: HashSet<String> = program.inputs.iter().map(|i| i.name.clone()).collect();
    for ins in &program.instrs {
        used.extend(ins.outs.iter().cloned());
        used.extend(ins.args.iter().cloned());
    }
    let mut name = "_opt_attn".to_string();
    let mut n = 0usize;
    while used.contains(&name) {
        n += 1;
        name = format!("_opt_attn{n}");
    }
    let attn = BoundInstr {
        outs: vec![name.clone()],
        mn: "QWEN_ATTN".into(),
        args: vec![
            qrot,
            krot,
            vstream,
            mask,
            nh.to_string(),
            kvh.to_string(),
            dh.to_string(),
            s.to_string(),
        ],
        line: String::new(),
        sig: None,
    };
    let mut out = Vec::with_capacity(program.instrs.len());
    for (idx, mut ins) in program.instrs.drain(..).enumerate() {
        if idx == o_idx {
            out.push(attn.clone());
            ins.args[0] = name.clone();
            out.push(ins);
        } else if remove.contains(&idx) {
            continue;
        } else {
            out.push(ins);
        }
    }
    program.instrs = out;
    heads.len()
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

pub(crate) fn serialize(program: &BoundProgram) -> String {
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
        // An empty value cannot be re-parsed (`CONFIG key` has no value). A
        // pass that empties a list must remove the key; skip it defensively.
        if v.trim().is_empty() {
            continue;
        }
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
        // Pseudo-ops carry the source origin in `line`, not listing text.
        // Reconstruct them from the mnemonic and its argument.
        if ins.is_repeat() {
            out.push_str(&format!("REPEAT {}\n", ins.args.join(" ")));
            continue;
        }
        if ins.is_end() {
            out.push_str("END\n");
            continue;
        }
        if ins.is_break() {
            out.push_str(&format!("BREAK {}\n", ins.args.join(" ")));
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

    #[test]
    fn serialize_reconstructs_repeat_pseudo_ops() {
        // Pseudo-ops carry the source origin in `line`; the serializer must
        // rebuild them from the mnemonic and argument, or the text is
        // unparseable.
        let text = "IN X AS I:4\nIN LIMIT AS I:1\nREPEAT LIMIT\n  Y = IADD(X, X)\nEND\n";
        let bound = asm::assemble(text, &opts()).unwrap();
        let out = serialize(&bound);
        assert!(out.contains("REPEAT LIMIT"), "{out}");
        assert!(out.contains("END"), "{out}");
        asm::assemble(&out, &opts()).expect("serialized repeat graph must re-assemble");
    }
}
