//! Table-driven Rust realization of a Jotnar training-step listing
//! (Target::RustStep).
//!
//! The listing is the definition: every instruction becomes one `Op` record
//! and `main` runs a bounded loop over `OPS`. This keeps the emitted `main`
//! small. The straight-line Rust emitter is correct but emits a very large
//! `main` for a large step listing, which can take many minutes to compile;
//! the same graph as a table builds in seconds.
//!
//! Semantics are the f64 acceptance lane: forward ops use the same f64 helpers
//! as `Target::Rust`, VJP ops mirror `grad::vjp`, and `ADAM` reproduces
//! `ops::vjp::op_adam` exactly (including its f32 arithmetic). This is not an
//! exact/T2 target and makes no certificate claim.
//!
//! Two run modes:
//!
//!   prog IN1 IN2 ... OUT1 OUT2 ...        one step, raw little-endian f64
//!   prog --drive DIR STEPS LR             a whole loop, reading `DIR/<IN>.f64`
//!
//! `--drive` updates the param/moment streams from `P_*`, `M_*_N`, `V_*_N`
//! (the step listing's own outputs), exactly like the MCP `step` tool, prints
//! `loss <step> <value>`, and writes final params as `DIR/trained_<p>.f32`.

use std::collections::HashMap;

use super::infer::{infer_shapes, CKind, StreamInfo};
use super::rust::HELPERS;
use super::{Artifact, CompileOptions};
use crate::asm;
use crate::error::{Error, Result};
use crate::ir::{BoundInstr, Config};
use crate::layout::is_literal;
use crate::payload::Feeds;

#[derive(Default)]
struct OpRec {
    mn: &'static str,
    a: u32,
    b: u32,
    c: u32,
    d: u32,
    o: [u32; 4],
    p: [i64; 16],
}

pub fn compile_step(text: &str, opts: &CompileOptions, sample: Feeds) -> Result<Artifact> {
    if opts.outputs.is_empty() {
        return Err(Error::asm(
            "compile_program needs outputs=[...] (OUT streams)",
        ));
    }
    // The step lane is F only: T is an exactness path, I has no step ops.
    for (name, v) in &sample {
        if matches!(v, crate::value::Value::Triple(_)) {
            return Err(Error::unimplemented(format!(
                "RustStep: T (triple) stream '{name}' not supported (F acceptance lane)"
            )));
        }
    }
    let bound = asm::assemble(text, &opts.asm)?;
    let source_inputs: Vec<String> = bound.inputs.iter().map(|d| d.name.clone()).collect();
    let source_outputs = opts.outputs.clone();
    let streams = infer_shapes(&bound, &sample)?;

    for (name, s) in &streams {
        if s.kind != CKind::F {
            return Err(Error::unimplemented(format!(
                "RustStep: stream '{name}' is {} (only F is supported)",
                s.kind.as_str()
            )));
        }
    }

    // Stream order: inputs first in declaration order, then every produced
    // stream in first-definition order.
    let mut names: Vec<String> = source_inputs.clone();
    let mut index: HashMap<String, usize> = HashMap::new();
    for (i, n) in names.iter().enumerate() {
        index.insert(n.clone(), i);
    }
    for ins in &bound.instrs {
        for o in &ins.outs {
            if !index.contains_key(o) {
                index.insert(o.clone(), names.len());
                names.push(o.clone());
            }
        }
    }
    let sizes: Vec<usize> = names
        .iter()
        .map(|n| {
            streams
                .get(n)
                .and_then(|s| s.elems())
                .ok_or_else(|| Error::asm(format!("RustStep: unknown or dynamic stream '{n}'")))
        })
        .collect::<Result<_>>()?;

    for o in &opts.outputs {
        if !index.contains_key(o) {
            return Err(Error::asm(format!(
                "compile_program: output '{o}' is not a stream"
            )));
        }
    }

    let mut ops: Vec<String> = Vec::with_capacity(bound.instrs.len());
    for ins in &bound.instrs {
        if ins.mn.starts_with("__") {
            return Err(Error::unimplemented(format!(
                "RustStep: control pseudo-op {} unsupported",
                ins.mn
            )));
        }
        ops.push(render_op(&encode_op(ins, &index, &streams, &bound.config)?));
    }

    // Training state wiring. The step generator emits `CONFIG train p,...`,
    // `P_p`, `M_p_N`, `V_p_N`, `M_p`, `V_p`, and `STEP`/`LR`.
    let params: Vec<String> = match bound.config.get("train") {
        Some(s) => s
            .split(',')
            .map(|x| x.trim().to_string())
            .filter(|x| !x.is_empty())
            .collect(),
        None => Vec::new(),
    };
    let mut param_src = Vec::new();
    let mut param_p = Vec::new();
    let mut param_m = Vec::new();
    let mut param_mn = Vec::new();
    let mut param_v = Vec::new();
    let mut param_vn = Vec::new();
    for p in &params {
        let get = |n: &str| -> Result<usize> {
            index.get(n).copied().ok_or_else(|| {
                Error::asm(format!(
                    "RustStep: CONFIG train '{p}' expects stream '{n}' (from jotnar-emit-step)"
                ))
            })
        };
        param_src.push(get(p)?);
        param_p.push(get(&format!("P_{p}"))?);
        param_m.push(get(&format!("M_{p}"))?);
        param_mn.push(get(&format!("M_{p}_N"))?);
        param_v.push(get(&format!("V_{p}"))?);
        param_vn.push(get(&format!("V_{p}_N"))?);
    }

    let idx_or_max = |n: &str| index.get(n).copied().unwrap_or(usize::MAX);
    let step_idx = idx_or_max("STEP");
    let lr_idx = idx_or_max("LR");
    let l_idx = idx_or_max("L");
    let out_idx: Vec<usize> = opts.outputs.iter().map(|o| index[o]).collect();

    let mut src = String::new();
    src.push_str("// generated by jotnar emit-step (table-driven Rust training step)\n");
    src.push_str("use std::env;\n");
    src.push_str(HELPERS);
    src.push_str(&format!(
        "\nconst SIZES: [usize; {}] = [{}];\n",
        sizes.len(),
        sizes
            .iter()
            .map(|n| n.to_string())
            .collect::<Vec<_>>()
            .join(", ")
    ));
    src.push_str(&format!(
        "const IN_IDX: [usize; {}] = [{}];\n",
        source_inputs.len(),
        source_inputs
            .iter()
            .map(|n| index[n].to_string())
            .collect::<Vec<_>>()
            .join(", ")
    ));
    src.push_str(&format!(
        "const IN_NAMES: [&str; {}] = [{}];\n",
        source_inputs.len(),
        source_inputs
            .iter()
            .map(|n| rust_str(n))
            .collect::<Vec<_>>()
            .join(", ")
    ));
    src.push_str(&format!(
        "const OUT_IDX: [usize; {}] = [{}];\n",
        out_idx.len(),
        out_idx
            .iter()
            .map(|i| i.to_string())
            .collect::<Vec<_>>()
            .join(", ")
    ));
    src.push_str(&format!(
        "const OUT_NAMES: [&str; {}] = [{}];\n",
        opts.outputs.len(),
        opts.outputs
            .iter()
            .map(|n| rust_str(n))
            .collect::<Vec<_>>()
            .join(", ")
    ));
    let arr = |v: &[usize]| {
        v.iter()
            .map(|i| i.to_string())
            .collect::<Vec<_>>()
            .join(", ")
    };
    src.push_str(&format!("const STEP_IDX: usize = {step_idx};\n"));
    src.push_str(&format!("const LR_IDX: usize = {lr_idx};\n"));
    src.push_str(&format!("const L_IDX: usize = {l_idx};\n"));
    src.push_str(&format!(
        "const PARAM_SRC: [usize; {}] = [{}];\n",
        param_src.len(),
        arr(&param_src)
    ));
    src.push_str(&format!(
        "const PARAM_P: [usize; {}] = [{}];\n",
        param_p.len(),
        arr(&param_p)
    ));
    src.push_str(&format!(
        "const PARAM_M: [usize; {}] = [{}];\n",
        param_m.len(),
        arr(&param_m)
    ));
    src.push_str(&format!(
        "const PARAM_MN: [usize; {}] = [{}];\n",
        param_mn.len(),
        arr(&param_mn)
    ));
    src.push_str(&format!(
        "const PARAM_V: [usize; {}] = [{}];\n",
        param_v.len(),
        arr(&param_v)
    ));
    src.push_str(&format!(
        "const PARAM_VN: [usize; {}] = [{}];\n",
        param_vn.len(),
        arr(&param_vn)
    ));
    src.push_str(&format!(
        "const PARAM_NAMES: [&str; {}] = [{}];\n",
        params.len(),
        params
            .iter()
            .map(|n| rust_str(n))
            .collect::<Vec<_>>()
            .join(", ")
    ));
    src.push_str(&format!("static OPS: [Op; {}] = [\n", ops.len()));
    for op in &ops {
        src.push_str("    ");
        src.push_str(op);
        src.push('\n');
    }
    src.push_str("];\n");
    src.push_str(STEP_RUNTIME);

    let n_argv = source_inputs.len() + opts.outputs.len();
    Ok(Artifact {
        source: src,
        streams,
        inputs: names,
        outputs: opts.outputs.clone(),
        source_inputs,
        source_outputs,
        config: bound.config,
        n_argv,
        warm_frame: false,
    })
}

fn rust_str(s: &str) -> String {
    let mut o = String::with_capacity(s.len() + 2);
    o.push('"');
    for c in s.chars() {
        match c {
            '\\' => o.push_str("\\\\"),
            '"' => o.push_str("\\\""),
            '\n' => o.push_str("\\n"),
            '\r' => o.push_str("\\r"),
            '\t' => o.push_str("\\t"),
            _ => o.push(c),
        }
    }
    o.push('"');
    o
}

fn setp(r: &mut OpRec, v: &[i64]) {
    for (i, x) in v.iter().enumerate().take(16) {
        r.p[i] = *x;
    }
}

fn vsize(n: usize, op: &str) -> Result<i64> {
    i64::try_from(n).map_err(|_| Error::asm(format!("RustStep: {op} size overflows i64")))
}

fn static_shape(streams: &HashMap<String, StreamInfo>, n: &str) -> Result<Vec<usize>> {
    streams
        .get(n)
        .ok_or_else(|| Error::asm(format!("RustStep: unknown stream '{n}'")))
        .and_then(|s| s.static_shape(n))
}

/// Encode one listing instruction as an `Op` record. Every operand that is a
/// stream becomes an index; structural literals become parameters.
fn encode_op(
    ins: &BoundInstr,
    index: &HashMap<String, usize>,
    streams: &HashMap<String, StreamInfo>,
    config: &Config,
) -> Result<OpRec> {
    let mn = ins.mn.as_str();
    if ins.outs.is_empty() {
        return Err(Error::asm(format!("RustStep: {mn} has no output")));
    }
    let mut r = OpRec {
        mn: canonical(mn),
        ..Default::default()
    };
    let sid = |i: usize| -> Result<u32> {
        let a = ins
            .args
            .get(i)
            .ok_or_else(|| Error::asm(format!("RustStep: {mn} missing arg {i}")))?;
        if is_literal(a) {
            return Err(Error::unimplemented(format!(
                "RustStep: {mn} arg {i} is the literal {a}; literal operands are not supported"
            )));
        }
        index
            .get(a)
            .map(|x| *x as u32)
            .ok_or_else(|| Error::asm(format!("RustStep: {mn} operand '{a}' is not a stream")))
    };
    let lit = |i: usize| -> Result<i64> {
        let a = ins
            .args
            .get(i)
            .ok_or_else(|| Error::asm(format!("RustStep: {mn} missing literal arg {i}")))?;
        a.parse::<i64>().map_err(|_| {
            Error::asm(format!(
                "RustStep: {mn} arg {i} '{a}' is not an integer literal"
            ))
        })
    };
    let oi = |i: usize| -> Result<u32> {
        let n = ins
            .outs
            .get(i)
            .ok_or_else(|| Error::asm(format!("RustStep: {mn} needs {} outputs", i + 1)))?;
        index
            .get(n)
            .map(|x| *x as u32)
            .ok_or_else(|| Error::asm(format!("RustStep: {mn} output '{n}' is not a stream")))
    };
    let sh = |i: usize| -> Result<Vec<usize>> {
        let a = ins
            .args
            .get(i)
            .ok_or_else(|| Error::asm(format!("RustStep: {mn} missing arg {i}")))?;
        static_shape(streams, a)
    };
    let osh = |i: usize| -> Result<Vec<usize>> {
        let n = ins
            .outs
            .get(i)
            .ok_or_else(|| Error::asm(format!("RustStep: {mn} needs {} outputs", i + 1)))?;
        static_shape(streams, n)
    };
    let eps = || -> Result<i64> {
        let e = config
            .get_f64("eps_ln")
            .ok_or_else(|| Error::asm("RustStep: CONFIG eps_ln is required for LAYERNORM"))?;
        Ok(e.to_bits() as i64)
    };

    match mn {
        "ADD" | "SUB" | "MUL" | "DIV" | "IADD" | "ISUB" | "IMUL" | "IDIV" => {
            r.a = sid(0)?;
            r.b = sid(1)?;
            r.o[0] = oi(0)?;
        }
        "RELU" | "GELU" | "SILU" | "SIGMOID" => {
            r.a = sid(0)?;
            r.o[0] = oi(0)?;
        }
        "MATMUL" | "MATMUL_BIAS" => {
            let ash = sh(0)?;
            let bsh = sh(1)?;
            if ash.len() != 2 || bsh.len() != 2 {
                return Err(Error::unimplemented(format!(
                    "RustStep: {mn} needs 2D operands"
                )));
            }
            r.a = sid(0)?;
            r.b = sid(1)?;
            if mn == "MATMUL_BIAS" {
                r.c = sid(2)?;
            }
            setp(
                &mut r,
                &[vsize(ash[0], mn)?, vsize(ash[1], mn)?, vsize(bsh[1], mn)?],
            );
            r.o[0] = oi(0)?;
        }
        "LAYERNORM" => {
            let xsh = sh(0)?;
            if xsh.len() != 2 {
                return Err(Error::unimplemented("RustStep: LAYERNORM needs 2D x"));
            }
            r.a = sid(0)?;
            r.b = sid(1)?;
            r.c = sid(2)?;
            setp(&mut r, &[vsize(xsh[0], mn)?, vsize(xsh[1], mn)?, eps()?]);
            r.o[0] = oi(0)?;
        }
        "SOFTMAX" | "SOFTMAX_WIDE" => {
            let xsh = sh(0)?;
            if xsh.len() != 2 {
                return Err(Error::unimplemented("RustStep: SOFTMAX needs 2D x"));
            }
            r.a = sid(0)?;
            setp(&mut r, &[vsize(xsh[0], mn)?, vsize(xsh[1], mn)?]);
            r.o[0] = oi(0)?;
        }
        "TRANSPOSE" => {
            let xsh = sh(0)?;
            if xsh.len() != 2 {
                return Err(Error::unimplemented("RustStep: TRANSPOSE needs 2D x"));
            }
            r.a = sid(0)?;
            setp(&mut r, &[vsize(xsh[0], mn)?, vsize(xsh[1], mn)?]);
            r.o[0] = oi(0)?;
        }
        "CONCAT" => {
            let ash = sh(0)?;
            let bsh = sh(1)?;
            let axis = lit(2)?;
            let (ra, ca, rb, cb, ax) = concat_geom(&ash, &bsh, axis, mn)?;
            r.a = sid(0)?;
            r.b = sid(1)?;
            setp(&mut r, &[ra, ca, rb, cb, ax]);
            r.o[0] = oi(0)?;
        }
        "SLICE" => {
            let xsh = sh(0)?;
            if xsh.len() != 2 {
                return Err(Error::unimplemented("RustStep: SLICE needs 2D x"));
            }
            let axis = lit(1)?;
            let lo = lit(2)?;
            let hi = lit(3)?;
            r.a = sid(0)?;
            setp(
                &mut r,
                &[axis, lo, hi, vsize(xsh[0], mn)?, vsize(xsh[1], mn)?],
            );
            r.o[0] = oi(0)?;
        }
        "RESHAPE2" | "RESHAPE3" => {
            let n = osh(0)?.iter().product::<usize>();
            r.a = sid(0)?;
            setp(&mut r, &[vsize(n, mn)?]);
            r.o[0] = oi(0)?;
        }
        "CONV2D" | "DECONV2D" => {
            let xsh = sh(0)?;
            let wsh = sh(1)?;
            if xsh.len() != 3 || wsh.len() < 3 {
                return Err(Error::unimplemented(format!(
                    "RustStep: {mn} needs HWC input and a conv weight"
                )));
            }
            let (h, w, cin) = (xsh[0], xsh[1], xsh[2]);
            let (cout, kh, kw) = (wsh[0], wsh[1], wsh[2]);
            let stride = lit(3)?;
            let pad = lit(4)?;
            let (ho, wo) = if mn == "CONV2D" {
                (
                    ((h as i64 + 2 * pad - kh as i64) / stride + 1) as usize,
                    ((w as i64 + 2 * pad - kw as i64) / stride + 1) as usize,
                )
            } else {
                (
                    ((h as i64 - 1) * stride - 2 * pad + kh as i64) as usize,
                    ((w as i64 - 1) * stride - 2 * pad + kw as i64) as usize,
                )
            };
            r.a = sid(0)?;
            r.b = sid(1)?;
            r.c = sid(2)?;
            setp(
                &mut r,
                &[
                    vsize(h, mn)?,
                    vsize(w, mn)?,
                    vsize(cin, mn)?,
                    vsize(cout, mn)?,
                    vsize(kh, mn)?,
                    vsize(kw, mn)?,
                    vsize(ho, mn)?,
                    vsize(wo, mn)?,
                    stride,
                    pad,
                ],
            );
            r.o[0] = oi(0)?;
        }
        "RESIZE2D" => {
            let xsh = sh(0)?;
            if xsh.len() != 3 {
                return Err(Error::unimplemented("RustStep: RESIZE2D needs HWC x"));
            }
            let ho = lit(1)?;
            let wo = lit(2)?;
            let align = lit(3)?;
            r.a = sid(0)?;
            setp(
                &mut r,
                &[
                    vsize(xsh[0], mn)?,
                    vsize(xsh[1], mn)?,
                    vsize(xsh[2], mn)?,
                    ho,
                    wo,
                    align,
                ],
            );
            r.o[0] = oi(0)?;
        }
        "ADD_BWD" => {
            r.a = sid(0)?;
            r.o[0] = oi(0)?;
            r.o[1] = oi(1)?;
        }
        "SUB_BWD" => {
            r.a = sid(0)?;
            r.o[0] = oi(0)?;
            r.o[1] = oi(1)?;
        }
        "MUL_BWD" => {
            r.a = sid(0)?;
            r.b = sid(1)?;
            r.c = sid(2)?;
            r.o[0] = oi(0)?;
            r.o[1] = oi(1)?;
        }
        "GELU_BWD" | "SILU_BWD" | "RELU_BWD" => {
            r.a = sid(0)?;
            r.b = sid(1)?;
            r.o[0] = oi(0)?;
        }
        "MATMUL_BWD" => {
            let ash = sh(0)?;
            let bsh = sh(1)?;
            if ash.len() != 2 || bsh.len() != 2 {
                return Err(Error::unimplemented(
                    "RustStep: MATMUL_BWD needs 2D operands",
                ));
            }
            r.a = sid(0)?;
            r.b = sid(1)?;
            r.c = sid(2)?;
            setp(
                &mut r,
                &[vsize(ash[0], mn)?, vsize(ash[1], mn)?, vsize(bsh[1], mn)?],
            );
            r.o[0] = oi(0)?;
            r.o[1] = oi(1)?;
        }
        "MATMUL_BIAS_BWD" => {
            let ash = sh(0)?;
            let bsh = sh(1)?;
            if ash.len() != 2 || bsh.len() != 2 {
                return Err(Error::unimplemented(
                    "RustStep: MATMUL_BIAS_BWD needs 2D operands",
                ));
            }
            r.a = sid(0)?;
            r.b = sid(1)?;
            r.c = sid(2)?;
            r.d = sid(3)?;
            setp(
                &mut r,
                &[vsize(ash[0], mn)?, vsize(ash[1], mn)?, vsize(bsh[1], mn)?],
            );
            r.o[0] = oi(0)?;
            r.o[1] = oi(1)?;
            r.o[2] = oi(2)?;
        }
        "LAYERNORM_BWD" => {
            let xsh = sh(0)?;
            if xsh.len() != 2 {
                return Err(Error::unimplemented("RustStep: LAYERNORM_BWD needs 2D x"));
            }
            r.a = sid(0)?;
            r.b = sid(1)?;
            r.c = sid(2)?;
            setp(&mut r, &[vsize(xsh[0], mn)?, vsize(xsh[1], mn)?, eps()?]);
            r.o[0] = oi(0)?;
            r.o[1] = oi(1)?;
            r.o[2] = oi(2)?;
        }
        "SOFTMAX_BWD" => {
            let ysh = sh(0)?;
            if ysh.len() != 2 {
                return Err(Error::unimplemented("RustStep: SOFTMAX_BWD needs 2D y"));
            }
            r.a = sid(0)?;
            r.b = sid(1)?;
            setp(&mut r, &[vsize(ysh[0], mn)?, vsize(ysh[1], mn)?]);
            r.o[0] = oi(0)?;
        }
        "TRANSPOSE_BWD" => {
            let dsh = sh(0)?;
            if dsh.len() != 2 {
                return Err(Error::unimplemented("RustStep: TRANSPOSE_BWD needs 2D d"));
            }
            r.a = sid(0)?;
            setp(&mut r, &[vsize(dsh[0], mn)?, vsize(dsh[1], mn)?]);
            r.o[0] = oi(0)?;
        }
        "CONCAT_BWD" => {
            let ash = sh(0)?;
            let bsh = sh(1)?;
            let axis = lit(3)?;
            let (ra, ca, rb, cb, ax) = concat_geom(&ash, &bsh, axis, mn)?;
            r.a = sid(0)?;
            r.b = sid(1)?;
            r.c = sid(2)?;
            setp(&mut r, &[ra, ca, rb, cb, ax]);
            r.o[0] = oi(0)?;
            r.o[1] = oi(1)?;
        }
        "SLICE_BWD" => {
            let xsh = sh(0)?;
            if xsh.len() != 2 {
                return Err(Error::unimplemented("RustStep: SLICE_BWD needs 2D x"));
            }
            r.a = sid(0)?;
            r.b = sid(1)?;
            setp(
                &mut r,
                &[
                    lit(2)?,
                    lit(3)?,
                    lit(4)?,
                    vsize(xsh[0], mn)?,
                    vsize(xsh[1], mn)?,
                ],
            );
            r.o[0] = oi(0)?;
        }
        "RESHAPE_BWD" => {
            let xsh = sh(0)?;
            r.a = sid(0)?;
            r.b = sid(1)?;
            setp(&mut r, &[vsize(xsh.iter().product::<usize>(), mn)?]);
            r.o[0] = oi(0)?;
        }
        "CONV2D_BWD" | "DECONV2D_BWD" => {
            let xsh = sh(0)?;
            let wsh = sh(1)?;
            if xsh.len() != 3 || wsh.len() < 3 {
                return Err(Error::unimplemented(format!(
                    "RustStep: {mn} needs HWC input and a conv weight"
                )));
            }
            let (h, w, cin) = (xsh[0], xsh[1], xsh[2]);
            let (cout, kh, kw) = (wsh[0], wsh[1], wsh[2]);
            let stride = lit(3)?;
            let pad = lit(4)?;
            let dsh = sh(2)?;
            if dsh.len() != 3 {
                return Err(Error::unimplemented(format!(
                    "RustStep: {mn} needs HWC dout"
                )));
            }
            let (ho, wo) = (dsh[0], dsh[1]);
            r.a = sid(0)?;
            r.b = sid(1)?;
            r.c = sid(2)?;
            setp(
                &mut r,
                &[
                    vsize(h, mn)?,
                    vsize(w, mn)?,
                    vsize(cin, mn)?,
                    vsize(cout, mn)?,
                    vsize(kh, mn)?,
                    vsize(kw, mn)?,
                    vsize(ho, mn)?,
                    vsize(wo, mn)?,
                    stride,
                    pad,
                ],
            );
            r.o[0] = oi(0)?;
            r.o[1] = oi(1)?;
            r.o[2] = oi(2)?;
        }
        "RESIZE2D_BWD" => {
            let xsh = sh(0)?;
            if xsh.len() != 3 {
                return Err(Error::unimplemented("RustStep: RESIZE2D_BWD needs HWC x"));
            }
            r.a = sid(0)?;
            r.b = sid(1)?;
            setp(
                &mut r,
                &[
                    vsize(xsh[0], mn)?,
                    vsize(xsh[1], mn)?,
                    vsize(xsh[2], mn)?,
                    lit(2)?,
                    lit(3)?,
                    lit(4)?,
                ],
            );
            r.o[0] = oi(0)?;
        }
        "ADAM" => {
            r.a = sid(0)?;
            r.b = sid(1)?;
            r.c = sid(2)?;
            r.d = sid(3)?;
            let step = sid(4)? as i64;
            let lr = sid(5)? as i64;
            let b1 = lit_f64(&ins.args, 6, "ADAM")?;
            let b2 = lit_f64(&ins.args, 7, "ADAM")?;
            setp(
                &mut r,
                &[step, lr, b1.to_bits() as i64, b2.to_bits() as i64],
            );
            r.o[0] = oi(0)?;
            r.o[1] = oi(1)?;
            r.o[2] = oi(2)?;
        }
        other => {
            return Err(Error::unimplemented(format!(
                "RustStep: no table lowering for {other} (line {})",
                ins.line
            )))
        }
    }
    Ok(r)
}

fn lit_f64(args: &[String], i: usize, op: &str) -> Result<f64> {
    args.get(i)
        .ok_or_else(|| Error::asm(format!("RustStep: {op} missing literal arg {i}")))?
        .parse::<f64>()
        .map_err(|_| Error::asm(format!("RustStep: {op} arg {i} is not a float literal")))
}

/// CONCAT geometry. 2D axis 0/1 uses rows/cols directly; 3D HWC axis 2 is a
/// flattened (H*W, C) axis-1 concat, which is exactly what the Rust emitter's
/// HWC arm does.
fn concat_geom(
    ash: &[usize],
    bsh: &[usize],
    axis: i64,
    op: &str,
) -> Result<(i64, i64, i64, i64, i64)> {
    match (ash.len(), bsh.len(), axis) {
        (2, 2, 0) | (2, 2, 1) => Ok((
            vsize(ash[0], op)?,
            vsize(ash[1], op)?,
            vsize(bsh[0], op)?,
            vsize(bsh[1], op)?,
            axis,
        )),
        (3, 3, 2) => {
            if ash[0] != bsh[0] || ash[1] != bsh[1] {
                return Err(Error::unimplemented(format!(
                    "RustStep: {op} HWC needs equal H,W: {ash:?} vs {bsh:?}"
                )));
            }
            Ok((
                vsize(ash[0] * ash[1], op)?,
                vsize(ash[2], op)?,
                vsize(bsh[0] * bsh[1], op)?,
                vsize(bsh[2], op)?,
                1,
            ))
        }
        _ => Err(Error::unimplemented(format!(
            "RustStep: {op} needs 2D axis0/1 or 3D HWC axis2 (got {ash:?}, {bsh:?}, axis {axis})"
        ))),
    }
}

fn canonical(mn: &str) -> &'static str {
    match mn {
        "ADD" => "ADD",
        "SUB" => "SUB",
        "MUL" => "MUL",
        "DIV" => "DIV",
        "IADD" => "IADD",
        "ISUB" => "ISUB",
        "IMUL" => "IMUL",
        "IDIV" => "IDIV",
        "RELU" => "RELU",
        "GELU" => "GELU",
        "SILU" => "SILU",
        "SIGMOID" => "SIGMOID",
        "MATMUL" => "MATMUL",
        "MATMUL_BIAS" => "MATMUL_BIAS",
        "LAYERNORM" => "LAYERNORM",
        "SOFTMAX" | "SOFTMAX_WIDE" => "SOFTMAX",
        "TRANSPOSE" => "TRANSPOSE",
        "CONCAT" => "CONCAT",
        "SLICE" => "SLICE",
        "RESHAPE2" | "RESHAPE3" => "RESHAPE",
        "CONV2D" => "CONV2D",
        "DECONV2D" => "DECONV2D",
        "RESIZE2D" => "RESIZE2D",
        "ADD_BWD" => "ADD_BWD",
        "SUB_BWD" => "SUB_BWD",
        "MUL_BWD" => "MUL_BWD",
        "GELU_BWD" => "GELU_BWD",
        "SILU_BWD" => "SILU_BWD",
        "RELU_BWD" => "RELU_BWD",
        "MATMUL_BWD" => "MATMUL_BWD",
        "MATMUL_BIAS_BWD" => "MATMUL_BIAS_BWD",
        "LAYERNORM_BWD" => "LAYERNORM_BWD",
        "SOFTMAX_BWD" => "SOFTMAX_BWD",
        "TRANSPOSE_BWD" => "TRANSPOSE_BWD",
        "CONCAT_BWD" => "CONCAT_BWD",
        "SLICE_BWD" => "SLICE_BWD",
        "RESHAPE_BWD" => "RESHAPE_BWD",
        "CONV2D_BWD" => "CONV2D_BWD",
        "DECONV2D_BWD" => "DECONV2D_BWD",
        "RESIZE2D_BWD" => "RESIZE2D_BWD",
        "ADAM" => "ADAM",
        _ => "UNKNOWN",
    }
}

fn render_op(r: &OpRec) -> String {
    let p =
        r.p.iter()
            .map(|x| x.to_string())
            .collect::<Vec<_>>()
            .join(", ");
    format!(
        "Op {{ mn: \"{}\", a: {}, b: {}, c: {}, d: {}, o: [{}, {}, {}, {}], p: [{}] }},",
        r.mn, r.a, r.b, r.c, r.d, r.o[0], r.o[1], r.o[2], r.o[3], p
    )
}

const STEP_RUNTIME: &str = r#"

#[derive(Clone, Copy)]
struct Op {
    mn: &'static str,
    a: u32,
    b: u32,
    c: u32,
    d: u32,
    o: [u32; 4],
    p: [i64; 16],
}

#[inline(always)]
fn pv(op: &Op, i: usize) -> usize { op.p[i] as usize }

#[inline(always)]
fn pb(op: &Op, i: usize) -> f64 { f64::from_bits(op.p[i] as u64) }

fn read_f64_file(p: &str) -> Vec<f64> {
    let raw = std::fs::read(p).expect("read input");
    raw.chunks_exact(8)
        .map(|c| f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
        .collect()
}

fn write_f64_file(p: &str, v: &[f64]) {
    let mut buf = Vec::with_capacity(v.len() * 8);
    for x in v {
        buf.extend_from_slice(&x.to_le_bytes());
    }
    std::fs::write(p, buf).expect("write output");
}

fn cat_fwd(a: &[f64], b: &[f64], ra: usize, ca: usize, rb: usize, cb: usize, axis: usize) -> Vec<f64> {
    if axis == 0 {
        let mut o = Vec::with_capacity(ra * ca + rb * cb);
        o.extend_from_slice(a);
        o.extend_from_slice(b);
        o
    } else {
        let mut o = vec![0.0f64; ra * (ca + cb)];
        for i in 0..ra {
            o[i * (ca + cb)..i * (ca + cb) + ca].copy_from_slice(&a[i * ca..(i + 1) * ca]);
            o[i * (ca + cb) + ca..(i + 1) * (ca + cb)].copy_from_slice(&b[i * cb..(i + 1) * cb]);
        }
        o
    }
}

fn slice_fwd(x: &[f64], axis: usize, start: usize, end: usize, ra: usize, ca: usize) -> Vec<f64> {
    if axis == 0 {
        x[start * ca..end * ca].to_vec()
    } else {
        let mut o = vec![0.0f64; ra * (end - start)];
        for i in 0..ra {
            o[i * (end - start)..(i + 1) * (end - start)]
                .copy_from_slice(&x[i * ca + start..i * ca + end]);
        }
        o
    }
}

/// Exact mirror of `ops::vjp::op_adam`: the moments and update are computed in
/// f32 even in the f64 acceptance lane. Keeping this bit-for-bit identical to
/// the interpreter is what makes the emitted step track the oracle.
fn adam_step(p: &[f64], g: &[f64], m: &[f64], v: &[f64], t: f64, lr: f64, b1: f64, b2: f64)
    -> (Vec<f64>, Vec<f64>, Vec<f64>)
{
    let t = t as f32;
    let lr = lr as f32;
    let b1 = b1 as f32;
    let b2 = b2 as f32;
    let mh = 1.0 - b1.powf(t);
    let vh = 1.0 - b2.powf(t);
    let mut pn = Vec::with_capacity(p.len());
    let mut mn = Vec::with_capacity(p.len());
    let mut vn = Vec::with_capacity(p.len());
    for (((p, g), m), v) in p.iter().zip(g.iter()).zip(m.iter()).zip(v.iter()) {
        let gi = *g as f32;
        let mi = b1 * (*m as f32) + (1.0 - b1) * gi;
        let vi = b2 * (*v as f32) + (1.0 - b2) * gi * gi;
        let pi = *p as f32 - lr * (mi / mh) / ((vi / vh).sqrt() + 1e-8);
        pn.push(pi as f64);
        mn.push(mi as f64);
        vn.push(vi as f64);
    }
    (pn, mn, vn)
}

fn run_op(s: &mut [Vec<f64>], op: &Op) {
    let a = op.a as usize;
    let b = op.b as usize;
    let c = op.c as usize;
    let d = op.d as usize;
    let o0 = op.o[0] as usize;
    let o1 = op.o[1] as usize;
    let o2 = op.o[2] as usize;
    match op.mn {
        "ADD" => { let v: Vec<f64> = s[a].iter().zip(&s[b]).map(|(x, y)| x + y).collect(); s[o0] = v; }
        "SUB" => { let v: Vec<f64> = s[a].iter().zip(&s[b]).map(|(x, y)| x - y).collect(); s[o0] = v; }
        "MUL" => { let v: Vec<f64> = s[a].iter().zip(&s[b]).map(|(x, y)| x * y).collect(); s[o0] = v; }
        "DIV" => { let v: Vec<f64> = s[a].iter().zip(&s[b]).map(|(x, y)| x / y).collect(); s[o0] = v; }
        "RELU" => { let v: Vec<f64> = s[a].iter().map(|&x| if x > 0.0 { x } else { 0.0 }).collect(); s[o0] = v; }
        "GELU" => { let v: Vec<f64> = s[a].iter().map(|&x| gelu(x)).collect(); s[o0] = v; }
        "SILU" => { let v: Vec<f64> = s[a].iter().map(|&x| silu(x)).collect(); s[o0] = v; }
        "SIGMOID" => { let v: Vec<f64> = s[a].iter().map(|&x| sigmoid(x)).collect(); s[o0] = v; }
        "MATMUL" => {
            let (m, k, n) = (pv(op, 0), pv(op, 1), pv(op, 2));
            s[o0] = matmul(&s[a], &s[b], m, k, n);
        }
        "MATMUL_BIAS" => {
            let (m, k, n) = (pv(op, 0), pv(op, 1), pv(op, 2));
            let mut v = matmul(&s[a], &s[b], m, k, n);
            for i in 0..m {
                for j in 0..n {
                    v[i * n + j] += s[c][j];
                }
            }
            s[o0] = v;
        }
        "LAYERNORM" => {
            s[o0] = layernorm_rows(&s[a], &s[b], &s[c], pv(op, 0), pv(op, 1), pb(op, 2));
        }
        "SOFTMAX" => { s[o0] = softmax_rows(&s[a], pv(op, 0), pv(op, 1)); }
        "TRANSPOSE" => { s[o0] = transpose2(&s[a], pv(op, 0), pv(op, 1)); }
        "CONCAT" => {
            s[o0] = cat_fwd(&s[a], &s[b], pv(op, 0), pv(op, 1), pv(op, 2), pv(op, 3), pv(op, 4));
        }
        "SLICE" => {
            s[o0] = slice_fwd(&s[a], pv(op, 0), pv(op, 1), pv(op, 2), pv(op, 3), pv(op, 4));
        }
        "RESHAPE" => { let n = pv(op, 0); s[o0] = s[a][..n].to_vec(); }
        "CONV2D" => {
            s[o0] = conv2d_hwc(&s[a], &s[b], &s[c], pv(op, 0), pv(op, 1), pv(op, 2),
                               pv(op, 3), pv(op, 4), pv(op, 5), pv(op, 6), pv(op, 7),
                               op.p[8], op.p[9]);
        }
        "DECONV2D" => {
            s[o0] = deconv2d_hwc(&s[a], &s[b], &s[c], pv(op, 0), pv(op, 1), pv(op, 2),
                                 pv(op, 3), pv(op, 4), pv(op, 5), pv(op, 6), pv(op, 7),
                                 op.p[8], op.p[9]);
        }
        "RESIZE2D" => {
            s[o0] = resize2d_hwc(&s[a], pv(op, 0), pv(op, 1), pv(op, 2), pv(op, 3), pv(op, 4),
                                 op.p[5] != 0);
        }
        "ADD_BWD" => { let v = s[a].clone(); s[o0] = v.clone(); s[o1] = v; }
        "SUB_BWD" => {
            let v = s[a].clone();
            let n: Vec<f64> = v.iter().map(|x| -x).collect();
            s[o0] = v;
            s[o1] = n;
        }
        "MUL_BWD" => {
            let (da, db) = mul_bwd(&s[a], &s[b], &s[c]);
            s[o0] = da;
            s[o1] = db;
        }
        "GELU_BWD" => { s[o0] = gelu_grad(&s[a], &s[b]); }
        "SILU_BWD" => { s[o0] = silu_bwd(&s[a], &s[b]); }
        "RELU_BWD" => { s[o0] = relu_bwd(&s[a], &s[b]); }
        "MATMUL_BWD" => {
            let (da, db) = mm_bwd(&s[a], &s[b], &s[c], pv(op, 0), pv(op, 1), pv(op, 2));
            s[o0] = da;
            s[o1] = db;
        }
        "MATMUL_BIAS_BWD" => {
            let (da, db, dbi) = mmb_bwd(&s[a], &s[b], &s[d], pv(op, 0), pv(op, 1), pv(op, 2));
            s[o0] = da;
            s[o1] = db;
            s[o2] = dbi;
        }
        "LAYERNORM_BWD" => {
            let (dx, dw, db) = ln_bwd(&s[a], &s[b], &s[c], pv(op, 0), pv(op, 1), pb(op, 2));
            s[o0] = dx;
            s[o1] = dw;
            s[o2] = db;
        }
        "SOFTMAX_BWD" => { s[o0] = sm_bwd(&s[a], &s[b], pv(op, 0), pv(op, 1)); }
        "TRANSPOSE_BWD" => { s[o0] = transpose2(&s[a], pv(op, 0), pv(op, 1)); }
        "CONCAT_BWD" => {
            let (da, db) = cat_bwd(&s[c], pv(op, 0), pv(op, 1), pv(op, 2), pv(op, 3), pv(op, 4));
            s[o0] = da;
            s[o1] = db;
        }
        "SLICE_BWD" => {
            s[o0] = slice_bwd(&s[b], pv(op, 0), pv(op, 1), pv(op, 2), pv(op, 3), pv(op, 4));
        }
        "RESHAPE_BWD" => { let n = pv(op, 0); s[o0] = s[b][..n].to_vec(); }
        "CONV2D_BWD" => {
            let (dx, dw, db) = conv2d_bwd(&s[a], &s[b], &s[c], pv(op, 0), pv(op, 1), pv(op, 2),
                                          pv(op, 3), pv(op, 4), pv(op, 5), pv(op, 6), pv(op, 7),
                                          op.p[8], op.p[9]);
            s[o0] = dx;
            s[o1] = dw;
            s[o2] = db;
        }
        "DECONV2D_BWD" => {
            let (dx, dw, db) = deconv2d_bwd(&s[a], &s[b], &s[c], pv(op, 0), pv(op, 1), pv(op, 2),
                                            pv(op, 3), pv(op, 4), pv(op, 5), pv(op, 6), pv(op, 7),
                                            op.p[8], op.p[9]);
            s[o0] = dx;
            s[o1] = dw;
            s[o2] = db;
        }
        "RESIZE2D_BWD" => {
            s[o0] = resize2d_bwd(&s[b], pv(op, 0), pv(op, 1), pv(op, 2), pv(op, 3), pv(op, 4),
                                 op.p[5] != 0);
        }
        "ADAM" => {
            let t = s[pv(op, 0)][0];
            let lr = s[pv(op, 1)][0];
            let (p2, m2, v2) = adam_step(&s[a], &s[b], &s[c], &s[d], t, lr, pb(op, 2), pb(op, 3));
            s[o0] = p2;
            s[o1] = m2;
            s[o2] = v2;
        }
        other => panic!("RustStep: unhandled op {other}"),
    }
}

fn run_all(s: &mut [Vec<f64>]) {
    for op in OPS.iter() {
        run_op(s, op);
    }
}

fn drive(args: &[String]) {
    let dir = &args[2];
    let steps: usize = args[3].parse().expect("steps");
    let lr: f64 = args[4].parse().expect("lr");
    if STEP_IDX == usize::MAX || LR_IDX == usize::MAX {
        panic!("--drive needs STEP and LR input streams");
    }
    let mut s: Vec<Vec<f64>> = SIZES.iter().map(|n| vec![0.0f64; *n]).collect();
    for (k, name) in IN_NAMES.iter().enumerate() {
        let i = IN_IDX[k];
        if i == STEP_IDX || i == LR_IDX {
            continue;
        }
        s[i] = read_f64_file(&format!("{dir}/{name}.f64"));
    }
    for step in 1..=steps {
        s[STEP_IDX][0] = step as f64;
        s[LR_IDX][0] = lr;
        run_all(&mut s);
        let loss = s[L_IDX].iter().sum::<f64>() / s[L_IDX].len().max(1) as f64;
        println!("loss {} {:.17e}", step, loss);
        for q in 0..PARAM_SRC.len() {
            s[PARAM_SRC[q]] = s[PARAM_P[q]].clone();
            s[PARAM_M[q]] = s[PARAM_MN[q]].clone();
            s[PARAM_V[q]] = s[PARAM_VN[q]].clone();
        }
    }
    for (q, name) in PARAM_NAMES.iter().enumerate() {
        let v = &s[PARAM_SRC[q]];
        let mut buf = Vec::with_capacity(v.len() * 4);
        for x in v {
            buf.extend_from_slice(&(*x as f32).to_le_bytes());
        }
        std::fs::write(format!("{dir}/trained_{name}.f32"), buf).expect("write trained param");
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.get(1).map(|s| s == "--drive").unwrap_or(false) {
        drive(&args);
        return;
    }
    let mut s: Vec<Vec<f64>> = SIZES.iter().map(|n| vec![0.0f64; *n]).collect();
    let mut ai = 1usize;
    for (k, _) in IN_NAMES.iter().enumerate() {
        s[IN_IDX[k]] = read_f64_file(&args[ai]);
        ai += 1;
    }
    run_all(&mut s);
    for (k, _) in OUT_NAMES.iter().enumerate() {
        write_f64_file(&args[ai], &s[OUT_IDX[k]]);
        ai += 1;
    }
}
"#;
