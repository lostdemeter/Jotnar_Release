//! Indexed-stream trainer: the same math as `emit-train`, but every stream is
//! a slot in `s: Vec<Vec<f32>>`.
//!
//! Two renderers share one tape builder:
//!
//! - `emit_plan` emits a **table-driven** runtime: one `OPS` array of
//!   `Op { mn, a, b, c, out, p }` records plus `forward`/`backward` loops over
//!   it. That keeps `main` small, so builds are seconds instead of minutes.
//! - `emit_plan_linear` emits the previous straight-line form (one line per op)
//!   and exists as the bit-for-bit regression oracle for the table renderer.
//!
//! Step-1 loss must match `emit-train` exactly. The table renderer also carries
//! the plan-file runtime used by the host training driver.

use crate::asm;
use crate::codegen::infer::infer_shapes;
use crate::codegen::train::HELPERS;
use crate::codegen::CompileOptions;
use crate::error::{Error, Result};
use crate::payload::Feeds;

#[derive(Clone, Copy)]
enum Kind {
    Matmul,
    MatmulBias,
    Gelu,
    Silu,
    Relu,
    Sigmoid,
    Add,
    Sub,
    Mul,
    Layernorm,
    Softmax,
    Transpose,
    Concat,
    Slice,
    Reshape,
    Conv2d,
    Deconv2d,
    Resize2d,
}

impl Kind {
    fn tag(self) -> &'static str {
        match self {
            Kind::Matmul => "Matmul",
            Kind::MatmulBias => "MatmulBias",
            Kind::Gelu => "Gelu",
            Kind::Silu => "Silu",
            Kind::Relu => "Relu",
            Kind::Sigmoid => "Sigmoid",
            Kind::Add => "Add",
            Kind::Sub => "Sub",
            Kind::Mul => "Mul",
            Kind::Layernorm => "Layernorm",
            Kind::Softmax => "Softmax",
            Kind::Transpose => "Transpose",
            Kind::Concat => "Concat",
            Kind::Slice => "Slice",
            Kind::Reshape => "Reshape",
            Kind::Conv2d => "Conv2d",
            Kind::Deconv2d => "Deconv2d",
            Kind::Resize2d => "Resize2d",
        }
    }
}

struct Node {
    kind: Kind,
    a: u32,
    b: u32,
    c: u32,
    out: u32,
    p: [i64; 12],
    fwd: String,
    bwd: String,
}

fn shape(
    streams: &std::collections::HashMap<String, crate::codegen::infer::StreamInfo>,
    n: &str,
) -> Result<Vec<usize>> {
    streams
        .get(n)
        .ok_or_else(|| Error::asm(format!("emit-plan: unknown stream '{n}'")))
        .and_then(|s| s.static_shape(n))
}

fn lit_i64(args: &[String], i: usize, op: &str) -> Result<i64> {
    args.get(i)
        .and_then(|a| a.parse::<i64>().ok())
        .ok_or_else(|| Error::asm(format!("emit-plan: {op} needs a literal at arg {i}")))
}

fn parr(v: &[i64]) -> [i64; 12] {
    let mut p = [0i64; 12];
    for (i, x) in v.iter().enumerate().take(12) {
        p[i] = *x;
    }
    p
}

struct Tape {
    nodes: Vec<Node>,
    names: Vec<String>,
    sizes: Vec<usize>,
    in_idx: Vec<usize>,
    l_idx: usize,
    t_idx: usize,
    params: Vec<String>,
    param_idx: Vec<usize>,
}

/// Build the tape once; both renderers consume the same node list. Keeping the
/// forward/backward strings and the table parameters on the same node is what
/// keeps the two forms from drifting.
fn build_tape(text: &str, opts: &CompileOptions, sample: Feeds) -> Result<Tape> {
    let bound = asm::assemble(text, &opts.asm)?;
    let streams = infer_shapes(&bound, &sample)?;
    let params: Vec<String> = match bound.config.get("train") {
        Some(s) => s
            .split(',')
            .map(|x| x.trim().to_string())
            .filter(|x| !x.is_empty())
            .collect(),
        None => return Err(Error::asm("emit-plan needs CONFIG train p1,p2,...")),
    };

    // stream index table, inputs first in declaration order
    let mut names: Vec<String> = bound.inputs.iter().map(|d| d.name.clone()).collect();
    for ins in &bound.instrs {
        for o in &ins.outs {
            if !names.contains(o) {
                names.push(o.clone());
            }
        }
    }
    let idx = |n: &str| -> Result<usize> {
        names
            .iter()
            .position(|x| x == n)
            .ok_or_else(|| Error::asm(format!("emit-plan: '{n}' not a stream")))
    };
    let sizes: Vec<usize> = names
        .iter()
        .map(|n| streams[n].elems().ok_or_else(|| Error::asm("dynamic")))
        .collect::<Result<_>>()?;
    let in_idx: Vec<usize> = bound
        .inputs
        .iter()
        .map(|d| idx(&d.name))
        .collect::<Result<_>>()?;
    let t_idx = idx("T")?;
    let l_idx = idx("L")?;
    let eps = bound.config.get_f64("eps_ln").unwrap_or(1e-5) as f32;

    let mut nodes: Vec<Node> = Vec::new();
    for ins in &bound.instrs {
        if ins.mn.starts_with("__") {
            return Err(Error::unimplemented(format!(
                "emit-plan: {} unsupported",
                ins.mn
            )));
        }
        let o = idx(&ins.outs[0])?;
        // position 0/1 may be literals for structural ops (RESHAPE2(S,16,1)),
        // so resolve leniently and let the arm that needs a stream use it.
        let pos = |i: usize| {
            ins.args
                .get(i)
                .and_then(|n| names.iter().position(|x| x == n))
        };
        let a = pos(0).unwrap_or(0);
        let b = pos(1).unwrap_or(0);
        let (an, bn) = (
            ins.args.get(0).cloned().unwrap_or_default(),
            ins.args.get(1).cloned().unwrap_or_default(),
        );
        let (kind, c, p, fwd, bwd) = match ins.mn.as_str() {
            "MATMUL" | "MATMUL_BIAS" => {
                let ash = shape(&streams, &an)?;
                let bsh = shape(&streams, &bn)?;
                let (m, k, n) = (ash[0], ash[1], bsh[1]);
                if ins.mn == "MATMUL" {
                    (
                        Kind::Matmul,
                        0,
                        parr(&[m as i64, k as i64, n as i64]),
                        format!("        s[{o}] = mm(&s[{a}], &s[{b}], {m}, {k}, {n});"),
                        format!("        {{ let dout = g[{o}].clone(); let (da, db) = mm_bwd(&s[{a}], &s[{b}], &dout, {m}, {k}, {n}); add_into(&mut g[{a}], &da); add_into(&mut g[{b}], &db); }}"),
                    )
                } else {
                    let c = idx(&ins.args[2])?;
                    (
                        Kind::MatmulBias,
                        c as u32,
                        parr(&[m as i64, k as i64, n as i64]),
                        format!("        s[{o}] = mmb(&s[{a}], &s[{b}], &s[{c}], {m}, {k}, {n});"),
                        format!("        {{ let dout = g[{o}].clone(); let (da, db, db2) = mmb_bwd(&s[{a}], &s[{b}], &dout, {m}, {k}, {n}); add_into(&mut g[{a}], &da); add_into(&mut g[{b}], &db); add_into(&mut g[{c}], &db2); }}"),
                    )
                }
            }
            "GELU" | "SILU" | "RELU" | "SIGMOID" => {
                let (kind, fv, bv) = match ins.mn.as_str() {
                    "GELU" => (Kind::Gelu, "gelu_vec", "gelu_grad"),
                    "SILU" => (Kind::Silu, "silu_v", "silu_bwd"),
                    "RELU" => (Kind::Relu, "relu_v", "relu_bwd"),
                    _ => (Kind::Sigmoid, "sigmoid_v", "sigmoid_bwd"),
                };
                (
                    kind,
                    0,
                    parr(&[]),
                    format!("        s[{o}] = {fv}(&s[{a}]);"),
                    format!("        {{ let dout = g[{o}].clone(); add_into(&mut g[{a}], &{bv}(&s[{a}], &dout)); }}"),
                )
            }
            "ADD" | "SUB" | "MUL" => {
                let (kind, fn_) = match ins.mn.as_str() {
                    "ADD" => (Kind::Add, "add2"),
                    "SUB" => (Kind::Sub, "sub2"),
                    _ => (Kind::Mul, "mul2"),
                };
                let body = match ins.mn.as_str() {
                    "ADD" => format!("let dout = g[{o}].clone(); add_into(&mut g[{a}], &dout); add_into(&mut g[{b}], &dout);"),
                    "SUB" => format!("let dout = g[{o}].clone(); add_into(&mut g[{a}], &dout); sub_into(&mut g[{b}], &dout);"),
                    _ => format!("let dout = g[{o}].clone(); let da = mul2(&s[{b}], &dout); let db = mul2(&s[{a}], &dout); add_into(&mut g[{a}], &da); add_into(&mut g[{b}], &db);"),
                };
                (
                    kind,
                    0,
                    parr(&[]),
                    format!("        s[{o}] = {fn_}(&s[{a}], &s[{b}]);"),
                    format!("        {{ {body} }}"),
                )
            }
            "LAYERNORM" => {
                let xsh = shape(&streams, &an)?;
                let (rows, cols) = (xsh[0], xsh[1]);
                let c = idx(&ins.args[2])?;
                (
                    Kind::Layernorm,
                    c as u32,
                    parr(&[rows as i64, cols as i64, eps.to_bits() as i64]),
                    format!("        s[{o}] = ln(&s[{a}], &s[{b}], &s[{c}], {rows}, {cols}, {eps}f32);"),
                    format!("        {{ let dout = g[{o}].clone(); let (dx, dw, db) = ln_bwd(&s[{a}], &s[{b}], &dout, {rows}, {cols}, {eps}f32); add_into(&mut g[{a}], &dx); add_into(&mut g[{b}], &dw); add_into(&mut g[{c}], &db); }}"),
                )
            }
            "SOFTMAX" | "SOFTMAX_WIDE" => {
                let xsh = shape(&streams, &an)?;
                let (rows, cols) = (xsh[0], xsh[1]);
                (
                    Kind::Softmax,
                    0,
                    parr(&[rows as i64, cols as i64]),
                    format!("        s[{o}] = sm(&s[{a}], {rows}, {cols});"),
                    format!("        {{ let dout = g[{o}].clone(); add_into(&mut g[{a}], &sm_bwd(&s[{o}], &dout, {rows}, {cols})); }}"),
                )
            }
            "TRANSPOSE" => {
                let xsh = shape(&streams, &an)?;
                let (r, c) = (xsh[0], xsh[1]);
                (
                    Kind::Transpose,
                    0,
                    parr(&[r as i64, c as i64]),
                    format!("        s[{o}] = tr(&s[{a}], {r}, {c});"),
                    format!("        {{ let dout = g[{o}].clone(); add_into(&mut g[{a}], &tr(&dout, {c}, {r})); }}"),
                )
            }
            "CONCAT" => {
                let ash = shape(&streams, &an)?;
                let bsh = shape(&streams, &bn)?;
                let axis = lit_i64(&ins.args, 2, "CONCAT")?;
                let (ra, ca) = if ash.len() == 1 {
                    (1, ash[0])
                } else {
                    (ash[0], ash[1])
                };
                let (rb, cb) = if bsh.len() == 1 {
                    (1, bsh[0])
                } else {
                    (bsh[0], bsh[1])
                };
                (
                    Kind::Concat,
                    0,
                    parr(&[ra as i64, ca as i64, rb as i64, cb as i64, axis]),
                    format!("        s[{o}] = cat2(&s[{a}], &s[{b}], {ra}, {ca}, {rb}, {cb}, {axis});"),
                    format!("        {{ let dout = g[{o}].clone(); let (da, db) = cat_bwd(&dout, {ra}, {ca}, {rb}, {cb}, {axis}); add_into(&mut g[{a}], &da); add_into(&mut g[{b}], &db); }}"),
                )
            }
            "SLICE" => {
                let xsh = shape(&streams, &an)?;
                let axis = lit_i64(&ins.args, 1, "SLICE")?;
                let st = lit_i64(&ins.args, 2, "SLICE")?;
                let en = lit_i64(&ins.args, 3, "SLICE")?;
                let (ra, ca) = if xsh.len() == 1 {
                    (1, xsh[0])
                } else {
                    (xsh[0], xsh[1])
                };
                (
                    Kind::Slice,
                    0,
                    parr(&[axis, st, en, ra as i64, ca as i64]),
                    format!("        s[{o}] = slice2(&s[{a}], {axis}, {st}, {en}, {ra}, {ca});"),
                    format!("        {{ let dout = g[{o}].clone(); add_into(&mut g[{a}], &slice_bwd(&dout, {axis}, {st}, {en}, {ra}, {ca})); }}"),
                )
            }
            "RESHAPE2" | "RESHAPE3" => {
                let n = sizes[o];
                (
                    Kind::Reshape,
                    0,
                    parr(&[n as i64]),
                    format!("        s[{o}] = reshape_copy(&s[{a}], {n});"),
                    format!("        {{ let dout = g[{o}].clone(); add_into(&mut g[{a}], &reshape_copy(&dout, {n})); }}"),
                )
            }
            "CONV2D" => {
                let xsh = shape(&streams, &an)?;
                let wsh = shape(&streams, &bn)?;
                let osh = shape(&streams, &ins.outs[0])?;
                let c = idx(&ins.args[2])?;
                let st = lit_i64(&ins.args, 3, "CONV2D")?;
                let pd = lit_i64(&ins.args, 4, "CONV2D")?;
                let (h, w, cin) = (xsh[0], xsh[1], xsh[2]);
                let (cout, kh, kw) = (wsh[0], wsh[1], wsh[2]);
                let (ho, wo) = (osh[0], osh[1]);
                (
                    Kind::Conv2d,
                    c as u32,
                    parr(&[h as i64, w as i64, cin as i64, cout as i64, kh as i64, kw as i64, ho as i64, wo as i64, st, pd]),
                    format!("        s[{o}] = conv2d(&s[{a}], &s[{b}], &s[{c}], {h}, {w}, {cin}, {cout}, {kh}, {kw}, {ho}, {wo}, {st}, {pd});"),
                    format!("        {{ let dout = g[{o}].clone(); let (dx, dw, dbb) = conv2d_bwd(&s[{a}], &s[{b}], &dout, {h}, {w}, {cin}, {cout}, {kh}, {kw}, {ho}, {wo}, {st}, {pd}); add_into(&mut g[{a}], &dx); add_into(&mut g[{b}], &dw); add_into(&mut g[{c}], &dbb); }}"),
                )
            }
            "DECONV2D" => {
                let xsh = shape(&streams, &an)?;
                let wsh = shape(&streams, &bn)?;
                let osh = shape(&streams, &ins.outs[0])?;
                let c = idx(&ins.args[2])?;
                let st = lit_i64(&ins.args, 3, "DECONV2D")?;
                let pd = lit_i64(&ins.args, 4, "DECONV2D")?;
                let (h, w, cin) = (xsh[0], xsh[1], xsh[2]);
                let (cout, kh, kw) = (wsh[0], wsh[1], wsh[2]);
                let (ho, wo) = (osh[0], osh[1]);
                (
                    Kind::Deconv2d,
                    c as u32,
                    parr(&[h as i64, w as i64, cin as i64, cout as i64, kh as i64, kw as i64, ho as i64, wo as i64, st, pd]),
                    format!("        s[{o}] = deconv2d(&s[{a}], &s[{b}], &s[{c}], {h}, {w}, {cin}, {cout}, {kh}, {kw}, {ho}, {wo}, {st}, {pd});"),
                    format!("        {{ let dout = g[{o}].clone(); let (dx, dw, dbb) = deconv2d_bwd(&s[{a}], &s[{b}], &dout, {h}, {w}, {cin}, {cout}, {kh}, {kw}, {ho}, {wo}, {st}, {pd}); add_into(&mut g[{a}], &dx); add_into(&mut g[{b}], &dw); add_into(&mut g[{c}], &dbb); }}"),
                )
            }
            "RESIZE2D" => {
                let xsh = shape(&streams, &an)?;
                let ho = lit_i64(&ins.args, 1, "RESIZE2D")?;
                let wo = lit_i64(&ins.args, 2, "RESIZE2D")?;
                let al_i = lit_i64(&ins.args, 3, "RESIZE2D")?;
                let al = if al_i == 0 { "false" } else { "true" };
                let (h, w, c) = (xsh[0], xsh[1], xsh[2]);
                (
                    Kind::Resize2d,
                    0,
                    parr(&[h as i64, w as i64, c as i64, ho, wo, al_i]),
                    format!("        s[{o}] = resize2d(&s[{a}], {h}, {w}, {c}, {ho}, {wo}, {al});"),
                    format!("        {{ let dout = g[{o}].clone(); add_into(&mut g[{a}], &resize2d_bwd(&dout, {h}, {w}, {c}, {ho}, {wo}, {al})); }}"),
                )
            }
            other => {
                return Err(Error::unimplemented(format!(
                    "emit-plan: no VJP emission for {other}"
                )))
            }
        };
        nodes.push(Node {
            kind,
            a: a as u32,
            b: b as u32,
            c,
            out: o as u32,
            p,
            fwd,
            bwd,
        });
    }

    let param_idx: Vec<usize> = params.iter().map(|p| idx(p)).collect::<Result<_>>()?;
    Ok(Tape {
        nodes,
        names,
        sizes,
        in_idx,
        l_idx,
        t_idx,
        params,
        param_idx,
    })
}

pub fn emit_plan(text: &str, opts: &CompileOptions, sample: Feeds) -> Result<String> {
    emit(text, opts, sample, true)
}

pub fn emit_plan_linear(text: &str, opts: &CompileOptions, sample: Feeds) -> Result<String> {
    emit(text, opts, sample, false)
}

fn emit(text: &str, opts: &CompileOptions, sample: Feeds, table: bool) -> Result<String> {
    let tape = build_tape(text, opts, sample)?;
    if table {
        Ok(render_table(&tape))
    } else {
        Ok(render_linear(&tape))
    }
}

fn render_linear(tape: &Tape) -> String {
    let sizes = &tape.sizes;
    let in_idx = &tape.in_idx;
    let l_idx = tape.l_idx;
    let t_idx = tape.t_idx;
    let param_idx = &tape.param_idx;
    let params = &tape.params;
    let nodes = &tape.nodes;
    let mut src = String::new();
    src.push_str("// generated by jotnar emit-plan (indexed stream store + VJPs + Adam)\n");
    src.push_str(HELPERS);
    src.push_str("\nfn main() {\n");
    src.push_str("    let args: Vec<String> = std::env::args().collect();\n");
    src.push_str("    let dir = &args[1];\n");
    src.push_str("    let steps: usize = args[2].parse().unwrap();\n");
    src.push_str("    let lr: f32 = args[3].parse().unwrap();\n");
    src.push_str(&format!(
        "    const SIZES: [usize; {}] = [{}];\n",
        sizes.len(),
        sizes
            .iter()
            .map(|n| n.to_string())
            .collect::<Vec<_>>()
            .join(", ")
    ));
    src.push_str(&format!(
        "    const NAMES: [&str; {}] = [{}];\n",
        tape.names.len(),
        tape.names
            .iter()
            .map(|n| format!("\"{n}\""))
            .collect::<Vec<_>>()
            .join(", ")
    ));
    src.push_str("    let mut s: Vec<Vec<f32>> = SIZES.iter().map(|n| zeros(*n)).collect();\n");
    // names are referenced via the node indices; only sizes matter here.
    src.push_str(&format!("    for i in [{}].iter() {{ s[*i] = load(&format!(\"{{}}/{{}}.f32\", dir, NAMES[*i])); }}\n", in_idx.iter().map(|i| i.to_string()).collect::<Vec<_>>().join(", ")));
    src.push_str(&format!(
        "    let mut m: Vec<Vec<f32>> = vec![zeros(0); {}];\n",
        sizes.len()
    ));
    src.push_str(&format!(
        "    let mut v: Vec<Vec<f32>> = vec![zeros(0); {}];\n",
        sizes.len()
    ));
    src.push_str(&format!(
        "    for i in [{}].iter() {{ m[*i] = zeros(SIZES[*i]); v[*i] = zeros(SIZES[*i]); }}\n",
        param_idx
            .iter()
            .map(|i| i.to_string())
            .collect::<Vec<_>>()
            .join(", ")
    ));
    src.push_str("    for step in 1..=steps {\n");
    for n in nodes {
        src.push_str(&n.fwd);
        src.push('\n');
    }
    src.push_str(&format!(
        "        let loss: f32 = s[{l_idx}].iter().sum::<f32>() / {} as f32;\n",
        sizes[t_idx]
    ));
    src.push_str("        let mut g: Vec<Vec<f32>> = SIZES.iter().map(|n| zeros(*n)).collect();\n");
    src.push_str(&format!(
        "        for x in g[{l_idx}].iter_mut() {{ *x = 1.0; }}\n"
    ));
    for n in nodes.iter().rev() {
        src.push_str(&n.bwd);
        src.push('\n');
    }
    src.push_str(&format!("        for i in [{}].iter() {{ adam(&mut s[*i], &g[*i].clone(), &mut m[*i], &mut v[*i], step as f32, lr); }}\n", param_idx.iter().map(|i| i.to_string()).collect::<Vec<_>>().join(", ")));
    src.push_str(
        "        if step % 10 == 0 || step == 1 { println!(\"step {step} loss {loss:.6}\"); }\n",
    );
    src.push_str("    }\n");
    for (p, i) in params.iter().zip(param_idx) {
        src.push_str(&format!(
            "    save(&format!(\"{{}}/trained_{p}.f32\", dir), &s[{i}]);\n"
        ));
    }
    src.push_str("}\n");
    src
}

fn render_table(tape: &Tape) -> String {
    let names = &tape.names;
    let sizes = &tape.sizes;
    let in_idx = &tape.in_idx;
    let l_idx = tape.l_idx;
    let t_idx = tape.t_idx;
    let param_idx = &tape.param_idx;
    let params = &tape.params;
    let nodes = &tape.nodes;
    let mut src = String::new();
    src.push_str("// generated by jotnar emit-plan (table-driven runtime + plan runner)\n");
    src.push_str(HELPERS);
    src.push_str(TABLE_RUNTIME);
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
        in_idx.len(),
        in_idx
            .iter()
            .map(|i| i.to_string())
            .collect::<Vec<_>>()
            .join(", ")
    ));
    src.push_str(&format!(
        "const IN_NAMES: [&str; {}] = [{}];\n",
        in_idx.len(),
        in_idx
            .iter()
            .map(|i| format!("\"{}\"", names[*i]))
            .collect::<Vec<_>>()
            .join(", ")
    ));
    src.push_str(&format!(
        "const STREAM_NAMES: [&str; {}] = [{}];\n",
        names.len(),
        names
            .iter()
            .map(|n| format!("\"{n}\""))
            .collect::<Vec<_>>()
            .join(", ")
    ));
    src.push_str(&format!(
        "const PARAM_IDX: [usize; {}] = [{}];\n",
        param_idx.len(),
        param_idx
            .iter()
            .map(|i| i.to_string())
            .collect::<Vec<_>>()
            .join(", ")
    ));
    src.push_str(&format!(
        "const PARAM_NAMES: [&str; {}] = [{}];\n",
        params.len(),
        params
            .iter()
            .map(|p| format!("\"{p}\""))
            .collect::<Vec<_>>()
            .join(", ")
    ));
    src.push_str(&format!("const L_IDX: usize = {l_idx};\n"));
    src.push_str(&format!("const T_LEN: usize = {};\n", sizes[t_idx]));
    src.push_str(&format!("static OPS: [Op; {}] = [\n", nodes.len()));
    for n in nodes {
        let p =
            n.p.iter()
                .map(|x| x.to_string())
                .collect::<Vec<_>>()
                .join(", ");
        src.push_str(&format!(
            "    Op {{ mn: Mn::{}, a: {}, b: {}, c: {}, out: {}, p: [{}] }},\n",
            n.kind.tag(),
            n.a,
            n.b,
            n.c,
            n.out,
            p
        ));
    }
    src.push_str("];\n");
    src.push_str(MAIN);
    src
}

/// The table runtime: forward/backward loops, the Adam variant that takes the
/// schedule's betas, a tiny JSON reader, SHA-256, and the plan runner.
const TABLE_RUNTIME: &str = r#"

#[allow(dead_code)]
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
enum Mn {
    Matmul, MatmulBias, Gelu, Silu, Relu, Sigmoid, Add, Sub, Mul, Layernorm,
    Softmax, Transpose, Concat, Slice, Reshape, Conv2d, Deconv2d, Resize2d,
}

#[derive(Clone, Copy)]
struct Op { mn: Mn, a: u32, b: u32, c: u32, out: u32, p: [i64; 12] }

#[inline(always)]
fn pv(op: &Op, i: usize) -> usize { op.p[i] as usize }

fn forward(s: &mut [Vec<f32>], op: &Op) {
    let (a, b, c, o) = (op.a as usize, op.b as usize, op.c as usize, op.out as usize);
    match op.mn {
        Mn::Matmul => { let (m, k, n) = (pv(op,0), pv(op,1), pv(op,2)); s[o] = mm(&s[a], &s[b], m, k, n); }
        Mn::MatmulBias => { let (m, k, n) = (pv(op,0), pv(op,1), pv(op,2)); s[o] = mmb(&s[a], &s[b], &s[c], m, k, n); }
        Mn::Gelu => s[o] = gelu_vec(&s[a]),
        Mn::Silu => s[o] = silu_v(&s[a]),
        Mn::Relu => s[o] = relu_v(&s[a]),
        Mn::Sigmoid => s[o] = sigmoid_v(&s[a]),
        Mn::Add => s[o] = add2(&s[a], &s[b]),
        Mn::Sub => s[o] = sub2(&s[a], &s[b]),
        Mn::Mul => s[o] = mul2(&s[a], &s[b]),
        Mn::Layernorm => s[o] = ln(&s[a], &s[b], &s[c], pv(op,0), pv(op,1), f32::from_bits(op.p[2] as u32)),
        Mn::Softmax => s[o] = sm(&s[a], pv(op,0), pv(op,1)),
        Mn::Transpose => s[o] = tr(&s[a], pv(op,0), pv(op,1)),
        Mn::Concat => s[o] = cat2(&s[a], &s[b], pv(op,0), pv(op,1), pv(op,2), pv(op,3), pv(op,4)),
        Mn::Slice => s[o] = slice2(&s[a], pv(op,0), pv(op,1), pv(op,2), pv(op,3), pv(op,4)),
        Mn::Reshape => s[o] = reshape_copy(&s[a], pv(op,0)),
        Mn::Conv2d => s[o] = conv2d(&s[a], &s[b], &s[c], pv(op,0), pv(op,1), pv(op,2), pv(op,3), pv(op,4), pv(op,5), pv(op,6), pv(op,7), op.p[8], op.p[9]),
        Mn::Deconv2d => s[o] = deconv2d(&s[a], &s[b], &s[c], pv(op,0), pv(op,1), pv(op,2), pv(op,3), pv(op,4), pv(op,5), pv(op,6), pv(op,7), op.p[8], op.p[9]),
        Mn::Resize2d => s[o] = resize2d(&s[a], pv(op,0), pv(op,1), pv(op,2), pv(op,3), pv(op,4), op.p[5] != 0),
    }
}

fn backward(s: &[Vec<f32>], g: &mut [Vec<f32>], op: &Op) {
    let (a, b, c, o) = (op.a as usize, op.b as usize, op.c as usize, op.out as usize);
    match op.mn {
        Mn::Matmul => {
            let dout = g[o].clone();
            let (da, db) = mm_bwd(&s[a], &s[b], &dout, pv(op,0), pv(op,1), pv(op,2));
            add_into(&mut g[a], &da); add_into(&mut g[b], &db);
        }
        Mn::MatmulBias => {
            let dout = g[o].clone();
            let (da, db, dbi) = mmb_bwd(&s[a], &s[b], &dout, pv(op,0), pv(op,1), pv(op,2));
            add_into(&mut g[a], &da); add_into(&mut g[b], &db); add_into(&mut g[c], &dbi);
        }
        Mn::Gelu => { let dout = g[o].clone(); add_into(&mut g[a], &gelu_grad(&s[a], &dout)); }
        Mn::Silu => { let dout = g[o].clone(); add_into(&mut g[a], &silu_bwd(&s[a], &dout)); }
        Mn::Relu => { let dout = g[o].clone(); add_into(&mut g[a], &relu_bwd(&s[a], &dout)); }
        Mn::Sigmoid => { let dout = g[o].clone(); add_into(&mut g[a], &sigmoid_bwd(&s[a], &dout)); }
        Mn::Add => { let dout = g[o].clone(); add_into(&mut g[a], &dout); add_into(&mut g[b], &dout); }
        Mn::Sub => { let dout = g[o].clone(); add_into(&mut g[a], &dout); sub_into(&mut g[b], &dout); }
        Mn::Mul => {
            let dout = g[o].clone();
            let da = mul2(&s[b], &dout); let db = mul2(&s[a], &dout);
            add_into(&mut g[a], &da); add_into(&mut g[b], &db);
        }
        Mn::Layernorm => {
            let dout = g[o].clone();
            let (dx, dw, db) = ln_bwd(&s[a], &s[b], &dout, pv(op,0), pv(op,1), f32::from_bits(op.p[2] as u32));
            add_into(&mut g[a], &dx); add_into(&mut g[b], &dw); add_into(&mut g[c], &db);
        }
        Mn::Softmax => { let dout = g[o].clone(); add_into(&mut g[a], &sm_bwd(&s[o], &dout, pv(op,0), pv(op,1))); }
        Mn::Transpose => { let dout = g[o].clone(); add_into(&mut g[a], &tr(&dout, pv(op,1), pv(op,0))); }
        Mn::Concat => {
            let dout = g[o].clone();
            let (da, db) = cat_bwd(&dout, pv(op,0), pv(op,1), pv(op,2), pv(op,3), pv(op,4));
            add_into(&mut g[a], &da); add_into(&mut g[b], &db);
        }
        Mn::Slice => { let dout = g[o].clone(); add_into(&mut g[a], &slice_bwd(&dout, pv(op,0), pv(op,1), pv(op,2), pv(op,3), pv(op,4))); }
        Mn::Reshape => { let dout = g[o].clone(); add_into(&mut g[a], &reshape_copy(&dout, pv(op,0))); }
        Mn::Conv2d => {
            let dout = g[o].clone();
            let (dx, dw, dbb) = conv2d_bwd(&s[a], &s[b], &dout, pv(op,0), pv(op,1), pv(op,2), pv(op,3), pv(op,4), pv(op,5), pv(op,6), pv(op,7), op.p[8], op.p[9]);
            add_into(&mut g[a], &dx); add_into(&mut g[b], &dw); add_into(&mut g[c], &dbb);
        }
        Mn::Deconv2d => {
            let dout = g[o].clone();
            let (dx, dw, dbb) = deconv2d_bwd(&s[a], &s[b], &dout, pv(op,0), pv(op,1), pv(op,2), pv(op,3), pv(op,4), pv(op,5), pv(op,6), pv(op,7), op.p[8], op.p[9]);
            add_into(&mut g[a], &dx); add_into(&mut g[b], &dw); add_into(&mut g[c], &dbb);
        }
        Mn::Resize2d => { let dout = g[o].clone(); add_into(&mut g[a], &resize2d_bwd(&dout, pv(op,0), pv(op,1), pv(op,2), pv(op,3), pv(op,4), op.p[5] != 0)); }
    }
}

fn adam2(p: &mut [f32], g: &[f32], m: &mut [f32], v: &mut [f32], t: f32, lr: f32, b1: f32, b2: f32) {
    let mh = 1.0 - b1.powf(t); let vh = 1.0 - b2.powf(t);
    for i in 0..p.len() {
        m[i] = b1*m[i] + (1.0-b1)*g[i];
        v[i] = b2*v[i] + (1.0-b2)*g[i]*g[i];
        p[i] -= lr * (m[i]/mh) / ((v[i]/vh).sqrt() + 1e-8);
    }
}

fn fresh() -> Vec<Vec<f32>> { SIZES.iter().map(|n| zeros(*n)).collect() }

fn zero_streams(g: &mut [Vec<f32>]) {
    for v in g.iter_mut() { for x in v.iter_mut() { *x = 0.0; } }
}

fn stream_idx(name: &str) -> Option<usize> { STREAM_NAMES.iter().position(|n| *n == name) }

fn load_inputs(s: &mut [Vec<f32>], dir: &str) {
    for (i, name) in IN_IDX.iter().zip(IN_NAMES.iter()) {
        s[*i] = load(&format!("{}/{}.f32", dir, name));
    }
}

fn is_param(i: usize) -> bool { PARAM_IDX.iter().any(|p| *p == i) }

/// Reload the graph inputs but leave trainable parameters (and their moments)
/// alone. Val dirs carry the initial S* files too; loading them would silently
/// reset the model after every evaluation.
fn load_fixed_inputs(s: &mut [Vec<f32>], dir: &str) {
    for (i, name) in IN_IDX.iter().zip(IN_NAMES.iter()) {
        if !is_param(*i) { s[*i] = load(&format!("{}/{}.f32", dir, name)); }
    }
}

/// Load the shared streams (frozen weights + trainable params) from `dir`,
/// skipping the per-frame input positions.
fn load_weights(s: &mut [Vec<f32>], dir: &str, frame_pos: &[usize]) {
    for p in 0..IN_IDX.len() {
        if !frame_pos.contains(&p) {
            s[IN_IDX[p]] = load(&format!("{}/{}.f32", dir, IN_NAMES[p]));
        }
    }
}

/// Load only the per-frame streams from a frame directory.
fn load_frame(s: &mut [Vec<f32>], dir: &str, frame_pos: &[usize]) {
    for p in frame_pos {
        s[IN_IDX[*p]] = load(&format!("{}/{}.f32", dir, IN_NAMES[*p]));
    }
}

fn run_forward(s: &mut [Vec<f32>]) {
    for op in OPS.iter() { forward(s, op); }
}

fn run_loss(s: &mut [Vec<f32>]) -> f32 {
    run_forward(s);
    s[L_IDX].iter().sum::<f32>() / T_LEN as f32
}

fn clip_grads(g: &mut [Vec<f32>], limit: f32) {
    let mut sum = 0.0f64;
    for i in PARAM_IDX.iter() { for x in g[*i].iter() { sum += (*x as f64) * (*x as f64); } }
    let norm = sum.sqrt() as f32;
    if norm > limit && norm > 0.0 {
        let scale = limit / norm;
        for i in PARAM_IDX.iter() { for x in g[*i].iter_mut() { *x *= scale; } }
    }
}

fn param_hash(v: &[f32]) -> String {
    let mut b = Vec::with_capacity(v.len() * 4);
    for x in v { b.extend_from_slice(&x.to_le_bytes()); }
    sha256_hex(&b)
}

// --- depth metrics ---------------------------------------------------------

#[derive(Clone, Copy)]
struct Metrics {
    n: u64,
    n_valid: u64,
    mse: f64,
    rmse: f64,
    mae: f64,
    abs_rel: f64,
    log10: f64,
    delta1: f64,
    delta2: f64,
    delta3: f64,
    corr: f64,
}

#[derive(Default, Clone, Copy)]
struct MetricAcc {
    n: u64,
    n_valid: u64,
    sum_x: f64,
    sum_y: f64,
    sum_xx: f64,
    sum_yy: f64,
    sum_xy: f64,
    sum_abs: f64,
    sum_sq: f64,
    sum_abs_rel: f64,
    sum_log10: f64,
    d1: u64,
    d2: u64,
    d3: u64,
}

impl MetricAcc {
    fn add(&mut self, pred: &[f32], target: &[f32]) {
        for (p, t) in pred.iter().zip(target.iter()) {
            let (p, t) = (*p as f64, *t as f64);
            self.n += 1;
            self.sum_x += p;
            self.sum_y += t;
            self.sum_xx += p * p;
            self.sum_yy += t * t;
            self.sum_xy += p * t;
            self.sum_abs += (p - t).abs();
            self.sum_sq += (p - t) * (p - t);
            if t > 1e-8 && p > 1e-8 {
                self.n_valid += 1;
                let ratio = (p / t).max(t / p);
                self.sum_abs_rel += (p - t).abs() / t;
                self.sum_log10 += (p.log10() - t.log10()).abs();
                if ratio < 1.25 { self.d1 += 1; }
                if ratio < 1.25 * 1.25 { self.d2 += 1; }
                if ratio < 1.25 * 1.25 * 1.25 { self.d3 += 1; }
            }
        }
    }

    fn finish(&self) -> Option<Metrics> {
        if self.n == 0 { return None; }
        let n = self.n as f64;
        let vx = n * self.sum_xx - self.sum_x * self.sum_x;
        let vy = n * self.sum_yy - self.sum_y * self.sum_y;
        let cov = n * self.sum_xy - self.sum_x * self.sum_y;
        let corr = if vx > 0.0 && vy > 0.0 { cov / (vx.sqrt() * vy.sqrt()) } else { 0.0 };
        let nv = self.n_valid.max(1) as f64;
        Some(Metrics {
            n: self.n,
            n_valid: self.n_valid,
            mse: self.sum_sq / n,
            rmse: (self.sum_sq / n).sqrt(),
            mae: self.sum_abs / n,
            abs_rel: self.sum_abs_rel / nv,
            log10: self.sum_log10 / nv,
            delta1: self.d1 as f64 / nv,
            delta2: self.d2 as f64 / nv,
            delta3: self.d3 as f64 / nv,
            corr,
        })
    }
}

// --- manifests -------------------------------------------------------------

fn manifest_rows(rows: &mut Vec<String>, label: &str, dir: &str, names: &[String]) {
    for n in names {
        let path = format!("{}/{}.f32", dir, n);
        let data = std::fs::read(&path).unwrap_or_else(|e| die(&format!("read {path}: {e}")));
        if label.is_empty() {
            rows.push(format!("{} {} {}\n", n, data.len(), sha256_hex(&data)));
        } else {
            rows.push(format!("{}/{} {} {}\n", label, n, data.len(), sha256_hex(&data)));
        }
    }
}

fn manifest_hash(dir: &str, names: &[String]) -> String {
    let mut rows: Vec<String> = Vec::new();
    manifest_rows(&mut rows, "", dir, names);
    rows.sort();
    sha256_hex(rows.concat().as_bytes())
}

fn manifest_hash_multi(
    weights_label: &str,
    weights_dir: &str,
    weight_names: &[String],
    labels: &[String],
    dirs: &[String],
    frame_names: &[String],
) -> String {
    let mut rows: Vec<String> = Vec::new();
    manifest_rows(&mut rows, weights_label, weights_dir, weight_names);
    for (label, dir) in labels.iter().zip(dirs.iter()) {
        manifest_rows(&mut rows, label, dir, frame_names);
    }
    rows.sort();
    sha256_hex(rows.concat().as_bytes())
}

fn die(msg: &str) -> ! {
    eprintln!("trainer: {msg}");
    std::process::exit(3);
}

fn resolve(base: &str, p: &str) -> String {
    if std::path::Path::new(p).is_absolute() { p.to_string() }
    else if base.is_empty() || base == "." { p.to_string() }
    else { format!("{}/{}", base.trim_end_matches('/'), p) }
}

fn dirname(p: &str) -> String {
    match std::path::Path::new(p).parent() {
        Some(d) if !d.as_os_str().is_empty() => d.to_string_lossy().into_owned(),
        _ => ".".to_string(),
    }
}

fn json_escape(s: &str) -> String {
    let mut o = String::new();
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            '\r' => o.push_str("\\r"),
            '\t' => o.push_str("\\t"),
            c if (c as u32) < 0x20 => o.push_str(&format!("\\u{:04x}", c as u32)),
            c => o.push(c),
        }
    }
    o
}

// --- tiny JSON reader (plans are small and trusted) -----------------------

#[allow(dead_code)]
#[derive(Clone, Debug)]
enum J { Null, Bool(bool), Num(f64), Str(String), Arr(Vec<J>), Obj(Vec<(String, J)>) }

impl J {
    fn get(&self, k: &str) -> Option<&J> {
        match self { J::Obj(m) => m.iter().find(|(x, _)| x == k).map(|(_, v)| v), _ => None }
    }
    fn as_str(&self) -> Option<&str> { match self { J::Str(s) => Some(s), _ => None } }
    fn as_f64(&self) -> Option<f64> { match self { J::Num(n) => Some(*n), _ => None } }
    fn as_u64(&self) -> Option<u64> { self.as_f64().map(|n| n.max(0.0) as u64) }
    fn as_arr(&self) -> Option<&[J]> { match self { J::Arr(a) => Some(a), _ => None } }
}

struct Jp<'a> { b: &'a [u8], i: usize }

impl<'a> Jp<'a> {
    fn ws(&mut self) { while self.i < self.b.len() && (self.b[self.i] as char).is_whitespace() { self.i += 1; } }
    fn value(&mut self) -> J {
        self.ws();
        if self.i >= self.b.len() { return J::Null; }
        match self.b[self.i] {
            b'{' => {
                self.i += 1;
                let mut m = Vec::new();
                loop {
                    self.ws();
                    if self.i < self.b.len() && self.b[self.i] == b'}' { self.i += 1; break; }
                    let k = self.string();
                    self.ws();
                    if self.i < self.b.len() && self.b[self.i] == b':' { self.i += 1; }
                    let v = self.value();
                    m.push((k, v));
                    self.ws();
                    if self.i < self.b.len() && self.b[self.i] == b',' { self.i += 1; continue; }
                    if self.i < self.b.len() && self.b[self.i] == b'}' { self.i += 1; }
                    break;
                }
                J::Obj(m)
            }
            b'[' => {
                self.i += 1;
                let mut a = Vec::new();
                loop {
                    self.ws();
                    if self.i < self.b.len() && self.b[self.i] == b']' { self.i += 1; break; }
                    a.push(self.value());
                    self.ws();
                    if self.i < self.b.len() && self.b[self.i] == b',' { self.i += 1; continue; }
                    if self.i < self.b.len() && self.b[self.i] == b']' { self.i += 1; }
                    break;
                }
                J::Arr(a)
            }
            b'"' => J::Str(self.string()),
            b't' => { self.i += 4; J::Bool(true) }
            b'f' => { self.i += 5; J::Bool(false) }
            b'n' => { self.i += 4; J::Null }
            _ => {
                let st = self.i;
                while self.i < self.b.len() {
                    let c = self.b[self.i];
                    if c.is_ascii_digit() || c == b'-' || c == b'+' || c == b'.' || c == b'e' || c == b'E' { self.i += 1; } else { break; }
                }
                let t = std::str::from_utf8(&self.b[st..self.i]).unwrap_or("0");
                J::Num(t.parse().unwrap_or(0.0))
            }
        }
    }
    fn string(&mut self) -> String {
        self.ws();
        if self.i >= self.b.len() || self.b[self.i] != b'"' { return String::new(); }
        self.i += 1;
        let mut out: Vec<u8> = Vec::new();
        while self.i < self.b.len() {
            let c = self.b[self.i];
            self.i += 1;
            if c == b'"' { break; }
            if c != b'\\' { out.push(c); continue; }
            if self.i >= self.b.len() { break; }
            let e = self.b[self.i];
            self.i += 1;
            match e {
                b'"' => out.push(b'"'),
                b'\\' => out.push(b'\\'),
                b'/' => out.push(b'/'),
                b'b' => out.push(8),
                b'f' => out.push(12),
                b'n' => out.push(b'\n'),
                b'r' => out.push(b'\r'),
                b't' => out.push(b'\t'),
                b'u' => {
                    let mut code = 0u32;
                    for _ in 0..4 {
                        if self.i >= self.b.len() { break; }
                        let d = self.b[self.i];
                        self.i += 1;
                        code = (code << 4) | match d {
                            b'0'..=b'9' => (d - b'0') as u32,
                            b'a'..=b'f' => (d - b'a' + 10) as u32,
                            b'A'..=b'F' => (d - b'A' + 10) as u32,
                            _ => 0,
                        };
                    }
                    if let Some(ch) = char::from_u32(code) {
                        let mut buf = [0u8; 4];
                        out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                    }
                }
                other => out.push(other),
            }
        }
        String::from_utf8_lossy(&out).into_owned()
    }
}

fn parse_json(text: &str) -> J { Jp { b: text.as_bytes(), i: 0 }.value() }

// --- SHA-256 ---------------------------------------------------------------

const SHA_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

fn sha256_hex(data: &[u8]) -> String {
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];
    let bits = (data.len() as u64) * 8;
    let mut msg = data.to_vec();
    msg.push(0x80);
    while msg.len() % 64 != 56 { msg.push(0); }
    msg.extend_from_slice(&bits.to_be_bytes());
    for chunk in msg.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([chunk[4*i], chunk[4*i+1], chunk[4*i+2], chunk[4*i+3]]);
        }
        for i in 16..64 {
            let s0 = w[i-15].rotate_right(7) ^ w[i-15].rotate_right(18) ^ (w[i-15] >> 3);
            let s1 = w[i-2].rotate_right(17) ^ w[i-2].rotate_right(19) ^ (w[i-2] >> 10);
            w[i] = w[i-16].wrapping_add(s0).wrapping_add(w[i-7]).wrapping_add(s1);
        }
        let (mut a, mut b, mut c, mut d) = (h[0], h[1], h[2], h[3]);
        let (mut e, mut f, mut g, mut hh) = (h[4], h[5], h[6], h[7]);
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(SHA_K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g; g = f; f = e; e = d.wrapping_add(t1);
            d = c; c = b; b = a; a = t1.wrapping_add(t2);
        }
        h[0] = h[0].wrapping_add(a); h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c); h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e); h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g); h[7] = h[7].wrapping_add(hh);
    }
    let mut out = String::with_capacity(64);
    for x in h { out.push_str(&format!("{:08x}", x)); }
    out
}
"#;

/// Emitted `main`: legacy CLI (dir steps lr) plus the plan runner.
const MAIN: &str = r#"
fn run_legacy(dir: &str, steps: usize, lr: f32) {
    let mut s = fresh();
    load_inputs(&mut s, dir);
    let mut m: Vec<Vec<f32>> = vec![zeros(0); SIZES.len()];
    let mut v: Vec<Vec<f32>> = vec![zeros(0); SIZES.len()];
    for i in PARAM_IDX.iter() { m[*i] = zeros(SIZES[*i]); v[*i] = zeros(SIZES[*i]); }
    for step in 1..=steps {
        let loss = run_loss(&mut s);
        let mut g = fresh();
        for x in g[L_IDX].iter_mut() { *x = 1.0; }
        for op in OPS.iter().rev() { backward(&s, &mut g, op); }
        for i in PARAM_IDX.iter() {
            adam2(&mut s[*i], &g[*i].clone(), &mut m[*i], &mut v[*i], step as f32, lr, 0.9, 0.999);
        }
        if step % 10 == 0 || step == 1 { println!("step {step} loss {loss:.6}"); }
    }
    for (name, i) in PARAM_NAMES.iter().zip(PARAM_IDX.iter()) {
        save(&format!("{}/trained_{}.f32", dir, name), &s[*i]);
    }
}

fn lr_at(sched: &[(u64, f32)], step: u64, default: f32) -> f32 {
    for (until, lr) in sched { if step <= *until { return *lr; } }
    sched.last().map(|x| x.1).unwrap_or(default)
}

fn dir_list(j: &J, key: &str, base: &str) -> Option<(Vec<String>, Vec<String>)> {
    let v = j.get(key)?;
    match v {
        J::Str(s) => Some((vec![resolve(base, s)], vec![s.to_string()])),
        J::Arr(a) => {
            let mut dirs = Vec::new();
            let mut labels = Vec::new();
            for e in a {
                let s = e.as_str().unwrap_or_else(|| die(&format!("plan: {key} entries must be strings")));
                dirs.push(resolve(base, s));
                labels.push(s.to_string());
            }
            if dirs.is_empty() { die(&format!("plan: {key} is empty")); }
            Some((dirs, labels))
        }
        _ => die(&format!("plan: {key} must be a string or an array of strings")),
    }
}

struct ValPoint { step: usize, loss: f32, frames: usize, metrics: Option<Metrics> }

fn metrics_json(m: &Option<Metrics>) -> String {
    match m {
        None => "null".to_string(),
        Some(m) => format!(
            "{{\"n\":{},\"n_valid\":{},\"mse\":{},\"rmse\":{},\"mae\":{},\"abs_rel\":{},\"log10\":{},\"delta1\":{},\"delta2\":{},\"delta3\":{},\"corr\":{}}}",
            m.n, m.n_valid, m.mse, m.rmse, m.mae, m.abs_rel, m.log10, m.delta1, m.delta2, m.delta3, m.corr
        ),
    }
}

#[allow(clippy::too_many_arguments)]
fn write_run(
    path: &str, plan: &str, steps: usize, elapsed: f64,
    train_frames: usize, val_frames: usize, frames_per_step: usize,
    train: &[(usize, f32, f32)], val: &[ValPoint],
    params: &[(String, String)],
) {
    let mut o = String::new();
    o.push_str("{\n");
    o.push_str(&format!("  \"plan\": \"{}\",\n", json_escape(plan)));
    o.push_str(&format!("  \"steps\": {steps},\n"));
    o.push_str(&format!("  \"elapsed_s\": {:.3},\n", elapsed));
    o.push_str(&format!("  \"train_frames\": {train_frames},\n"));
    o.push_str(&format!("  \"val_frames\": {val_frames},\n"));
    o.push_str(&format!("  \"frames_per_step\": {frames_per_step},\n"));
    o.push_str("  \"train\": [");
    for (i, (step, loss, lr)) in train.iter().enumerate() {
        if i > 0 { o.push(','); }
        o.push_str(&format!("{{\"step\":{step},\"loss\":{loss},\"lr\":{lr}}}"));
    }
    o.push_str("],\n  \"val\": [");
    for (i, v) in val.iter().enumerate() {
        if i > 0 { o.push(','); }
        o.push_str(&format!(
            "{{\"step\":{},\"loss\":{},\"frames\":{},\"metrics\":{}}}",
            v.step, v.loss, v.frames, metrics_json(&v.metrics)
        ));
    }
    o.push_str("],\n  \"parameter_sha256\": {");
    for (i, (name, hash)) in params.iter().enumerate() {
        if i > 0 { o.push(','); }
        o.push_str(&format!("\"{}\":\"{}\"", json_escape(name), hash));
    }
    o.push_str("}\n}\n");
    std::fs::write(path, o).unwrap_or_else(|e| die(&format!("write {path}: {e}")));
}

fn run_plan(path: &str, rest: &[String]) {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| die(&format!("read {path}: {e}")));
    let j = parse_json(&text);
    let base = dirname(path);

    let mut steps = j.get("steps").and_then(J::as_u64).unwrap_or_else(|| die("plan: missing steps")) as usize;
    let (mut train_dirs, mut train_labels) = dir_list(&j, "train", &base)
        .unwrap_or_else(|| die("plan: missing train"));
    let (mut val_dirs, mut val_labels) = dir_list(&j, "val", &base)
        .unwrap_or_else(|| die("plan: missing val"));
    let frame_inputs: Vec<String> = j.get("frame_inputs").and_then(J::as_arr)
        .map(|a| a.iter().map(|v| v.as_str().unwrap_or_else(|| die("plan: frame_inputs must be strings")).to_string()).collect())
        .unwrap_or_default();
    let multi = !frame_inputs.is_empty();
    let weights_label = j.get("weights").and_then(J::as_str).map(|s| s.to_string());
    let weights_dir = weights_label.as_ref().map(|s| resolve(&base, s))
        .unwrap_or_else(|| train_dirs[0].clone());
    if multi && weights_label.is_none() { die("plan: multi-frame plans need a 'weights' dir"); }
    let mut frames_per_step = j.get("frames_per_step").and_then(J::as_u64).unwrap_or(0) as usize;
    let mut save_dir = j.get("save_dir").and_then(J::as_str).map(|p| resolve(&base, p))
        .unwrap_or_else(|| if multi { resolve(&base, "trained") } else { train_dirs[0].clone() });
    let ckpt_dir = j.get("checkpoint_dir").and_then(J::as_str).map(|p| resolve(&base, p)).unwrap_or_else(|| resolve(&base, "checkpoints"));
    let mut out_path = j.get("out").and_then(J::as_str).map(|p| resolve(&base, p)).unwrap_or_else(|| resolve(&base, "run.json"));
    let mut lr_override: Option<f32> = None;

    let mut k = 0;
    while k < rest.len() {
        match rest[k].as_str() {
            "--steps" => { k += 1; steps = rest.get(k).and_then(|s| s.parse().ok()).unwrap_or_else(|| die("--steps needs a number")); }
            "--lr" => { k += 1; lr_override = Some(rest.get(k).and_then(|s| s.parse().ok()).unwrap_or_else(|| die("--lr needs a number"))); }
            "--train" => {
                k += 1;
                let s = rest.get(k).cloned().unwrap_or_else(|| die("--train needs a dir"));
                let parts: Vec<String> = s.split(',').map(|x| x.trim().to_string()).filter(|x| !x.is_empty()).collect();
                if parts.is_empty() { die("--train needs a dir"); }
                train_labels = parts.clone();
                train_dirs = parts.iter().map(|p| resolve(&base, p)).collect();
            }
            "--val" => {
                k += 1;
                let s = rest.get(k).cloned().unwrap_or_else(|| die("--val needs a dir"));
                let parts: Vec<String> = s.split(',').map(|x| x.trim().to_string()).filter(|x| !x.is_empty()).collect();
                if parts.is_empty() { die("--val needs a dir"); }
                val_labels = parts.clone();
                val_dirs = parts.iter().map(|p| resolve(&base, p)).collect();
            }
            "--frames-per-step" => { k += 1; frames_per_step = rest.get(k).and_then(|s| s.parse().ok()).unwrap_or_else(|| die("--frames-per-step needs a number")); }
            "--save" => { k += 1; save_dir = rest.get(k).cloned().unwrap_or_else(|| die("--save needs a dir")); }
            "--out" => { k += 1; out_path = rest.get(k).cloned().unwrap_or_else(|| die("--out needs a file")); }
            other => die(&format!("unknown argument {other}")),
        }
        k += 1;
    }

    // --- hash gates: refuse on drift -------------------------------------
    if let Some(listing) = j.get("listing").and_then(J::as_str) {
        let p = resolve(&base, listing);
        let want = j.get("listing_sha256").and_then(J::as_str).unwrap_or_else(|| die("plan: listing without listing_sha256"));
        let got = std::fs::read(&p).map(|b| sha256_hex(&b)).unwrap_or_else(|e| die(&format!("read {p}: {e}")));
        if got != want { die(&format!("listing hash drift: {p} is {got}, plan wants {want}")); }
    }
    if let Some(shapes) = j.get("shapes").and_then(J::as_str) {
        let p = resolve(&base, shapes);
        let want = j.get("shapes_sha256").and_then(J::as_str).unwrap_or_else(|| die("plan: shapes without shapes_sha256"));
        let got = std::fs::read(&p).map(|b| sha256_hex(&b)).unwrap_or_else(|e| die(&format!("read {p}: {e}")));
        if got != want { die(&format!("shapes hash drift: {p} is {got}, plan wants {want}")); }
    }
    let mut needed: Vec<String> = IN_NAMES.iter().map(|s| s.to_string()).collect();
    for p in PARAM_NAMES.iter() { if !needed.iter().any(|x| x == p) { needed.push(p.to_string()); } }
    if multi {
        let weight_names: Vec<String> = needed.iter().filter(|n| !frame_inputs.contains(n)).cloned().collect();
        let missing: Vec<&String> = frame_inputs.iter().filter(|n| !needed.contains(n)).collect();
        if !missing.is_empty() { die(&format!("plan: frame inputs not in the graph: {missing:?}")); }
        if let Some(want) = j.get("data_sha256").and_then(J::as_str) {
            let got = manifest_hash_multi(
                weights_label.as_deref().unwrap_or(""), &weights_dir, &weight_names,
                &train_labels, &train_dirs, &frame_inputs,
            );
            if got != want { die(&format!("train data drift: {got} != {want}")); }
        }
        if let Some(want) = j.get("val_sha256").and_then(J::as_str) {
            let got = manifest_hash_multi(
                weights_label.as_deref().unwrap_or(""), &weights_dir, &weight_names,
                &val_labels, &val_dirs, &frame_inputs,
            );
            if got != want { die(&format!("val data drift: {got} != {want}")); }
        }
    } else {
        if let Some(want) = j.get("data_sha256").and_then(J::as_str) {
            let got = manifest_hash(&train_dirs[0], &needed);
            if got != want { die(&format!("train data drift in {}: {got} != {want}", train_dirs[0])); }
        }
        if let Some(want) = j.get("val_sha256").and_then(J::as_str) {
            let got = manifest_hash(&val_dirs[0], &needed);
            if got != want { die(&format!("val data drift in {}: {got} != {want}", val_dirs[0])); }
        }
    }

    // --- params, optimizer, schedule --------------------------------------
    let plan_params: Vec<String> = j.get("params").and_then(J::as_arr)
        .unwrap_or_else(|| die("plan: missing params"))
        .iter().map(|v| v.as_str().unwrap_or_else(|| die("plan: params must be strings")).to_string())
        .collect();
    if plan_params.len() != PARAM_NAMES.len() || plan_params.iter().zip(PARAM_NAMES.iter()).any(|(a, b)| a != b) {
        die("plan params do not match the emitted listing");
    }

    let opt = j.get("optimizer");
    if let Some(kind) = opt.and_then(|o| o.get("kind")).and_then(J::as_str) {
        if kind != "adam" { die(&format!("plan: unsupported optimizer '{kind}'")); }
    }
    let opt_f = |k: &str, d: f64| opt.and_then(|o| o.get(k)).and_then(J::as_f64).unwrap_or(d) as f32;
    let lr0 = opt_f("lr", 2e-4f64);
    let beta1 = opt_f("beta1", 0.9f64);
    let beta2 = opt_f("beta2", 0.999f64);
    let clip = opt_f("clip", 0.0f64);
    let mut sched: Vec<(u64, f32)> = Vec::new();
    if let Some(arr) = j.get("schedule").and_then(J::as_arr) {
        for e in arr {
            let until = e.get("until").and_then(J::as_u64).unwrap_or_else(|| die("schedule entry needs until"));
            let lr = e.get("lr").and_then(J::as_f64).unwrap_or_else(|| die("schedule entry needs lr")) as f32;
            sched.push((until, lr));
        }
    }
    let eval_every = j.get("eval_every").and_then(J::as_u64).unwrap_or(0);
    let checkpoint_every = j.get("checkpoint_every").and_then(J::as_u64).unwrap_or(0);

    // Frame input positions in the IN arrays.
    let frame_pos: Vec<usize> = if multi {
        let mut v = Vec::new();
        for n in &frame_inputs {
            let p = IN_NAMES.iter().position(|x| x == n)
                .unwrap_or_else(|| die(&format!("frame input '{n}' is not an IN stream")));
            if PARAM_IDX.iter().any(|i| *i == IN_IDX[p]) { die(&format!("frame input '{n}' is a trainable param")); }
            if v.contains(&p) { die(&format!("duplicate frame input '{n}'")); }
            v.push(p);
        }
        v
    } else { Vec::new() };

    // Metrics streams (optional).
    let pred_name = j.get("pred_stream").and_then(J::as_str).unwrap_or("OUT2");
    let target_name = j.get("target_stream").and_then(J::as_str).unwrap_or("T");
    let pred_i = stream_idx(pred_name);
    let target_i = stream_idx(target_name);
    let metric_idx = match (pred_i, target_i) {
        (Some(p), Some(t)) => Some((p, t)),
        _ => None,
    };

    // --- train ------------------------------------------------------------
    let mut s = fresh();
    if multi { load_weights(&mut s, &weights_dir, &frame_pos); }
    else { load_inputs(&mut s, &train_dirs[0]); }
    let mut m: Vec<Vec<f32>> = vec![zeros(0); SIZES.len()];
    let mut v: Vec<Vec<f32>> = vec![zeros(0); SIZES.len()];
    for i in PARAM_IDX.iter() { m[*i] = zeros(SIZES[*i]); v[*i] = zeros(SIZES[*i]); }

    let started = std::time::Instant::now();
    let mut train_curve: Vec<(usize, f32, f32)> = Vec::new();
    let mut val_curve: Vec<ValPoint> = Vec::new();
    let ntrain = train_dirs.len();
    let nval = val_dirs.len();
    let take = if multi { if frames_per_step == 0 { ntrain } else { frames_per_step.min(ntrain) } } else { 1 };

    for step in 1..=steps {
        let lr = lr_override.unwrap_or_else(|| lr_at(&sched, step as u64, lr0));
        let loss;
        let mut g: Vec<Vec<f32>>;
        if multi {
            let start = ((step - 1) * take) % ntrain;
            let mut acc = fresh();
            let mut gi = fresh();
            let mut loss_sum = 0.0f32;
            for f in 0..take {
                let fi = (start + f) % ntrain;
                load_frame(&mut s, &train_dirs[fi], &frame_pos);
                let l = run_loss(&mut s);
                loss_sum += l;
                zero_streams(&mut gi);
                for x in gi[L_IDX].iter_mut() { *x = 1.0; }
                for op in OPS.iter().rev() { backward(&s, &mut gi, op); }
                for i in PARAM_IDX.iter() { add_into(&mut acc[*i], &gi[*i]); }
            }
            let inv = 1.0 / take as f32;
            for i in PARAM_IDX.iter() { for x in acc[*i].iter_mut() { *x *= inv; } }
            loss = loss_sum / take as f32;
            g = acc;
        } else {
            loss = run_loss(&mut s);
            g = fresh();
            for x in g[L_IDX].iter_mut() { *x = 1.0; }
            for op in OPS.iter().rev() { backward(&s, &mut g, op); }
        }
        if clip > 0.0 { clip_grads(&mut g, clip); }
        for i in PARAM_IDX.iter() {
            adam2(&mut s[*i], &g[*i].clone(), &mut m[*i], &mut v[*i], step as f32, lr, beta1, beta2);
        }
        train_curve.push((step, loss, lr));
        if step % 10 == 0 || step == 1 { println!("step {step} loss {loss:.6}"); }

        if eval_every > 0 && step as u64 % eval_every == 0 {
            let mut acc = MetricAcc::default();
            let mut loss_sum = 0.0f32;
            for f in 0..nval {
                if multi { load_frame(&mut s, &val_dirs[f], &frame_pos); }
                else { load_fixed_inputs(&mut s, &val_dirs[0]); }
                let l = run_loss(&mut s);
                loss_sum += l;
                if let Some((pi, ti)) = metric_idx { acc.add(&s[pi], &s[ti]); }
            }
            let vl = loss_sum / nval as f32;
            if !multi { load_fixed_inputs(&mut s, &train_dirs[0]); }
            let metrics = acc.finish();
            let corr = metrics.map(|m| m.corr);
            val_curve.push(ValPoint { step, loss: vl, frames: nval, metrics });
            match corr {
                Some(c) => println!("step {step} val {vl:.6} corr {c:.6}"),
                None => println!("step {step} val {vl:.6}"),
            }
        }
        if checkpoint_every > 0 && step as u64 % checkpoint_every == 0 {
            std::fs::create_dir_all(&ckpt_dir).unwrap_or_else(|e| die(&format!("mkdir {ckpt_dir}: {e}")));
            for (name, i) in PARAM_NAMES.iter().zip(PARAM_IDX.iter()) {
                save(&format!("{}/ckpt_{}_{}.f32", ckpt_dir, step, name), &s[*i]);
            }
        }
    }

    let elapsed = started.elapsed().as_secs_f64();
    std::fs::create_dir_all(&save_dir).unwrap_or_else(|e| die(&format!("mkdir {save_dir}: {e}")));
    let mut hashes: Vec<(String, String)> = Vec::new();
    for (name, i) in PARAM_NAMES.iter().zip(PARAM_IDX.iter()) {
        save(&format!("{}/trained_{}.f32", save_dir, name), &s[*i]);
        hashes.push((name.to_string(), param_hash(&s[*i])));
    }
    write_run(&out_path, path, steps, elapsed, ntrain, nval, take, &train_curve, &val_curve, &hashes);
    println!("wrote {out_path} ({steps} steps, {:.3}s)", elapsed);
}

fn run_predict(rest: &[String]) {
    let mut plan_path: Option<String> = None;
    let mut weights: Option<String> = None;
    let mut frame: Option<String> = None;
    let mut out: Option<String> = None;
    let mut stream: Option<String> = None;
    let mut k = 0;
    while k < rest.len() {
        match rest[k].as_str() {
            "--plan" => { k += 1; plan_path = rest.get(k).cloned(); }
            "--weights" => { k += 1; weights = rest.get(k).cloned(); }
            "--frame" => { k += 1; frame = rest.get(k).cloned(); }
            "--out" => { k += 1; out = rest.get(k).cloned(); }
            "--stream" => { k += 1; stream = rest.get(k).cloned(); }
            other => die(&format!("predict: unknown argument {other}")),
        }
        k += 1;
    }
    let plan_path = plan_path.unwrap_or_else(|| die("predict: --plan is required"));
    let frame = frame.unwrap_or_else(|| die("predict: --frame is required"));
    let out = out.unwrap_or_else(|| die("predict: --out is required"));
    let text = std::fs::read_to_string(&plan_path).unwrap_or_else(|e| die(&format!("read {plan_path}: {e}")));
    let j = parse_json(&text);
    let base = dirname(&plan_path);
    let weights = weights.unwrap_or_else(|| {
        j.get("weights").and_then(J::as_str).map(|p| resolve(&base, p))
            .unwrap_or_else(|| die("predict: --weights is required when the plan has no weights"))
    });
    let frame_inputs: Vec<String> = j.get("frame_inputs").and_then(J::as_arr)
        .map(|a| a.iter().map(|v| v.as_str().unwrap_or_else(|| die("plan: frame_inputs must be strings")).to_string()).collect())
        .unwrap_or_default();
    if frame_inputs.is_empty() {
        die("predict: plans with frame_inputs are required for a single-frame render");
    }
    let mut frame_pos = Vec::new();
    for n in &frame_inputs {
        let p = IN_NAMES.iter().position(|x| x == n)
            .unwrap_or_else(|| die(&format!("frame input '{n}' is not an IN stream")));
        frame_pos.push(p);
    }
    let mut s = fresh();
    load_weights(&mut s, &weights, &frame_pos);
    load_frame(&mut s, &frame, &frame_pos);
    run_forward(&mut s);

    let pred_name = stream.or_else(|| j.get("pred_stream").and_then(J::as_str).map(|s| s.to_string()))
        .unwrap_or_else(|| "OUT2".to_string());
    let pred_i = stream_idx(&pred_name).unwrap_or_else(|| die(&format!("predict: no stream '{pred_name}'")));
    save(&out, &s[pred_i]);

    let target_name = j.get("target_stream").and_then(J::as_str).unwrap_or("T");
    if let Some(ti) = stream_idx(target_name) {
        let mut acc = MetricAcc::default();
        acc.add(&s[pred_i], &s[ti]);
        if let Some(m) = acc.finish() {
            println!(
                "pred {pred_name}: mse {:.6} rmse {:.6} mae {:.6} absrel {:.6} d1 {:.6} corr {:.6}",
                m.mse, m.rmse, m.mae, m.abs_rel, m.delta1, m.corr
            );
        }
    }
    println!("wrote {out} (stream {pred_name}, frame {frame})");
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() >= 2 && args[1] == "predict" {
        run_predict(&args[2..]);
    } else if args.len() == 4 && !args[1].ends_with(".json") {
        let steps: usize = args[2].parse().unwrap_or_else(|_| die("steps must be a number"));
        let lr: f32 = args[3].parse().unwrap_or_else(|_| die("lr must be a number"));
        run_legacy(&args[1], steps, lr);
    } else if args.len() >= 2 {
        run_plan(&args[1], &args[2..]);
    } else {
        eprintln!("usage: {} PLAN.json [--steps N] [--lr X] [--train D1,D2,...] [--val D1,D2,...] [--frames-per-step N] [--save DIR] [--out FILE]", args.get(0).map(|s| s.as_str()).unwrap_or("trainer"));
        eprintln!("       {} predict --plan PLAN.json --weights DIR --frame DIR --out FILE [--stream NAME]", args.get(0).map(|s| s.as_str()).unwrap_or("trainer"));
        std::process::exit(2);
    }
}
"#;
