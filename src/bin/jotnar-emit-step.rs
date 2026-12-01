//! Emit a Jotnar **training-step listing** from a forward listing.
//!
//! The output is one step: the original forward graph, then explicit VJP ops
//! in reverse order, then one `ADAM` per trainable stream. It is a listing,
//! not Rust code; `jotnar run` interprets it and `jotnar emit-*` can realize
//! it later.
//!
//! Usage:
//!   jotnar-emit-step listing.asm step.asm [--loss L]
//!
//! New inputs on the step listing:
//!   G_<loss>     seed gradient (ones), shape of T
//!   STEP, LR     scalar streams (shape [1])
//!   M_<param>    Adam first moment, shape of the param
//!   V_<param>    Adam second moment, shape of the param
//!
//! New outputs: `P_<param>`, `M_<param>_N`, `V_<param>_N`, plus the original
//! forward streams (including L).
use std::collections::{HashMap, HashSet};
use std::env;
use std::path::{Path, PathBuf};

use jotnar::asm::{self, AsmOptions};

struct Vjp {
    op: &'static str,
    args: Vec<String>,
    map: Vec<usize>,
    n_out: usize,
}

fn spec(mn: &str, a: &[String], out: &str, d: &str) -> Result<Vjp, String> {
    let arg = |i: usize| {
        a.get(i)
            .cloned()
            .ok_or_else(|| format!("{mn}: missing arg {i}"))
    };
    let (op, args, map, n_out) = match mn {
        "MATMUL" => (
            "MATMUL_BWD",
            vec![arg(0)?, arg(1)?, d.to_string()],
            vec![0, 1],
            2,
        ),
        "MATMUL_BIAS" => (
            "MATMUL_BIAS_BWD",
            vec![arg(0)?, arg(1)?, arg(2)?, d.to_string()],
            vec![0, 1, 2],
            3,
        ),
        "ADD" => ("ADD_BWD", vec![d.to_string()], vec![0, 1], 2),
        "SUB" => ("SUB_BWD", vec![d.to_string()], vec![0, 1], 2),
        "MUL" => (
            "MUL_BWD",
            vec![arg(0)?, arg(1)?, d.to_string()],
            vec![0, 1],
            2,
        ),
        "GELU" => ("GELU_BWD", vec![arg(0)?, d.to_string()], vec![0], 1),
        "SILU" => ("SILU_BWD", vec![arg(0)?, d.to_string()], vec![0], 1),
        "RELU" => ("RELU_BWD", vec![arg(0)?, d.to_string()], vec![0], 1),
        "LAYERNORM" => (
            "LAYERNORM_BWD",
            vec![arg(0)?, arg(1)?, d.to_string()],
            vec![0, 1, 2],
            3,
        ),
        "SOFTMAX" | "SOFTMAX_WIDE" => (
            "SOFTMAX_BWD",
            vec![out.to_string(), d.to_string()],
            vec![0],
            1,
        ),
        "TRANSPOSE" => ("TRANSPOSE_BWD", vec![d.to_string()], vec![0], 1),
        "CONCAT" => (
            "CONCAT_BWD",
            vec![arg(0)?, arg(1)?, d.to_string(), arg(2)?],
            vec![0, 1],
            2,
        ),
        "SLICE" => (
            "SLICE_BWD",
            vec![arg(0)?, d.to_string(), arg(1)?, arg(2)?, arg(3)?],
            vec![0],
            1,
        ),
        "RESHAPE2" | "RESHAPE3" => ("RESHAPE_BWD", vec![arg(0)?, d.to_string()], vec![0], 1),
        "CONV2D" => (
            "CONV2D_BWD",
            vec![arg(0)?, arg(1)?, d.to_string(), arg(3)?, arg(4)?],
            vec![0, 1, 2],
            3,
        ),
        "DECONV2D" => (
            "DECONV2D_BWD",
            vec![arg(0)?, arg(1)?, d.to_string(), arg(3)?, arg(4)?],
            vec![0, 1, 2],
            3,
        ),
        "RESIZE2D" => (
            "RESIZE2D_BWD",
            vec![arg(0)?, d.to_string(), arg(1)?, arg(2)?, arg(3)?],
            vec![0],
            1,
        ),
        other => return Err(format!("emit-step: no VJP mapping for {other}")),
    };
    Ok(Vjp {
        op,
        args,
        map,
        n_out,
    })
}

fn main() {
    let a: Vec<String> = env::args().collect();
    let listing = a.get(1).expect("listing");
    let out = a.get(2).expect("out listing");
    let mut loss = "L".to_string();
    let mut i = 3;
    while i < a.len() {
        match a[i].as_str() {
            "--loss" => {
                i += 1;
                loss = a.get(i).expect("--loss needs a name").clone();
            }
            other => panic!("unknown argument {other}"),
        }
        i += 1;
    }
    let text = std::fs::read_to_string(listing).expect("read listing");
    let basedir = Path::new(listing).parent().unwrap_or(Path::new("."));
    let bound = asm::assemble(&text, &AsmOptions::new(basedir.to_path_buf())).expect("assemble");
    let params: Vec<String> = bound
        .config
        .get("train")
        .expect("CONFIG train p1,p2,...")
        .split(',')
        .map(|x| x.trim().to_string())
        .filter(|x| !x.is_empty())
        .collect();

    let mut streams: HashSet<String> = bound.inputs.iter().map(|d| d.name.clone()).collect();
    for ins in &bound.instrs {
        for o in &ins.outs {
            streams.insert(o.clone());
        }
    }
    let layouts: HashMap<String, String> = bound
        .inputs
        .iter()
        .filter_map(|d| d.layout.clone().map(|l| (d.name.clone(), l)))
        .collect();
    let seed_layout = layouts
        .get("T")
        .cloned()
        .unwrap_or_else(|| "F:HW".to_string());

    let mut o = String::new();
    o.push_str(&text);
    if !text.ends_with('\n') {
        o.push('\n');
    }
    o.push_str("\n# ---- Jotnar training step (generated by jotnar-emit-step) ----\n");
    o.push_str(&format!("IN G_{loss} AS {seed_layout}\n"));
    o.push_str("IN STEP AS F:W\nIN LR AS F:W\n");
    for p in &params {
        let lay = layouts
            .get(p)
            .cloned()
            .unwrap_or_else(|| "F:HW".to_string());
        o.push_str(&format!("IN M_{p} AS {lay}\nIN V_{p} AS {lay}\n"));
    }

    let mut grads: HashSet<String> = HashSet::new();
    grads.insert(format!("G_{loss}"));
    let mut temp_id = 0usize;
    for ins in bound.instrs.iter().rev() {
        if ins.outs.len() != 1 {
            panic!("emit-step: {} has multiple outputs", ins.mn);
        }
        let out_name = &ins.outs[0];
        let d = format!("G_{out_name}");
        if !grads.contains(&d) {
            continue;
        }
        let v = spec(&ins.mn, &ins.args, out_name, &d).unwrap_or_else(|e| panic!("{e}"));
        let mut outs: Vec<String> = Vec::with_capacity(v.n_out);
        let mut accum: Vec<(String, String)> = Vec::new();
        for k in 0..v.n_out {
            let inp = &ins.args[v.map[k]];
            if !streams.contains(inp) {
                // A literal cannot receive a gradient; name the temp anyway.
                outs.push(format!("T{}_{}", temp_id, k));
                continue;
            }
            let g = format!("G_{inp}");
            if grads.insert(g.clone()) {
                outs.push(g);
            } else {
                let t = format!("T{}_{}", temp_id, k);
                outs.push(t.clone());
                accum.push((g, t));
            }
        }
        o.push_str(&format!(
            "{} = {}({})\n",
            outs.join(", "),
            v.op,
            v.args.join(", ")
        ));
        for (g, t) in accum {
            o.push_str(&format!("{g} = ADD({g}, {t})\n"));
        }
        temp_id += 1;
    }

    for p in &params {
        let g = format!("G_{p}");
        if !grads.contains(&g) {
            panic!("emit-step: no gradient for trainable {p}");
        }
        o.push_str(&format!(
            "P_{p}, M_{p}_N, V_{p}_N = ADAM({p}, {g}, M_{p}, V_{p}, STEP, LR, 0.9, 0.999)\n"
        ));
    }

    std::fs::write(&out, o).expect("write step listing");
    println!(
        "wrote {out}: {} forward + backward/Adam instructions",
        bound.instrs.len()
    );
}
