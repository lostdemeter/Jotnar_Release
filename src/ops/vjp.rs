//! Training-step ops: VJP arms and the optimizer.
//!
//! These make a training step expressible as a Jotnar listing. The VJP math is
//! the same `grad::vjp` used by the interpreter driver and the emitted trainer,
//! so the listing, the oracle, and the emitted artifacts share one definition.
//!
//! A training step listing looks like:
//!
//! ```text
//! ...forward...
//! DL = ADD(MUL(L, 0), 1)              # seed gradient = ones
//! V1A, V1B = MATMUL_BIAS_BWD(A, B, DL)
//! G_A = V1A
//! ...
//! P_NEW, M_NEW, V_NEW = ADAM(P, G_P, M, V, STEP, LR, 0.9, 0.999)
//! ```
//!
//! F32/F64 acceptance only; not an exact/T2 path.

use ndarray::ArrayD;

use crate::error::{Error, Result};
use crate::grad;
use crate::ir::Config;
use crate::ops::arg_f64_array;
use crate::value::{Arg, Value};

fn scalar(args: &[Arg], i: usize, op: &str) -> Result<f64> {
    match args.get(i) {
        Some(Arg::Literal(x)) => Ok(*x),
        Some(Arg::Stream(Value::F64(a))) => a
            .iter()
            .next()
            .copied()
            .ok_or_else(|| Error::runtime(format!("{op}: empty scalar stream at arg {i}"))),
        _ => Err(Error::runtime(format!(
            "{op}: arg {i} must be a scalar stream or literal"
        ))),
    }
}

fn pack(outs: Vec<Option<ArrayD<f64>>>, op: &str) -> Result<Vec<Value>> {
    outs.into_iter()
        .map(|o| {
            o.map(Value::F64)
                .ok_or_else(|| Error::runtime(format!("{op}: VJP returned no gradient")))
        })
        .collect()
}

fn vjp_op(
    name: &str,
    operands: &[String],
    x: &[ArrayD<f64>],
    out: &ArrayD<f64>,
    dout: &ArrayD<f64>,
    config: &Config,
) -> Result<Vec<Value>> {
    pack(grad::vjp(name, operands, x, out, dout, config)?, name)
}

pub fn op_add_bwd(args: &[Arg], cfg: &Config) -> Result<Vec<Value>> {
    let d = arg_f64_array(args, 0, "ADD_BWD")?;
    vjp_op("ADD", &[], &[d.clone(), d.clone()], &d, &d, cfg)
}

pub fn op_sub_bwd(args: &[Arg], cfg: &Config) -> Result<Vec<Value>> {
    let d = arg_f64_array(args, 0, "SUB_BWD")?;
    vjp_op("SUB", &[], &[d.clone(), d.clone()], &d, &d, cfg)
}

pub fn op_mul_bwd(args: &[Arg], cfg: &Config) -> Result<Vec<Value>> {
    let a = arg_f64_array(args, 0, "MUL_BWD")?;
    let b = arg_f64_array(args, 1, "MUL_BWD")?;
    let d = arg_f64_array(args, 2, "MUL_BWD")?;
    vjp_op("MUL", &[], &[a.clone(), b], &a, &d, cfg)
}

pub fn op_gelu_bwd(args: &[Arg], cfg: &Config) -> Result<Vec<Value>> {
    let x = arg_f64_array(args, 0, "GELU_BWD")?;
    let d = arg_f64_array(args, 1, "GELU_BWD")?;
    vjp_op("GELU", &[], &[x.clone()], &x, &d, cfg)
}

pub fn op_silu_bwd(args: &[Arg], cfg: &Config) -> Result<Vec<Value>> {
    let x = arg_f64_array(args, 0, "SILU_BWD")?;
    let d = arg_f64_array(args, 1, "SILU_BWD")?;
    vjp_op("SILU", &[], &[x.clone()], &x, &d, cfg)
}

pub fn op_relu_bwd(args: &[Arg], cfg: &Config) -> Result<Vec<Value>> {
    let x = arg_f64_array(args, 0, "RELU_BWD")?;
    let d = arg_f64_array(args, 1, "RELU_BWD")?;
    vjp_op("RELU", &[], &[x.clone()], &x, &d, cfg)
}

pub fn op_matmul_bwd(args: &[Arg], cfg: &Config) -> Result<Vec<Value>> {
    let a = arg_f64_array(args, 0, "MATMUL_BWD")?;
    let b = arg_f64_array(args, 1, "MATMUL_BWD")?;
    let d = arg_f64_array(args, 2, "MATMUL_BWD")?;
    vjp_op("MATMUL", &[], &[a.clone(), b], &a, &d, cfg)
}

pub fn op_matmul_bias_bwd(args: &[Arg], cfg: &Config) -> Result<Vec<Value>> {
    let a = arg_f64_array(args, 0, "MATMUL_BIAS_BWD")?;
    let b = arg_f64_array(args, 1, "MATMUL_BIAS_BWD")?;
    let bias = arg_f64_array(args, 2, "MATMUL_BIAS_BWD")?;
    let d = arg_f64_array(args, 3, "MATMUL_BIAS_BWD")?;
    vjp_op("MATMUL_BIAS", &[], &[a.clone(), b, bias], &a, &d, cfg)
}

/// `P_NEW, M_NEW, V_NEW = ADAM(P, G, M, V, STEP, LR, B1, B2)`.
pub fn op_adam(args: &[Arg], _: &Config) -> Result<Vec<Value>> {
    let p = arg_f64_array(args, 0, "ADAM")?;
    let g = arg_f64_array(args, 1, "ADAM")?;
    let m = arg_f64_array(args, 2, "ADAM")?;
    let v = arg_f64_array(args, 3, "ADAM")?;
    let t = scalar(args, 4, "ADAM")? as f32;
    let lr = scalar(args, 5, "ADAM")? as f32;
    let b1 = scalar(args, 6, "ADAM")? as f32;
    let b2 = scalar(args, 7, "ADAM")? as f32;
    if p.raw_dim() != g.raw_dim() || p.raw_dim() != m.raw_dim() || p.raw_dim() != v.raw_dim() {
        return Err(Error::runtime("ADAM: P/G/M/V shapes differ"));
    }
    let mh = 1.0 - b1.powf(t);
    let vh = 1.0 - b2.powf(t);
    let shape = p.raw_dim();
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
    let mk = |data: Vec<f64>| {
        ArrayD::from_shape_vec(shape.clone(), data)
            .map(Value::F64)
            .map_err(|e| Error::runtime(format!("ADAM: {e}")))
    };
    Ok(vec![mk(pn)?, mk(mn)?, mk(vn)?])
}

pub fn op_layernorm_bwd(args: &[Arg], cfg: &Config) -> Result<Vec<Value>> {
    let x = arg_f64_array(args, 0, "LAYERNORM_BWD")?;
    let w = arg_f64_array(args, 1, "LAYERNORM_BWD")?;
    let d = arg_f64_array(args, 2, "LAYERNORM_BWD")?;
    vjp_op("LAYERNORM", &[], &[x.clone(), w], &x, &d, cfg)
}

pub fn op_softmax_bwd(args: &[Arg], cfg: &Config) -> Result<Vec<Value>> {
    let y = arg_f64_array(args, 0, "SOFTMAX_BWD")?;
    let d = arg_f64_array(args, 1, "SOFTMAX_BWD")?;
    vjp_op("SOFTMAX", &[], &[y.clone()], &y, &d, cfg)
}

pub fn op_transpose_bwd(args: &[Arg], cfg: &Config) -> Result<Vec<Value>> {
    let d = arg_f64_array(args, 0, "TRANSPOSE_BWD")?;
    vjp_op("TRANSPOSE", &[], &[d.clone()], &d, &d, cfg)
}

pub fn op_concat_bwd(args: &[Arg], cfg: &Config) -> Result<Vec<Value>> {
    let a = arg_f64_array(args, 0, "CONCAT_BWD")?;
    let b = arg_f64_array(args, 1, "CONCAT_BWD")?;
    let d = arg_f64_array(args, 2, "CONCAT_BWD")?;
    let axis = scalar(args, 3, "CONCAT_BWD")? as i64;
    vjp_op(
        "CONCAT",
        &["x".into(), "x".into(), axis.to_string()],
        &[a.clone(), b],
        &a,
        &d,
        cfg,
    )
}

pub fn op_slice_bwd(args: &[Arg], cfg: &Config) -> Result<Vec<Value>> {
    let x = arg_f64_array(args, 0, "SLICE_BWD")?;
    let d = arg_f64_array(args, 1, "SLICE_BWD")?;
    let axis = scalar(args, 2, "SLICE_BWD")? as i64;
    let start = scalar(args, 3, "SLICE_BWD")? as i64;
    let end = scalar(args, 4, "SLICE_BWD")? as i64;
    vjp_op(
        "SLICE",
        &[
            "x".into(),
            axis.to_string(),
            start.to_string(),
            end.to_string(),
        ],
        &[x.clone()],
        &x,
        &d,
        cfg,
    )
}

pub fn op_reshape_bwd(args: &[Arg], cfg: &Config) -> Result<Vec<Value>> {
    let x = arg_f64_array(args, 0, "RESHAPE_BWD")?;
    let d = arg_f64_array(args, 1, "RESHAPE_BWD")?;
    vjp_op("RESHAPE2", &[], &[x.clone()], &x, &d, cfg)
}

fn conv_bwd(args: &[Arg], name: &str, mn: &str, cfg: &Config) -> Result<Vec<Value>> {
    let x = arg_f64_array(args, 0, name)?;
    let w = arg_f64_array(args, 1, name)?;
    let d = arg_f64_array(args, 2, name)?;
    let stride = scalar(args, 3, name)? as i64;
    let pad = scalar(args, 4, name)? as i64;
    vjp_op(
        mn,
        &[
            "x".into(),
            "x".into(),
            "x".into(),
            stride.to_string(),
            pad.to_string(),
        ],
        &[x.clone(), w],
        &d,
        &d,
        cfg,
    )
}

pub fn op_conv2d_bwd(args: &[Arg], cfg: &Config) -> Result<Vec<Value>> {
    conv_bwd(args, "CONV2D_BWD", "CONV2D", cfg)
}

pub fn op_deconv2d_bwd(args: &[Arg], cfg: &Config) -> Result<Vec<Value>> {
    conv_bwd(args, "DECONV2D_BWD", "DECONV2D", cfg)
}

pub fn op_resize2d_bwd(args: &[Arg], cfg: &Config) -> Result<Vec<Value>> {
    let x = arg_f64_array(args, 0, "RESIZE2D_BWD")?;
    let d = arg_f64_array(args, 1, "RESIZE2D_BWD")?;
    let ho = scalar(args, 2, "RESIZE2D_BWD")? as i64;
    let wo = scalar(args, 3, "RESIZE2D_BWD")? as i64;
    let align = scalar(args, 4, "RESIZE2D_BWD")? as i64;
    vjp_op(
        "RESIZE2D",
        &[
            "x".into(),
            ho.to_string(),
            wo.to_string(),
            align.to_string(),
        ],
        &[x.clone()],
        &d,
        &d,
        cfg,
    )
}
