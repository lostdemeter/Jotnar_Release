//! Reverse-mode gradients over the F (float) ops — the training path.
//!
//! The forward pass drives the same interpreter ops as `jotnar run`; the
//! backward pass is a per-op VJP over a recorded tape. The seed stream gets a
//! gradient of ones, i.e. the objective is the *sum* of that stream, so a
//! listing can express an MSE as `D = SUB(pred, target); L = MUL(D, D)`.
//!
//! Only F streams are differentiated; Triple/Int streams are refused. Ops with
//! a VJP implementation: ADD SUB MUL DIV RELU SILU GELU MATMUL MATMUL_BIAS
//! MATMUL_BIAS_RESIDUAL MATMUL_BIAS_GELU LAYERNORM SOFTMAX TRANSPOSE.

use std::collections::{BTreeMap, HashMap};

use ndarray::{ArrayD, IxDyn};

use crate::asm::{self, AsmOptions};
use crate::error::{Error, Result};
use crate::ir::{BoundProgram, Config};
use crate::ops;
use crate::payload::Feeds;
use crate::value::{Arg, Value};

struct Step {
    mn: String,
    operands: Vec<String>,
    /// True for operands that are streams; false for numeric literals.
    stream: Vec<bool>,
    inputs: Vec<ArrayD<f64>>,
    output: ArrayD<f64>,
}

fn arr(v: &Value, op: &str) -> Result<ArrayD<f64>> {
    match v {
        Value::F64(a) => Ok(a.clone()),
        // Integer streams (for example ROTARY's POS) are carried on the tape
        // as f64 shadows so the VJP can read them. They are not differentiated.
        Value::I64(a) => Ok(a.mapv(|x| x as f64)),
        other => Err(Error::unimplemented(format!(
            "grad: {op} needs F streams, got {other:?}"
        ))),
    }
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

fn erf_approx(x: f64) -> f64 {
    let s = x.signum();
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let y = 1.0
        - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
            + 0.254829592)
            * t
            * (-ax * ax).exp();
    s * y
}

fn gelu_grad(x: f64) -> f64 {
    let cdf = 0.5 * (1.0 + erf_approx(x / std::f64::consts::SQRT_2));
    let pdf = (-0.5 * x * x).exp() / (2.0 * std::f64::consts::PI).sqrt();
    cdf + x * pdf
}

/// `L = A @ B` for rank-2 arrays (ndarray's blocked matmul, not a naive loop).
fn mm(a: &ArrayD<f64>, b: &ArrayD<f64>, op: &str) -> Result<ArrayD<f64>> {
    let a2 = a
        .clone()
        .into_dimensionality::<ndarray::Ix2>()
        .map_err(|_| Error::runtime(format!("grad: {op} needs rank-2 lhs")))?;
    let b2 = b
        .clone()
        .into_dimensionality::<ndarray::Ix2>()
        .map_err(|_| Error::runtime(format!("grad: {op} needs rank-2 rhs")))?;
    if a2.shape()[1] != b2.shape()[0] {
        return Err(Error::runtime(format!("grad: {op} inner dims differ")));
    }
    Ok(a2.dot(&b2).into_dyn())
}

fn t2(a: &ArrayD<f64>) -> ArrayD<f64> {
    a.t().to_owned()
}

/// Swap the last two axes, matching the forward `TRANSPOSE`. `t()` reverses
/// every axis, which is only the same for rank 2.
fn transpose_last_two(a: &ArrayD<f64>) -> ArrayD<f64> {
    let rank = a.ndim();
    if rank < 2 {
        return a.clone();
    }
    let mut axes: Vec<usize> = (0..rank).collect();
    axes.swap(rank - 2, rank - 1);
    a.clone().permuted_axes(IxDyn(&axes))
}

fn forward_tape(bound: &BoundProgram, payload: &Feeds) -> Result<(Feeds, Vec<Step>)> {
    let mut feeds = payload.clone();
    let mut tape: Vec<Step> = Vec::new();
    for ins in &bound.instrs {
        if ins.mn.starts_with("__") {
            return Err(Error::unimplemented(format!(
                "grad: {} (control flow) is not supported",
                ins.mn
            )));
        }
        let mut args = Vec::new();
        let mut stream = Vec::new();
        for a in &ins.args {
            if let Some(v) = feeds.get(a) {
                args.push(Arg::Stream(v.clone()));
                stream.push(true);
            } else if let Ok(v) = a.parse::<f64>() {
                args.push(Arg::Literal(v));
                stream.push(false);
            } else {
                return Err(Error::runtime(format!(
                    "grad: {} operand '{a}' is neither a stream nor a literal",
                    ins.mn
                )));
            }
        }
        let outs = ops::dispatch(&ins.mn, &args, &bound.config)?;
        if outs.len() != 1 {
            return Err(Error::unimplemented(format!(
                "grad: {} with {} outputs is not supported",
                ins.mn,
                outs.len()
            )));
        }
        let mut inputs = Vec::new();
        for (a, is_stream) in args.iter().zip(&stream) {
            if *is_stream {
                inputs.push(arr(a.value().unwrap(), &ins.mn)?);
            }
        }
        tape.push(Step {
            mn: ins.mn.clone(),
            operands: ins.args.clone(),
            stream,
            inputs,
            output: arr(&outs[0], &ins.mn)?,
        });
        feeds.insert(ins.outs[0].clone(), outs[0].clone());
    }
    Ok((feeds, tape))
}

fn ones(shape: &[usize]) -> ArrayD<f64> {
    ArrayD::ones(IxDyn(shape))
}

/// VJP: given dOut, return dInput for each stream operand (None = literal).
pub(crate) fn vjp(
    mn: &str,
    operands: &[String],
    x: &[ArrayD<f64>],
    out: &ArrayD<f64>,
    dout: &ArrayD<f64>,
    config: &Config,
) -> Result<Vec<Option<ArrayD<f64>>>> {
    let same = |a: &ArrayD<f64>, b: &ArrayD<f64>| a.raw_dim() == b.raw_dim();
    let d = |v: ArrayD<f64>| Some(v);
    match mn {
        "ADD" => {
            if !same(&x[0], &x[1]) {
                return Err(Error::unimplemented("grad: ADD broadcast not supported"));
            }
            Ok(vec![d(dout.clone()), d(dout.clone())])
        }
        "SUB" => Ok(vec![d(dout.clone()), d(-dout.clone())]),
        "MUL" => Ok(vec![d(dout * &x[1]), d(dout * &x[0])]),
        "DIV" => {
            let da = dout / &x[1];
            let db = -(dout * &x[0]) / (&x[1] * &x[1]);
            Ok(vec![d(da), d(db)])
        }
        "RELU" => Ok(vec![d(
            dout * &x[0].mapv(|v| if v > 0.0 { 1.0 } else { 0.0 })
        )]),
        "SILU" => {
            let s = x[0].mapv(sigmoid);
            let g = &x[0] * &s * (1.0 - &s) + &s;
            Ok(vec![d(dout * g)])
        }
        "GELU" => Ok(vec![d(dout * &x[0].mapv(gelu_grad))]),
        "MATMUL" => {
            let (a, b) = (&x[0], &x[1]);
            let da = mm(dout, &t2(b), "MATMUL/da")?;
            let db = mm(&t2(a), dout, "MATMUL/db")?;
            Ok(vec![d(da), d(db)])
        }
        "MATMUL_BIAS" | "MATMUL_BIAS_RESIDUAL" | "MATMUL_BIAS_GELU" => {
            let (a, b) = (&x[0], &x[1]);
            let z = {
                let g = mm(a, b, mn)?;
                let mut z = g;
                for i in 0..z.shape()[0] {
                    for j in 0..z.shape()[1] {
                        z[[i, j]] += x[2][[j]];
                    }
                }
                z
            };
            let dz = if mn == "MATMUL_BIAS_GELU" {
                dout * &z.mapv(gelu_grad)
            } else {
                dout.clone()
            };
            let da = mm(&dz, &t2(b), mn)?;
            let db = mm(&t2(a), &dz, mn)?;
            let mut dbias = ArrayD::zeros(IxDyn(&[z.shape()[1]]));
            for i in 0..dz.shape()[0] {
                for j in 0..dz.shape()[1] {
                    dbias[[j]] += dz[[i, j]];
                }
            }
            let mut v = vec![d(da), d(db), d(dbias)];
            if mn == "MATMUL_BIAS_RESIDUAL" {
                v.push(d(dout.clone()));
            }
            Ok(v)
        }
        "RMSNORM" => {
            // Forward (no bias): rs = 1/sqrt(mean(x^2)+eps); y = x*rs*w.
            // dx_k = rs*w_k*dy_k - (x_k*rs^2/d) * sum_j dy_j*y_j
            // dw_j = sum_r dy_rj*x_rj*rs_r
            let (a, w) = (&x[0], &x[1]);
            let sh = a.shape();
            if sh.is_empty() {
                return Err(Error::runtime("grad: RMSNORM needs rank >= 1"));
            }
            let dim = sh[sh.len() - 1];
            if dim == 0 {
                return Err(Error::runtime("grad: RMSNORM empty last axis"));
            }
            let rows = a.len() / dim;
            let eps = config.get_f64("eps_rms").ok_or_else(|| {
                Error::runtime("grad: RMSNORM needs CONFIG eps_rms")
            })?;
            let af: Vec<f64> = a.iter().copied().collect();
            let wf: Vec<f64> = w.iter().copied().collect();
            if wf.len() != dim {
                return Err(Error::runtime(format!(
                    "grad: RMSNORM weight length {} != {dim}",
                    wf.len()
                )));
            }
            let of: Vec<f64> = out.iter().copied().collect();
            let df: Vec<f64> = dout.iter().copied().collect();
            let mut dxf = vec![0.0f64; af.len()];
            let mut dwf = vec![0.0f64; wf.len()];
            for r in 0..rows {
                let base = r * dim;
                let mut ss = 0.0;
                for j in 0..dim {
                    ss += af[base + j] * af[base + j];
                }
                let rs = 1.0 / (ss / dim as f64 + eps).sqrt();
                let mut dot = 0.0;
                for j in 0..dim {
                    dot += df[base + j] * of[base + j];
                }
                for j in 0..dim {
                    dwf[j] += df[base + j] * af[base + j] * rs;
                    dxf[base + j] = rs * wf[j] * df[base + j]
                        - (af[base + j] * rs * rs / dim as f64) * dot;
                }
            }
            let dx = ArrayD::from_shape_vec(IxDyn(sh), dxf)
                .map_err(|e| Error::runtime(format!("grad: RMSNORM/dx: {e}")))?;
            let dw = ArrayD::from_shape_vec(w.raw_dim(), dwf)
                .map_err(|e| Error::runtime(format!("grad: RMSNORM/dw: {e}")))?;
            Ok(vec![d(dx), d(dw)])
        }
        "ROTARY" => {
            // Forward rotates pairs (2j, 2j+1) by pos*theta_j. The VJP is the
            // transpose rotation; POS is a non-differentiable integer stream.
            let (a, posv) = (&x[0], &x[1]);
            let sh = a.shape();
            if sh.is_empty() {
                return Err(Error::runtime("grad: ROTARY needs rank >= 1"));
            }
            let dim = sh[sh.len() - 1];
            if dim % 2 != 0 {
                return Err(Error::runtime(format!(
                    "grad: ROTARY head dim must be even, got {dim}"
                )));
            }
            let half = dim / 2;
            let rows = a.len() / dim;
            let pos: Vec<i64> = posv.iter().map(|v| *v as i64).collect();
            if pos.len() != 1 && pos.len() != rows {
                return Err(Error::runtime(format!(
                    "grad: ROTARY pos length {} not broadcastable to {rows} rows",
                    pos.len()
                )));
            }
            let base = config.get_f64_or("rope_base", 10000.0);
            let theta: Vec<f64> = (0..half)
                .map(|i| base.powf(-2.0 * i as f64 / dim as f64))
                .collect();
            let df: Vec<f64> = dout.iter().copied().collect();
            let mut dxf = vec![0.0f64; a.len()];
            for r in 0..rows {
                let p = pos[if pos.len() == 1 { 0 } else { r }];
                if p < 0 {
                    return Err(Error::runtime("grad: ROTARY negative position"));
                }
                for j in 0..half {
                    let ang = p as f64 * theta[j];
                    let c = ang.cos();
                    let s = ang.sin();
                    let i0 = r * dim + 2 * j;
                    let i1 = i0 + 1;
                    dxf[i0] = df[i0] * c + df[i1] * s;
                    dxf[i1] = -df[i0] * s + df[i1] * c;
                }
            }
            let dx = ArrayD::from_shape_vec(IxDyn(sh), dxf)
                .map_err(|e| Error::runtime(format!("grad: ROTARY/dx: {e}")))?;
            // POS is not differentiable.
            Ok(vec![d(dx), None])
        }
        "LAYERNORM" => {
            let (a, w) = (&x[0], &x[1]);
            let (r, c) = (a.shape()[0], a.shape()[1]);
            let eps = config.get_f64("eps_ln").unwrap_or(1e-5);
            let mut dx = ArrayD::zeros(IxDyn(&[r, c]));
            let mut dg = ArrayD::zeros(IxDyn(&[c]));
            let mut db = ArrayD::zeros(IxDyn(&[c]));
            for i in 0..r {
                let mut mean = 0.0;
                for j in 0..c {
                    mean += a[[i, j]];
                }
                mean /= c as f64;
                let mut var = 0.0;
                for j in 0..c {
                    let d = a[[i, j]] - mean;
                    var += d * d;
                }
                var /= c as f64;
                let std = (var + eps).sqrt();
                // dgamma_i = sum_j dout_ij * xhat_ij; dbeta_i = sum_j dout_ij
                let mut dg_row = vec![0.0; c];
                let mut deg_sum = 0.0;
                let mut deg_xhat_sum = 0.0;
                for j in 0..c {
                    let xhat = (a[[i, j]] - mean) / std;
                    let dgamma = dout[[i, j]] * xhat;
                    let dbeta = dout[[i, j]];
                    dg[[j]] += dgamma;
                    db[[j]] += dbeta;
                    dg_row[j] = dout[[i, j]] * w[[j]];
                    deg_sum += dg_row[j];
                    deg_xhat_sum += dg_row[j] * xhat;
                }
                let m1 = deg_sum / c as f64;
                let m2 = deg_xhat_sum / c as f64;
                for j in 0..c {
                    let xhat = (a[[i, j]] - mean) / std;
                    dx[[i, j]] = (dg_row[j] - m1 - xhat * m2) / std;
                }
            }
            Ok(vec![d(dx), d(dg), d(db)])
        }
        "SOFTMAX" => {
            let mut dx = ArrayD::zeros(out.raw_dim());
            let (r, c) = (out.shape()[0], out.shape()[1]);
            for i in 0..r {
                let dot: f64 = (0..c).map(|j| dout[[i, j]] * out[[i, j]]).sum();
                for j in 0..c {
                    dx[[i, j]] = out[[i, j]] * (dout[[i, j]] - dot);
                }
            }
            Ok(vec![d(dx)])
        }
        "TRANSPOSE" => Ok(vec![d(transpose_last_two(dout))]),
        "CONCAT" => {
            let axis: usize = operands
                .get(2)
                .and_then(|a| a.parse().ok())
                .ok_or_else(|| Error::runtime("grad: CONCAT needs a literal axis"))?;
            let (a, b) = (&x[0], &x[1]);
            let (outer, la, lb) = crate::ops::concat_plan(a.shape(), b.shape(), axis)?;
            let row = la + lb;
            let flat: Vec<f64> = dout.iter().copied().collect();
            if flat.len() != outer * row {
                return Err(Error::runtime(format!(
                    "grad: CONCAT output has {} elements, expected {}",
                    flat.len(),
                    outer * row
                )));
            }
            let mut da = Vec::with_capacity(outer * la);
            let mut db = Vec::with_capacity(outer * lb);
            for o in 0..outer {
                let base = o * row;
                da.extend_from_slice(&flat[base..base + la]);
                db.extend_from_slice(&flat[base + la..base + row]);
            }
            let mk = |shape: &[usize], data: Vec<f64>| -> Result<Option<ArrayD<f64>>> {
                ArrayD::from_shape_vec(IxDyn(shape), data)
                    .map(d)
                    .map_err(|e| Error::runtime(format!("grad: CONCAT: {e}")))
            };
            Ok(vec![mk(a.shape(), da)?, mk(b.shape(), db)?])
        }
        "SLICE" => {
            let axis: usize = operands
                .get(1)
                .and_then(|a| a.parse().ok())
                .ok_or_else(|| Error::runtime("grad: SLICE needs a literal axis"))?;
            let start: usize = operands
                .get(2)
                .and_then(|a| a.parse().ok())
                .ok_or_else(|| Error::runtime("grad: SLICE needs a literal start"))?;
            let end: usize = operands
                .get(3)
                .and_then(|a| a.parse().ok())
                .ok_or_else(|| Error::runtime("grad: SLICE needs a literal end"))?;
            let mut dx = ArrayD::zeros(x[0].raw_dim());
            if x[0].ndim() == 1 {
                dx.slice_mut(ndarray::s![start..end]).assign(dout);
            } else if axis == 0 {
                dx.slice_mut(ndarray::s![start..end, ..]).assign(dout);
            } else {
                dx.slice_mut(ndarray::s![.., start..end]).assign(dout);
            }
            Ok(vec![d(dx)])
        }
        "CONV2D" => {
            let stride: i64 = operands
                .get(3)
                .and_then(|a| a.parse().ok())
                .ok_or_else(|| Error::runtime("grad: CONV2D needs a literal stride"))?;
            let pad: i64 = operands
                .get(4)
                .and_then(|a| a.parse().ok())
                .ok_or_else(|| Error::runtime("grad: CONV2D needs a literal pad"))?;
            let (h, w, cin) = (x[0].shape()[0], x[0].shape()[1], x[0].shape()[2]);
            let (cout, kh, kw) = (x[1].shape()[0], x[1].shape()[1], x[1].shape()[2]);
            let (ho, wo) = (out.shape()[0], out.shape()[1]);
            let mut dx = ArrayD::zeros(x[0].raw_dim());
            let mut dw = ArrayD::zeros(x[1].raw_dim());
            let mut db = ArrayD::zeros(IxDyn(&[cout]));
            for oy in 0..ho {
                for ox in 0..wo {
                    for co in 0..cout {
                        let g = dout[IxDyn(&[oy, ox, co])];
                        db[IxDyn(&[co])] += g;
                        for ky in 0..kh {
                            let iy = oy as i64 * stride + ky as i64 - pad;
                            if iy < 0 || iy >= h as i64 {
                                continue;
                            }
                            for kx in 0..kw {
                                let ix = ox as i64 * stride + kx as i64 - pad;
                                if ix < 0 || ix >= w as i64 {
                                    continue;
                                }
                                for ci in 0..cin {
                                    let xv = x[0][IxDyn(&[iy as usize, ix as usize, ci])];
                                    let wv = x[1][IxDyn(&[co, ky, kx, ci])];
                                    dw[IxDyn(&[co, ky, kx, ci])] += g * xv;
                                    dx[IxDyn(&[iy as usize, ix as usize, ci])] += g * wv;
                                }
                            }
                        }
                    }
                }
            }
            Ok(vec![d(dx), d(dw), d(db)])
        }
        "DECONV2D" => {
            let stride: i64 = operands
                .get(3)
                .and_then(|a| a.parse().ok())
                .ok_or_else(|| Error::runtime("grad: DECONV2D needs a literal stride"))?;
            let pad: i64 = operands
                .get(4)
                .and_then(|a| a.parse().ok())
                .ok_or_else(|| Error::runtime("grad: DECONV2D needs a literal pad"))?;
            let (h, w, cin) = (x[0].shape()[0], x[0].shape()[1], x[0].shape()[2]);
            let (cout, kh, kw) = (x[1].shape()[0], x[1].shape()[1], x[1].shape()[2]);
            let (ho, wo) = (out.shape()[0], out.shape()[1]);
            let mut dx = ArrayD::zeros(x[0].raw_dim());
            let mut dw = ArrayD::zeros(x[1].raw_dim());
            let mut db = ArrayD::zeros(IxDyn(&[cout]));
            for ch in 0..cout {
                for oy in 0..ho {
                    for ox in 0..wo {
                        let g = dout[IxDyn(&[oy, ox, ch])];
                        db[IxDyn(&[ch])] += g;
                    }
                }
            }
            for iy in 0..h {
                for ix in 0..w {
                    for ky in 0..kh {
                        let oy = iy as i64 * stride - pad + ky as i64;
                        if oy < 0 || oy >= ho as i64 {
                            continue;
                        }
                        for kx in 0..kw {
                            let ox = ix as i64 * stride - pad + kx as i64;
                            if ox < 0 || ox >= wo as i64 {
                                continue;
                            }
                            for ch in 0..cout {
                                let g = dout[IxDyn(&[oy as usize, ox as usize, ch])];
                                for ci in 0..cin {
                                    let xv = x[0][IxDyn(&[iy, ix, ci])];
                                    let wv = x[1][IxDyn(&[ch, ky, kx, ci])];
                                    dw[IxDyn(&[ch, ky, kx, ci])] += g * xv;
                                    dx[IxDyn(&[iy, ix, ci])] += g * wv;
                                }
                            }
                        }
                    }
                }
            }
            Ok(vec![d(dx), d(dw), d(db)])
        }
        "RESIZE2D" => {
            let ho: usize = operands
                .get(1)
                .and_then(|a| a.parse().ok())
                .ok_or_else(|| Error::runtime("grad: RESIZE2D needs a literal ho"))?;
            let wo: usize = operands
                .get(2)
                .and_then(|a| a.parse().ok())
                .ok_or_else(|| Error::runtime("grad: RESIZE2D needs a literal wo"))?;
            let align: i64 = operands.get(3).and_then(|a| a.parse().ok()).unwrap_or(0);
            let (h, w, c) = (x[0].shape()[0], x[0].shape()[1], x[0].shape()[2]);
            let mut dx = ArrayD::zeros(x[0].raw_dim());
            for oy in 0..ho {
                let sy = if align != 0 {
                    if ho > 1 {
                        oy as f64 * (h as f64 - 1.0) / (ho as f64 - 1.0)
                    } else {
                        0.0
                    }
                } else {
                    (oy as f64 + 0.5) * h as f64 / ho as f64 - 0.5
                };
                let sy = sy.clamp(0.0, h as f64 - 1.0);
                let y0 = sy.floor() as usize;
                let y1 = (y0 + 1).min(h - 1);
                let wy = sy - y0 as f64;
                for ox in 0..wo {
                    let sx = if align != 0 {
                        if wo > 1 {
                            ox as f64 * (w as f64 - 1.0) / (wo as f64 - 1.0)
                        } else {
                            0.0
                        }
                    } else {
                        (ox as f64 + 0.5) * w as f64 / wo as f64 - 0.5
                    };
                    let sx = sx.clamp(0.0, w as f64 - 1.0);
                    let x0 = sx.floor() as usize;
                    let x1 = (x0 + 1).min(w - 1);
                    let wx = sx - x0 as f64;
                    for cc in 0..c {
                        let g = dout[IxDyn(&[oy, ox, cc])];
                        dx[IxDyn(&[y0, x0, cc])] += (1.0 - wy) * (1.0 - wx) * g;
                        dx[IxDyn(&[y0, x1, cc])] += (1.0 - wy) * wx * g;
                        dx[IxDyn(&[y1, x0, cc])] += wy * (1.0 - wx) * g;
                        dx[IxDyn(&[y1, x1, cc])] += wy * wx * g;
                    }
                }
            }
            Ok(vec![d(dx)])
        }
        "RESHAPE2" | "RESHAPE3" => {
            let dx = dout
                .clone()
                .into_shape_with_order(x[0].raw_dim())
                .map_err(|e| Error::runtime(format!("grad: {mn}: {e}")))?;
            Ok(vec![d(dx)])
        }
        other => Err(Error::unimplemented(format!(
            "grad: no VJP for {other} yet"
        ))),
    }
}

/// Gradient of `sum(seed)` w.r.t. the named input streams.
pub fn grad(
    text: &str,
    opts: &AsmOptions,
    payload: &Feeds,
    seed: &str,
    wrt: &[String],
) -> Result<BTreeMap<String, Value>> {
    let bound = asm::assemble(text, opts)?;
    let (feeds, tape) = forward_tape(&bound, payload)?;
    let seedv = feeds
        .get(seed)
        .ok_or_else(|| Error::runtime(format!("grad: seed stream '{seed}' not produced")))?;
    let mut g: HashMap<String, ArrayD<f64>> = HashMap::new();
    match seedv {
        Value::F64(a) => {
            g.insert(seed.to_string(), ones(a.shape()));
        }
        other => {
            return Err(Error::unimplemented(format!(
                "grad: seed must be F, got {other:?}"
            )))
        }
    }
    for (idx, ins) in bound.instrs.iter().enumerate().rev() {
        let out_name = &ins.outs[0];
        let dout = match g.get(out_name) {
            Some(d) => d.clone(),
            None => continue,
        };
        let step = &tape[idx];
        let mut dins = vjp(
            &step.mn,
            &step.operands,
            &step.inputs,
            &step.output,
            &dout,
            &bound.config,
        )?;
        if dins.len() != step.inputs.len() {
            return Err(Error::runtime(format!(
                "grad: {} returned {} gradients for {} streams",
                step.mn,
                dins.len(),
                step.inputs.len()
            )));
        }
        let mut si = 0;
        for (pos, arg) in ins.args.iter().enumerate() {
            if !step.stream[pos] {
                continue;
            }
            let din = dins[si].take();
            si += 1;
            if let Some(din) = din {
                let e = g
                    .entry(arg.clone())
                    .or_insert_with(|| ArrayD::zeros(din.raw_dim()));
                if e.raw_dim() != din.raw_dim() {
                    return Err(Error::runtime(format!(
                        "grad: shape drift at '{}' in {}",
                        arg, step.mn
                    )));
                }
                *e += &din;
            }
        }
    }
    let mut out = BTreeMap::new();
    for name in wrt {
        if let Some(v) = g.remove(name) {
            out.insert(name.clone(), Value::F64(v));
        }
    }
    Ok(out)
}
