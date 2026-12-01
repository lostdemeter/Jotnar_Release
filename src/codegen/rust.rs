//! Rust code emission (Target::Rust).
//!
//! Emits a self-contained Rust program (std only) implementing the
//! listing's graph with `Vec<f64>`/`Vec<i64>` streams. Contract:
//! `IN`/ `OUT` payload kinds accepted are exactly the raw binary
//! conventions of the C target — F streams as little-endian `f64`,
//! I streams as little-endian `i64` (payload F32/F64 and I64/U8/Bool
//! all lower to those two, as in `infer_shapes`). **T (triple)
//! streams are refused**: the emitter may change the schedule, not the
//! arithmetic; silently decoding a triple to f64 would change it.
//! Unsupported ops fail loud — there is no silent fallback, exactly
//! like the C backend.

use std::collections::HashMap;

use super::infer::{infer_shapes, CKind, StreamInfo};
use super::{Artifact, CompileOptions};
use crate::asm::{self};
use crate::error::{Error, Result};
use crate::ir::Config;
use crate::layout::is_literal;
use crate::payload::Feeds;

pub(crate) const HELPERS: &str = r#"
// ---- generated Rust helpers (std only) ----
fn erf_approx(x: f64) -> f64 {
    // Abramowitz & Stegun 7.1.26, |err| < 1.5e-7 (float parity tests use 1e-6).
    let s = x.signum();
    let x = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * x);
    let y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * (-x * x).exp();
    s * y
}
fn gelu(x: f64) -> f64 { 0.5 * x * (1.0 + erf_approx(x / std::f64::consts::SQRT_2)) }
fn sigmoid(x: f64) -> f64 { 1.0 / (1.0 + (-x).exp()) }
fn silu(x: f64) -> f64 { x / (1.0 + (-x).exp()) }
fn softmax_rows(x: &[f64], rows: usize, cols: usize) -> Vec<f64> {
    let mut o = vec![0f64; x.len()];
    for r in 0..rows {
        let row = &x[r * cols..(r + 1) * cols];
        let mx = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mut sum = 0f64;
        for j in 0..cols { let e = (row[j] - mx).exp(); o[r * cols + j] = e; sum += e; }
        if sum == 0.0 { continue; }
        for j in 0..cols { o[r * cols + j] /= sum; }
    }
    o
}
fn layernorm_rows(x: &[f64], w: &[f64], b: &[f64], rows: usize, cols: usize, eps: f64) -> Vec<f64> {
    let mut o = vec![0f64; x.len()];
    for r in 0..rows {
        let row = &x[r * cols..(r + 1) * cols];
        let mean: f64 = row.iter().sum::<f64>() / cols as f64;
        let var: f64 = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / cols as f64;
        let std = (var + eps).sqrt();
        for j in 0..cols {
            o[r * cols + j] = (row[j] - mean) / std * w[j] + b[j];
        }
    }
    o
}
#[allow(clippy::too_many_arguments)]
fn deconv2d_hwc(x: &[f64], wt: &[f64], b: &[f64], h: usize, w: usize, cin: usize,
                cout: usize, kh: usize, kw: usize, ho: usize, wo: usize,
                stride: i64, pad: i64) -> Vec<f64> {
    let mut o = vec![0f64; ho * wo * cout];
    for ch in 0..cout {
        for iy in 0..h {
            for ix in 0..w {
                for ky in 0..kh {
                    let oy = iy as i64 * stride - pad + ky as i64;
                    if oy < 0 || oy >= ho as i64 { continue; }
                    for kx in 0..kw {
                        let ox = ix as i64 * stride - pad + kx as i64;
                        if ox < 0 || ox >= wo as i64 { continue; }
                        for ci in 0..cin {
                            o[(oy as usize * wo + ox as usize) * cout + ch] +=
                                x[(iy * w + ix) * cin + ci]
                                * wt[((ch * kh + ky) * kw + kx) * cin + ci];
                        }
                    }
                }
            }
        }
        for i in 0..ho * wo {
            o[i * cout + ch] += b[ch];
        }
    }
    o
}
#[allow(clippy::too_many_arguments)]
fn conv2d_rows(x: &[f64], wt: &[f64], b: &[f64], h: usize, w: usize,
                cin: usize, cout: usize, kh: usize, kw: usize,
                ho: usize, wo: usize, stride: i64, pad: i64,
                row0: usize, row1: usize, out: &mut [f64]) {
    for co in 0..cout {
        for oy in row0..row1 {
            for ox in 0..wo {
                let mut acc = b[co];
                for ky in 0..kh {
                    let iy = oy as i64 * stride + ky as i64 - pad;
                    if iy < 0 || iy >= h as i64 { continue; }
                    for kx in 0..kw {
                        let ix = ox as i64 * stride + kx as i64 - pad;
                        if ix < 0 || ix >= w as i64 { continue; }
                        for ci in 0..cin {
                            acc += x[(iy as usize * w + ix as usize) * cin + ci]
                                 * wt[((co * kh + ky) * kw + kx) * cin + ci];
                        }
                    }
                }
                out[((oy - row0) * wo + ox) * cout + co] = acc;
            }
        }
    }
}

fn jotnar_threads() -> usize {
    std::env::var("JOTNAR_THREADS").ok()
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|&n| n > 0)
        .unwrap_or_else(|| std::thread::available_parallelism()
            .map(|n| n.get()).unwrap_or(1))
        .max(1)
}

fn conv_threads(rows: usize) -> usize {
    jotnar_threads().min(rows.max(1))
}

#[allow(clippy::too_many_arguments)]
fn conv2d_hwc(x: &[f64], wt: &[f64], b: &[f64], h: usize, w: usize, cin: usize,
              cout: usize, kh: usize, kw: usize, ho: usize, wo: usize,
              stride: i64, pad: i64) -> Vec<f64> {
    let mut o = vec![0f64; ho * wo * cout];
    let nt = conv_threads(ho);
    let chunk = (ho + nt - 1) / nt;
    if nt <= 1 || chunk == 0 {
        conv2d_rows(x, wt, b, h, w, cin, cout, kh, kw, ho, wo,
                    stride, pad, 0, ho, &mut o);
        return o;
    }
    std::thread::scope(|s| {
        for (ri, out_chunk) in o.chunks_mut(chunk * wo * cout).enumerate() {
            let row0 = ri * chunk;
            let row1 = (row0 + chunk).min(ho);
            s.spawn(move || {
                conv2d_rows(x, wt, b, h, w, cin, cout, kh, kw, ho, wo,
                            stride, pad, row0, row1, out_chunk);
            });
        }
    });
    o
}

fn resize2d_hwc(x: &[f64], h: usize, w: usize, c: usize, ho: usize, wo: usize, align: bool) -> Vec<f64> {
    let mut o = vec![0f64; ho * wo * c];
    for oy in 0..ho {
        let sy = if align {
            if ho > 1 { oy as f64 * (h as f64 - 1.0) / (ho as f64 - 1.0) } else { 0.0 }
        } else {
            (oy as f64 + 0.5) * h as f64 / ho as f64 - 0.5
        };
        let sy = sy.clamp(0.0, h as f64 - 1.0);
        let y0 = sy.floor() as usize;
        let y1 = (y0 + 1).min(h - 1);
        let wy = sy - y0 as f64;
        for ox in 0..wo {
            let sx = if align {
                if wo > 1 { ox as f64 * (w as f64 - 1.0) / (wo as f64 - 1.0) } else { 0.0 }
            } else {
                (ox as f64 + 0.5) * w as f64 / wo as f64 - 0.5
            };
            let sx = sx.clamp(0.0, w as f64 - 1.0);
            let x0 = sx.floor() as usize;
            let x1 = (x0 + 1).min(w - 1);
            let wx = sx - x0 as f64;
            for cc in 0..c {
                let v00 = x[(y0 * w + x0) * c + cc];
                let v01 = x[(y0 * w + x1) * c + cc];
                let v10 = x[(y1 * w + x0) * c + cc];
                let v11 = x[(y1 * w + x1) * c + cc];
                o[(oy * wo + ox) * c + cc] = (1.0 - wy) * (1.0 - wx) * v00
                    + (1.0 - wy) * wx * v01
                    + wy * (1.0 - wx) * v10
                    + wy * wx * v11;
            }
        }
    }
    o
}
fn matmul(a: &[f64], b: &[f64], m: usize, k: usize, n: usize) -> Vec<f64> {
    let mut o = vec![0f64; m * n];
    for i in 0..m {
        for kk in 0..k {
            let aik = a[i * k + kk];
            for j in 0..n {
                o[i * n + j] += aik * b[kk * n + j];
            }
        }
    }
    o
}


// ---- training-step VJP/Adam helpers (f64; generated by the step listing) ----
fn mm_bwd(a: &[f64], b: &[f64], dout: &[f64], m: usize, k: usize, n: usize)
    -> (Vec<f64>, Vec<f64>)
{
    let mut da = vec![0.0f64; m*k];
    let mut db = vec![0.0f64; k*n];
    for i in 0..m {
        for p in 0..k {
            let av = a[i*k+p];
            for j in 0..n {
                let g = dout[i*n+j];
                da[i*k+p] += g * b[p*n+j];
                db[p*n+j] += av * g;
            }
        }
    }
    (da, db)
}

fn mmb_bwd(a: &[f64], b: &[f64], dout: &[f64], m: usize, k: usize, n: usize)
    -> (Vec<f64>, Vec<f64>, Vec<f64>)
{
    let (da, db) = mm_bwd(a, b, dout, m, k, n);
    let mut dbi = vec![0.0f64; n];
    for i in 0..m { for j in 0..n { dbi[j] += dout[i*n+j]; } }
    (da, db, dbi)
}

fn ln_bwd(x: &[f64], w: &[f64], dout: &[f64], rows: usize, cols: usize, eps: f64)
    -> (Vec<f64>, Vec<f64>, Vec<f64>)
{
    let mut dx = vec![0.0f64; rows*cols];
    let mut dw = vec![0.0f64; cols];
    let mut db = vec![0.0f64; cols];
    for r in 0..rows {
        let row = &x[r*cols..(r+1)*cols];
        let mean = row.iter().sum::<f64>() / cols as f64;
        let var = row.iter().map(|v| (v-mean)*(v-mean)).sum::<f64>() / cols as f64;
        let std = (var + eps).sqrt();
        let mut dg = vec![0.0f64; cols];
        let mut m1 = 0.0f64;
        let mut m2 = 0.0f64;
        for j in 0..cols {
            let xhat = (row[j]-mean)/std;
            let g = dout[r*cols+j];
            dw[j] += g * xhat;
            db[j] += g;
            dg[j] = g * w[j];
            m1 += dg[j];
            m2 += dg[j] * xhat;
        }
        m1 /= cols as f64;
        m2 /= cols as f64;
        for j in 0..cols {
            let xhat = (row[j]-mean)/std;
            dx[r*cols+j] = (dg[j] - m1 - xhat*m2) / std;
        }
    }
    (dx, dw, db)
}

fn sm_bwd(y: &[f64], dout: &[f64], rows: usize, cols: usize) -> Vec<f64> {
    let mut dx = vec![0.0f64; rows*cols];
    for r in 0..rows {
        let dot: f64 = (0..cols).map(|j| dout[r*cols+j] * y[r*cols+j]).sum();
        for j in 0..cols { dx[r*cols+j] = y[r*cols+j] * (dout[r*cols+j] - dot); }
    }
    dx
}

fn cat_bwd(dout: &[f64], ra: usize, ca: usize, rb: usize, cb: usize, axis: usize)
    -> (Vec<f64>, Vec<f64>)
{
    if axis == 0 {
        (dout[..ra*ca].to_vec(), dout[ra*ca..].to_vec())
    } else {
        let mut da = vec![0.0f64; ra*ca];
        let mut db = vec![0.0f64; rb*cb];
        for i in 0..ra {
            da[i*ca..(i+1)*ca].copy_from_slice(&dout[i*(ca+cb)..i*(ca+cb)+ca]);
            db[i*cb..(i+1)*cb].copy_from_slice(&dout[i*(ca+cb)+ca..(i+1)*(ca+cb)]);
        }
        (da, db)
    }
}

fn slice_bwd(dout: &[f64], axis: usize, start: usize, end: usize, ra: usize, ca: usize) -> Vec<f64> {
    let mut dx = vec![0.0f64; ra*ca];
    if axis == 0 {
        dx[start*ca..end*ca].copy_from_slice(dout);
    } else {
        for i in 0..ra { dx[i*ca+start..i*ca+end].copy_from_slice(&dout[i*(end-start)..(i+1)*(end-start)]); }
    }
    dx
}

fn conv2d_bwd(x: &[f64], wt: &[f64], dout: &[f64], h: usize, w: usize, cin: usize,
              cout: usize, kh: usize, kw: usize, ho: usize, wo: usize, stride: i64, pad: i64)
    -> (Vec<f64>, Vec<f64>, Vec<f64>)
{
    let mut dx = vec![0.0f64; h*w*cin];
    let mut dw = vec![0.0f64; cout*kh*kw*cin];
    let mut db = vec![0.0f64; cout];
    for oy in 0..ho {
        for ox in 0..wo {
            for co in 0..cout {
                let g = dout[(oy*wo+ox)*cout+co];
                db[co] += g;
                for ky in 0..kh {
                    let iy = oy as i64 * stride + ky as i64 - pad;
                    if iy < 0 || iy >= h as i64 { continue; }
                    for kx in 0..kw {
                        let ix = ox as i64 * stride + kx as i64 - pad;
                        if ix < 0 || ix >= w as i64 { continue; }
                        let xb = (iy as usize * w + ix as usize) * cin;
                        let wb = ((co*kh+ky)*kw+kx)*cin;
                        for ci in 0..cin {
                            dw[wb+ci] += g * x[xb+ci];
                            dx[xb+ci] += g * wt[wb+ci];
                        }
                    }
                }
            }
        }
    }
    (dx, dw, db)
}

fn deconv2d_bwd(x: &[f64], wt: &[f64], dout: &[f64], h: usize, w: usize, cin: usize,
                cout: usize, kh: usize, kw: usize, ho: usize, wo: usize, stride: i64, pad: i64)
    -> (Vec<f64>, Vec<f64>, Vec<f64>)
{
    let mut dx = vec![0.0f64; h*w*cin];
    let mut dw = vec![0.0f64; cout*kh*kw*cin];
    let mut db = vec![0.0f64; cout];
    for i in 0..ho*wo { for ch in 0..cout { db[ch] += dout[i*cout+ch]; } }
    for iy in 0..h {
        for ix in 0..w {
            for ky in 0..kh {
                let oy = iy as i64 * stride - pad + ky as i64;
                if oy < 0 || oy >= ho as i64 { continue; }
                for kx in 0..kw {
                    let ox = ix as i64 * stride - pad + kx as i64;
                    if ox < 0 || ox >= wo as i64 { continue; }
                    for ch in 0..cout {
                        let g = dout[(oy as usize*wo+ox as usize)*cout+ch];
                        for ci in 0..cin {
                            dw[((ch*kh+ky)*kw+kx)*cin+ci] += g * x[(iy*w+ix)*cin+ci];
                            dx[(iy*w+ix)*cin+ci] += g * wt[((ch*kh+ky)*kw+kx)*cin+ci];
                        }
                    }
                }
            }
        }
    }
    (dx, dw, db)
}

fn resize2d_bwd(dout: &[f64], h: usize, w: usize, c: usize, ho: usize, wo: usize, align: bool) -> Vec<f64> {
    let mut dx = vec![0.0f64; h*w*c];
    for oy in 0..ho {
        let sy = if align { if ho > 1 { oy as f64 * (h as f64 - 1.0) / (ho as f64 - 1.0) } else { 0.0 } }
                 else { (oy as f64 + 0.5) * h as f64 / ho as f64 - 0.5 };
        let sy = sy.max(0.0).min(h as f64 - 1.0);
        let y0 = sy.floor() as usize;
        let y1 = (y0+1).min(h-1);
        let wy = sy - y0 as f64;
        for ox in 0..wo {
            let sx = if align { if wo > 1 { ox as f64 * (w as f64 - 1.0) / (wo as f64 - 1.0) } else { 0.0 } }
                     else { (ox as f64 + 0.5) * w as f64 / wo as f64 - 0.5 };
            let sx = sx.max(0.0).min(w as f64 - 1.0);
            let x0 = sx.floor() as usize;
            let x1 = (x0+1).min(w-1);
            let wx = sx - x0 as f64;
            for cc in 0..c {
                let g = dout[(oy*wo+ox)*c+cc];
                dx[(y0*w+x0)*c+cc] += (1.0-wy)*(1.0-wx)*g;
                dx[(y0*w+x1)*c+cc] += (1.0-wy)*wx*g;
                dx[(y1*w+x0)*c+cc] += wy*(1.0-wx)*g;
                dx[(y1*w+x1)*c+cc] += wy*wx*g;
            }
        }
    }
    dx
}

fn gelu_grad(v: &[f64], d: &[f64]) -> Vec<f64> {
    v.iter().zip(d).map(|(x, g)| {
        let cdf = 0.5 * (1.0 + erf_approx(x / std::f64::consts::SQRT_2));
        let pdf = (-0.5 * x * x).exp() / (2.0 * std::f64::consts::PI).sqrt();
        g * (cdf + x * pdf)
    }).collect()
}

fn silu_bwd(x: &[f64], d: &[f64]) -> Vec<f64> {
    x.iter().zip(d).map(|(v,g)| { let s = sigmoid(*v); g * (s + v*s*(1.0-s)) }).collect()
}

fn relu_bwd(x: &[f64], d: &[f64]) -> Vec<f64> {
    x.iter().zip(d).map(|(v,g)| if *v > 0.0 { *g } else { 0.0 }).collect()
}

fn adam2(p: &[f64], g: &[f64], m: &[f64], v: &[f64], t: f64, lr: f64, b1: f64, b2: f64)
    -> (Vec<f64>, Vec<f64>, Vec<f64>)
{
    // f32 arithmetic, operation-for-operation with ops::vjp::op_adam. The
    // emitted trainer and the interpreter must not disagree on the optimizer.
    let t = t as f32;
    let lr = lr as f32;
    let b1 = b1 as f32;
    let b2 = b2 as f32;
    let mh = 1.0f32 - b1.powf(t);
    let vh = 1.0f32 - b2.powf(t);
    let mut pn = vec![0.0f64; p.len()];
    let mut mn = vec![0.0f64; p.len()];
    let mut vn = vec![0.0f64; p.len()];
    for i in 0..p.len() {
        let gi = g[i] as f32;
        let mi = b1 * (m[i] as f32) + (1.0 - b1) * gi;
        let vi = b2 * (v[i] as f32) + (1.0 - b2) * gi * gi;
        let pi = p[i] as f32 - lr * (mi / mh) / ((vi / vh).sqrt() + 1e-8);
        pn[i] = pi as f64;
        mn[i] = mi as f64;
        vn[i] = vi as f64;
    }
    (pn, mn, vn)
}

fn transpose2(x: &[f64], r: usize, c: usize) -> Vec<f64> {
    let mut o = vec![0.0f64; r * c];
    for i in 0..r { for j in 0..c { o[j * r + i] = x[i * c + j]; } }
    o
}

fn mul_bwd(a: &[f64], b: &[f64], dout: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let da = a.iter().zip(b).zip(dout).map(|((&a, &b), &g)| g * b).collect();
    let db = a.iter().zip(b).zip(dout).map(|((&a, &b), &g)| g * a).collect();
    (da, db)
}
"#;

pub(crate) fn sanitize_rust(name: &str) -> String {
    let mut out: String = name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if out
        .chars()
        .next()
        .map(|c| c.is_ascii_digit())
        .unwrap_or(false)
    {
        out = format!("_{out}");
    }
    // Raw identifiers are not allowed for self/Self/super/crate.
    if matches!(out.as_str(), "self" | "Self" | "super" | "crate") {
        return format!("_{out}");
    }
    match out.as_str() {
        "fn" | "let" | "mut" | "type" | "impl" | "struct" | "enum" | "match" | "if" | "else"
        | "for" | "while" | "loop" | "return" | "break" | "continue" | "mod" | "pub" | "use"
        | "where" | "as" | "in" | "dyn" | "async" | "await" | "move" | "ref" | "true" | "false"
        | "unsafe" | "extern" | "static" | "const" | "trait" | "yield" | "try" | "box" => {
            format!("r#{out}")
        }
        _ => out,
    }
}

pub fn compile_rust(text: &str, opts: &CompileOptions, sample: Feeds) -> Result<Artifact> {
    if opts.outputs.is_empty() {
        return Err(Error::asm(
            "compile_program needs outputs=[...] (OUT streams)",
        ));
    }
    // F/I subset: refuse any T input up front (before shape inference
    // re-labels it), so the refusal is typed and not masked.
    for (name, v) in &sample {
        if matches!(v, crate::value::Value::Triple(_)) {
            return Err(Error::unimplemented(format!(
                "Rust backend: T (triple) stream '{name}' not supported (F/I subset only)"
            )));
        }
    }
    let mut bound = asm::assemble(text, &opts.asm)?;
    // Make an explicit `CONFIG f_width 32` reach the existing `accept` knob the
    // emitter reads, and refuse an impossible lane before any code is written.
    crate::lane::normalize(&mut bound.config)?;
    let _lane_spec = crate::lane::resolve(
        &bound.config,
        false,
        crate::lane::has_float(&bound, Some(&sample)),
        "rust",
    )?;
    let source_inputs: Vec<String> = bound.inputs.iter().map(|d| d.name.clone()).collect();
    let source_outputs = opts.outputs.clone();
    let mut sample = sample;
    let mut outputs = opts.outputs.clone();
    // Sanitize identifiers (kept separate so C names never leak).
    let mut known: std::collections::HashSet<String> =
        bound.inputs.iter().map(|d| d.name.clone()).collect();
    for ins in &bound.instrs {
        known.extend(ins.outs.iter().cloned());
    }
    let mut map: std::collections::HashMap<String, String> = std::collections::HashMap::new();
    let mut seen: std::collections::HashMap<String, String> = std::collections::HashMap::new();
    for n in &known {
        let c = sanitize_rust(n);
        if let Some(prev) = seen.get(&c) {
            if prev != n {
                return Err(Error::asm(format!(
                    "emit-rust: stream names {prev:?} and {n:?} collide as Rust identifier {c:?}"
                )));
            }
        }
        seen.insert(c.clone(), n.clone());
        map.insert(n.clone(), c);
    }
    let remap = |x: &str| -> String { map.get(x).cloned().unwrap_or_else(|| x.to_string()) };
    for decl in &mut bound.inputs {
        decl.name = remap(&decl.name);
    }
    for ins in &mut bound.instrs {
        for o in &mut ins.outs {
            *o = remap(o);
        }
        for a in &mut ins.args {
            if known.contains(a) {
                *a = remap(a);
            }
        }
    }
    for o in outputs.iter_mut() {
        *o = remap(o);
    }
    let old = std::mem::take(&mut sample);
    let mut next = Feeds::new();
    for (k, v) in old {
        next.insert(remap(&k), v);
    }
    sample = next;

    let streams = infer_shapes(&bound, &sample)?;
    // Contract: Rust is an F/I subset. Refuse any T stream loudly.
    for (name, s) in &streams {
        if s.kind == CKind::T {
            return Err(Error::unimplemented(format!(
                "Rust backend: T (triple) stream '{name}' not supported (F/I subset only)"
            )));
        }
    }
    for o in &outputs {
        if !streams.contains_key(o) {
            return Err(Error::asm(format!(
                "compile_program: output '{o}' is not a stream"
            )));
        }
    }
    let in_names: Vec<String> = bound.inputs.iter().map(|d| d.name.clone()).collect();
    let serve_in = bound.config.get("serve_input").map(str::to_string);
    let serve_out = bound.config.get("serve_output").map(str::to_string);
    if serve_in.is_some() != serve_out.is_some() {
        return Err(Error::asm(
            "Rust serve mode needs both CONFIG serve_input and CONFIG serve_output",
        ));
    }
    if let Some(n) = &serve_in {
        let s = streams
            .get(n)
            .ok_or_else(|| Error::asm(format!("Rust serve_input '{n}' is not a stream")))?;
        if !matches!(s.kind, CKind::F | CKind::I) {
            return Err(Error::unimplemented("Rust serve_input must be F or I"));
        }
        if !in_names.contains(n) {
            return Err(Error::asm("Rust serve_input must be an IN stream"));
        }
    }
    if let Some(n) = &serve_out {
        let s = streams
            .get(n)
            .ok_or_else(|| Error::asm(format!("Rust serve_output '{n}' is not a stream")))?;
        if !matches!(s.kind, CKind::F | CKind::I) {
            return Err(Error::unimplemented("Rust serve_output must be F or I"));
        }
        if !outputs.contains(n) {
            return Err(Error::asm("Rust serve_output must be an output"));
        }
    }
    let serve = serve_in.is_some();

    // Explicit acceptance mode. The default Rust realization is f64; a
    // listing opts into the less accurate f32 path with `CONFIG accept f32`.
    // The non-FPU/T2 targets remain the exact verification path.
    // `--target frame` is sugar for the f32 acceptance realization on a
    // The NEON/frame realization is deferred to its own package; the scalar
    // f32 path below is the acceptance lane until then.
    let accept_f32 = match bound.config.get("accept") {
        None => false,
        Some("f32") => true,
        Some(other) => {
            return Err(Error::asm(format!(
                "CONFIG accept '{other}': only 'f32' is a Rust acceptance mode"
            )))
        }
    };
    // Make the realization visible to the rest of codegen (call sites) and to
    // the emitted metadata: `--target frame` reports accept/f32 like an
    // explicit `CONFIG accept f32`.
    if accept_f32 && bound.config.get("accept") != Some("f32") {
        bound.config.insert("accept", "f32");
    }
    let dump: Vec<String> = match bound.config.get("dump") {
        Some(list) => list
            .split(',')
            .map(|x| x.trim().to_string())
            .filter(|x| !x.is_empty())
            .collect(),
        None => Vec::new(),
    };
    let ty = if accept_f32 { "f32" } else { "f64" };
    let sz = if accept_f32 { 4 } else { 8 };
    // NEON is an explicit optimization of the f32 acceptance lane, never a
    // silent one: it requires `CONFIG accept f32`, and the emitted program
    // falls back to the scalar path on non-aarch64 builds.
    let neon = match bound.config.get("neon") {
        None | Some("off") => false,
        Some("on") => {
            if !accept_f32 {
                return Err(Error::asm(
                    "CONFIG neon on requires CONFIG accept f32; the f64 and exact lanes stay scalar",
                ));
            }
            true
        }
        Some(other) => {
            return Err(Error::asm(format!(
                "CONFIG neon '{other}': only 'on' or 'off'"
            )))
        }
    };
    let read_fn = if accept_f32 {
        "read_f32_file"
    } else {
        "read_f64_file"
    };
    let write_fn = if accept_f32 {
        "write_f32_file"
    } else {
        "write_f64_file"
    };
    let helpers = if accept_f32 {
        HELPERS.replace("f64", "f32")
    } else {
        HELPERS.to_string()
    };
    let io_helpers = if accept_f32 {
        IO_HELPERS_F32
    } else {
        IO_HELPERS
    };
    let profile = match bound.config.get("profile") {
        None => false,
        Some("1") | Some("true") => true,
        Some(other) => return Err(Error::asm(format!("CONFIG profile '{other}': use 1/true"))),
    };

    // Load body: reads raw argv files (F as f64 or the explicit f32
    // acceptance type, I as i64), mirroring the C backend's file convention.
    let mut parts: Vec<String> = vec![
        "// generated by jotnar emit-rust (Target::Rust)".to_string(),
        "use std::env;\nuse std::io::{Read, Write};".to_string(),
        HELPERS.to_string(),
        "fn main() {".to_string(),
        "    let args: Vec<String> = env::args().collect();".to_string(),
    ];
    // Build main body properly
    let mut body: Vec<String> = Vec::new();
    if !dump.is_empty() {
        body.push("    let _ = std::fs::create_dir_all(\"/tmp/jotnar-dump\");".into());
    }
    body.push("    let __serve = args.get(1).map(|s| s == \"--serve\").unwrap_or(false);".into());
    body.push("    let mut __ai = if __serve { 2 } else { 1 };".into());
    for n in &in_names {
        let s = streams.get(n).unwrap();
        let mutable = if serve_in.as_deref() == Some(n.as_str()) {
            "mut "
        } else {
            ""
        };
        match s.kind {
            CKind::F => {
                body.push(format!(
                    "    let {mutable}{n}: Vec<{ty}> = {read_fn}(&args[__ai]);"
                ));
                if let Some(cnt) = s.elems() {
                    body.push(format!("    __expect_len({n}.len(), {cnt}, \"{n}\");"));
                }
                body.push("    __ai += 1;".into());
            }
            CKind::I => {
                body.push(format!(
                    "    let {mutable}{n}: Vec<i64> = read_i64_file(&args[__ai]);"
                ));
                if let Some(cnt) = s.elems() {
                    body.push(format!("    __expect_len({n}.len(), {cnt}, \"{n}\");"));
                }
                body.push("    __ai += 1;".into());
            }
            CKind::T => {
                return Err(Error::unimplemented(format!(
                    "Rust backend: T (triple) stream '{n}' not supported (F/I subset only)"
                )));
            }
        }
    }
    for o in &outputs {
        if in_names.contains(o) {
            continue;
        }
        let s = streams.get(o).unwrap();
        let cnt = s.elems().unwrap_or(0);
        match s.kind {
            CKind::F | CKind::T => {
                body.push(format!("    let mut {o}: Vec<{ty}> = vec![0.0; {cnt}];"));
            }
            CKind::I => {
                body.push(format!("    let mut {o}: Vec<i64> = vec![0; {cnt}];"));
            }
        }
    }
    // Intermediates
    {
        let mut inter: Vec<String> = Vec::new();
        for ins in &bound.instrs {
            for x in &ins.outs {
                if !in_names.contains(x) && !outputs.contains(x) && !inter.contains(x) {
                    inter.push(x.clone());
                }
            }
        }
        for x in &inter {
            let s = streams.get(x).unwrap();
            let cnt = s.elems().unwrap_or(0);
            if s.kind == CKind::T {
                return Err(Error::unimplemented(format!(
                    "Rust backend: T (triple) stream '{x}' not supported (F/I subset only)"
                )));
            }
            match s.kind {
                CKind::F => {
                    body.push(format!("    let mut {x}: Vec<{ty}> = vec![0.0; {cnt}];"));
                }
                CKind::I => {
                    body.push(format!("    let mut {x}: Vec<i64> = vec![0; {cnt}];"));
                }
                CKind::T => unreachable!(),
            }
        }
    }
    // helpers for file IO (injected once at top of main via parts already; add fns here as free fns)
    // instructions
    let mut ops: Vec<String> = Vec::new();
    let mut op_i = 0usize;
    for ins in &bound.instrs {
        match ins.mn.as_str() {
            "__REPEAT__" | "__END__" | "__BREAK__" => {
                return Err(Error::unimplemented(format!(
                    "Rust backend {} not yet (fail loud)",
                    ins.mn
                )))
            }
            _ => {
                let stmt = pattern_rust(&ins.mn, &ins.outs, &ins.args, &streams, &bound.config)?;
                if profile {
                    let out = ins.outs.first().cloned().unwrap_or_default();
                    let prof = format!("jotnar-prof,{},{},{},", ins.line, ins.mn, out);
                    ops.push(format!(
                        "    /* L{}: {} */\n    let __pt_{} = std::time::Instant::now();\n    {}\n    eprintln!(\"{}{{:.9}}\", __pt_{}.elapsed().as_secs_f64());",
                        ins.line,
                        ins.mn,
                        op_i,
                        stmt.trim(),
                        prof,
                        op_i
                    ));
                } else {
                    ops.push(format!(
                        "    /* L{}: {} */\n    {}",
                        ins.line,
                        ins.mn,
                        stmt.trim()
                    ));
                }
                if let Some(out) = ins.outs.first() {
                    if dump.iter().any(|d| d == out) {
                        if let Some(last) = ops.last_mut() {
                            last.push_str(&format!(
                                "\n    write_{ty}_file(\"/tmp/jotnar-dump/{out}.f32\", &{out});"
                            ));
                        }
                    }
                }
                op_i += 1;
            }
        }
    }

    let normal_ops = |body: &mut Vec<String>| {
        body.extend(ops.iter().cloned());
        for o in &outputs {
            let kind = streams.get(o).map(|s| s.kind).unwrap_or(CKind::F);
            match kind {
                CKind::I => body.push(format!("    write_i64_file(&args[__ai], &{o});")),
                _ => body.push(format!("    {write_fn}(&args[__ai], &{o});")),
            }
            body.push("    __ai += 1;".into());
        }
    };
    if serve {
        let si = serve_in.as_deref().unwrap();
        let so = serve_out.as_deref().unwrap();
        let skind = streams.get(si).unwrap().kind;
        body.push("    if __serve {".into());
        body.push("        let mut __in = std::io::stdin();".into());
        body.push(format!(
            "        let mut __frame = vec![0u8; {si}.len() * {sz}];"
        ));
        body.push("        loop {".into());
        body.push("            if __in.read_exact(&mut __frame).is_err() { break; }".into());
        match skind {
            CKind::F => body.push(format!(
                "            for (i, v) in {si}.iter_mut().enumerate() {{ *v = {ty}::from_le_bytes(__frame[i*{sz}..i*{sz}+{sz}].try_into().unwrap()); }}"
            )),
            CKind::I => body.push(format!(
                "            for (i, v) in {si}.iter_mut().enumerate() {{ *v = i64::from_le_bytes(__frame[i*8..i*8+8].try_into().unwrap()); }}"
            )),
            CKind::T => unreachable!(),
        }
        body.extend(ops.iter().cloned());
        let okind = streams.get(so).unwrap().kind;
        body.push("            let mut __out = std::io::stdout();".into());
        match okind {
            CKind::F => body.push(format!(
                "            for v in &{so} {{ __out.write_all(&v.to_le_bytes()).unwrap(); }}"
            )),
            CKind::I => body.push(format!(
                "            for v in &{so} {{ __out.write_all(&v.to_le_bytes()).unwrap(); }}"
            )),
            CKind::T => unreachable!(),
        }
        body.push("            __out.flush().unwrap();".into());
        body.push("        }".into());
        body.push("    } else {".into());
        normal_ops(&mut body);
        body.push("    }".into());
    } else {
        normal_ops(&mut body);
    }
    parts.push(body.join("\n"));
    parts.push("}".to_string());

    // inject file-IO helpers before main (they are used but not defined in HELPERS)
    let mut full = String::new();
    full.push_str(&parts[0]);
    full.push('\n');
    full.push_str(&parts[1]);
    full.push('\n');
    full.push_str(&helpers);
    full.push('\n');
    full.push_str(io_helpers);
    full.push('\n');
    if accept_f32 {
        // The f32 definitions are required whenever the lane is selected; the
        // vector path inside them is opt-in and falls back to the f32 scalar
        // helpers when NEON_ENABLED is false or the host is not aarch64.
        full.push_str(&format!("const NEON_ENABLED: bool = {neon};\n"));
        full.push_str(NEON_MATMUL_F32);
        full.push('\n');
        full.push_str(NEON_CONV_F32);
        full.push('\n');
    }
    // skip parts[2] (generated decls) — body already contains loads
    for p in parts.iter().skip(3) {
        full.push_str(p);
        full.push('\n');
    }

    let n_argv = 1 + in_names.len() + outputs.len();
    Ok(Artifact {
        source: full,
        streams,
        inputs: in_names,
        outputs,
        source_inputs,
        source_outputs,
        config: bound.config.clone(),
        n_argv,
        warm_frame: false,
    })
}

const IO_HELPERS: &str = r#"
fn __checked_bytes(p: &str, width: usize) -> Vec<u8> {
    let raw = std::fs::read(p).expect("read input");
    if raw.len() % width != 0 {
        eprintln!("input '{p}' has {} bytes, not a multiple of {width}; refusing", raw.len());
        std::process::exit(2);
    }
    raw
}
fn read_f64_file(p: &str) -> Vec<f64> {
    let raw = __checked_bytes(p, 8);
    raw.chunks_exact(8).map(|c| f64::from_le_bytes([c[0],c[1],c[2],c[3],c[4],c[5],c[6],c[7]])).collect()
}
fn read_i64_file(p: &str) -> Vec<i64> {
    let raw = __checked_bytes(p, 8);
    raw.chunks_exact(8).map(|c| i64::from_le_bytes([c[0],c[1],c[2],c[3],c[4],c[5],c[6],c[7]])).collect()
}
fn write_f64_file(p: &str, v: &[f64]) {
    let mut buf = Vec::with_capacity(v.len()*8);
    for x in v { buf.extend_from_slice(&x.to_le_bytes()); }
    std::fs::write(p, buf).expect("write output");
}
fn write_i64_file(p: &str, v: &[i64]) {
    let mut buf = Vec::with_capacity(v.len()*8);
    for x in v { buf.extend_from_slice(&x.to_le_bytes()); }
    std::fs::write(p, buf).expect("write output");
}
fn __expect_len(actual: usize, expected: usize, name: &str) {
    if actual != expected {
        eprintln!("input '{name}' has {actual} elements, expected {expected}; refusing");
        std::process::exit(2);
    }
}
"#;

const IO_HELPERS_F32: &str = r#"
fn __checked_bytes(p: &str, width: usize) -> Vec<u8> {
    let raw = std::fs::read(p).expect("read input");
    if raw.len() % width != 0 {
        eprintln!("input '{p}' has {} bytes, not a multiple of {width}; refusing", raw.len());
        std::process::exit(2);
    }
    raw
}
fn read_f32_file(p: &str) -> Vec<f32> {
    let raw = __checked_bytes(p, 4);
    raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0],c[1],c[2],c[3]])).collect()
}
fn erf_approx_f32(x: f32) -> f32 {
    let s = if x < 0.0 { -1.0 } else { 1.0 };
    let x = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * x);
    let y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * (-x * x).exp();
    s * y
}
fn gelu_f32(x: f32) -> f32 { 0.5 * x * (1.0 + erf_approx_f32(x / std::f32::consts::SQRT_2)) }
fn gelu_rows_f32(x: &[f32]) -> Vec<f32> { x.iter().map(|v| gelu_f32(*v)).collect() }
fn softmax_rows_f32(x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    assert_eq!(x.len(), rows * cols, "softmax_f32: length");
    let mut o = vec![0f32; x.len()];
    for r in 0..rows {
        let row = &x[r * cols..(r + 1) * cols];
        let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0f32;
        for j in 0..cols { let e = (row[j] - mx).exp(); o[r * cols + j] = e; sum += e; }
        if sum == 0.0 { continue; }
        for j in 0..cols { o[r * cols + j] /= sum; }
    }
    o
}
fn matmul_f32(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    assert_eq!(a.len(), m * k, "matmul_f32: A length");
    assert_eq!(b.len(), k * n, "matmul_f32: B length");
    let mut o = vec![0f32; m * n];
    for i in 0..m {
        for kk in 0..k {
            let aik = a[i * k + kk];
            for j in 0..n { o[i * n + j] += aik * b[kk * n + j]; }
        }
    }
    o
}
#[allow(clippy::too_many_arguments)]
fn conv2d_rows_f32(x: &[f32], wt: &[f32], b: &[f32], h: usize, w: usize,
                   cin: usize, cout: usize, kh: usize, kw: usize,
                   ho: usize, wo: usize, stride: i64, pad: i64,
                   row0: usize, row1: usize, out: &mut [f32]) {
    for co in 0..cout {
        for oy in row0..row1 {
            for ox in 0..wo {
                let mut acc = b[co];
                for ky in 0..kh {
                    let iy = oy as i64 * stride + ky as i64 - pad;
                    if iy < 0 || iy >= h as i64 { continue; }
                    for kx in 0..kw {
                        let ix = ox as i64 * stride + kx as i64 - pad;
                        if ix < 0 || ix >= w as i64 { continue; }
                        for ci in 0..cin {
                            acc += x[(iy as usize * w + ix as usize) * cin + ci]
                                 * wt[((co * kh + ky) * kw + kx) * cin + ci];
                        }
                    }
                }
                out[((oy - row0) * wo + ox) * cout + co] = acc;
            }
        }
    }
}
#[allow(clippy::too_many_arguments)]
fn conv2d_hwc_f32(x: &[f32], wt: &[f32], b: &[f32], h: usize, w: usize, cin: usize,
                  cout: usize, kh: usize, kw: usize, ho: usize, wo: usize,
                  stride: i64, pad: i64) -> Vec<f32> {
    assert_eq!(x.len(), h * w * cin, "conv2d_f32: X length");
    assert_eq!(wt.len(), cout * kh * kw * cin, "conv2d_f32: W length");
    assert_eq!(b.len(), cout, "conv2d_f32: B length");
    let mut o = vec![0f32; ho * wo * cout];
    conv2d_rows_f32(x, wt, b, h, w, cin, cout, kh, kw, ho, wo, stride, pad, 0, ho, &mut o);
    o
}
#[allow(clippy::too_many_arguments)]
fn deconv2d_hwc_f32(x: &[f32], wt: &[f32], b: &[f32], h: usize, w: usize, cin: usize,
                    cout: usize, kh: usize, kw: usize, ho: usize, wo: usize,
                    stride: i64, pad: i64) -> Vec<f32> {
    assert_eq!(x.len(), h * w * cin, "deconv2d_f32: X length");
    assert_eq!(wt.len(), cout * kh * kw * cin, "deconv2d_f32: W length");
    assert_eq!(b.len(), cout, "deconv2d_f32: B length");
    let mut o = vec![0f32; ho * wo * cout];
    for ch in 0..cout {
        for iy in 0..h {
            for ix in 0..w {
                for ky in 0..kh {
                    let oy = iy as i64 * stride - pad + ky as i64;
                    if oy < 0 || oy >= ho as i64 { continue; }
                    for kx in 0..kw {
                        let ox = ix as i64 * stride - pad + kx as i64;
                        if ox < 0 || ox >= wo as i64 { continue; }
                        for ci in 0..cin {
                            o[(oy as usize * wo + ox as usize) * cout + ch] +=
                                x[(iy * w + ix) * cin + ci]
                                * wt[((ch * kh + ky) * kw + kx) * cin + ci];
                        }
                    }
                }
            }
        }
        for i in 0..ho * wo { o[i * cout + ch] += b[ch]; }
    }
    o
}
fn read_i64_file(p: &str) -> Vec<i64> {
    let raw = __checked_bytes(p, 8);
    raw.chunks_exact(8).map(|c| i64::from_le_bytes([c[0],c[1],c[2],c[3],c[4],c[5],c[6],c[7]])).collect()
}
fn write_f32_file(p: &str, v: &[f32]) {
    let mut buf = Vec::with_capacity(v.len()*4);
    for x in v { buf.extend_from_slice(&x.to_le_bytes()); }
    std::fs::write(p, buf).expect("write output");
}
fn write_i64_file(p: &str, v: &[i64]) {
    let mut buf = Vec::with_capacity(v.len()*8);
    for x in v { buf.extend_from_slice(&x.to_le_bytes()); }
    std::fs::write(p, buf).expect("write output");
}
fn __expect_len(actual: usize, expected: usize, name: &str) {
    if actual != expected {
        eprintln!("input '{name}' has {actual} elements, expected {expected}; refusing");
        std::process::exit(2);
    }
}
"#;

// Explicit NEON matmul for the f32 acceptance mode. The shipped build is
// `-C opt-level=1` (the emitted single `main` pushes O2/O3 builds past 15 min)
// and LLVM does not vectorize the scalar helper there; 4x8 register tiling with
// row-parallel threads recovers ~9x per core and ~29x on 8 cores. FMA changes
// f32 rounding slightly, so this belongs to the declared `CONFIG accept f32`
// acceptance, not to the exact/T2 path.
//
// Deferred: the NEON kernels return with the Frame package, where they get a
// length gate and an aarch64 test. Emitting them here was the B3 finding.
const NEON_MATMUL_F32: &str = r#"
#[cfg(target_arch = "aarch64")]
unsafe fn matmul_f32_rows(a: &[f32], b: &[f32], o: &mut [f32], m: usize, k: usize, n: usize) {
    use std::arch::aarch64::*;
    // The caller's dims must match the slices before any raw-pointer load.
    assert_eq!(a.len(), m * k, "NEON matmul: A length");
    assert_eq!(b.len(), k * n, "NEON matmul: B length");
    assert_eq!(o.len(), m * n, "NEON matmul: O length");
    let mut i = 0;
    while i + 4 <= m {
        let mut j = 0;
        while j + 8 <= n {
            let mut c = [vdupq_n_f32(0.0); 8];
            for p in 0..k {
                let bp = b.as_ptr().add(p * n + j);
                let b0 = vld1q_f32(bp);
                let b1 = vld1q_f32(bp.add(4));
                let a0 = vdupq_n_f32(a[i * k + p]);
                let a1 = vdupq_n_f32(a[(i + 1) * k + p]);
                let a2 = vdupq_n_f32(a[(i + 2) * k + p]);
                let a3 = vdupq_n_f32(a[(i + 3) * k + p]);
                c[0] = vfmaq_f32(c[0], a0, b0);
                c[1] = vfmaq_f32(c[1], a0, b1);
                c[2] = vfmaq_f32(c[2], a1, b0);
                c[3] = vfmaq_f32(c[3], a1, b1);
                c[4] = vfmaq_f32(c[4], a2, b0);
                c[5] = vfmaq_f32(c[5], a2, b1);
                c[6] = vfmaq_f32(c[6], a3, b0);
                c[7] = vfmaq_f32(c[7], a3, b1);
            }
            for r in 0..4usize {
                vst1q_f32(o.as_mut_ptr().add((i + r) * n + j), c[2 * r]);
                vst1q_f32(o.as_mut_ptr().add((i + r) * n + j + 4), c[2 * r + 1]);
            }
            j += 8;
        }
        while j < n {
            for r in 0..4usize {
                let mut acc = 0.0f32;
                for p in 0..k {
                    acc += a[(i + r) * k + p] * b[p * n + j];
                }
                o[(i + r) * n + j] = acc;
            }
            j += 1;
        }
        i += 4;
    }
    while i < m {
        for j in 0..n {
            let mut acc = 0.0f32;
            for p in 0..k {
                acc += a[i * k + p] * b[p * n + j];
            }
            o[i * n + j] = acc;
        }
        i += 1;
    }
}

#[cfg(target_arch = "aarch64")]
fn matmul_f32_neon(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    if !NEON_ENABLED {
        return matmul_f32(a, b, m, k, n);
    }
    let mut o = vec![0f32; m * n];
    if m == 0 || k == 0 || n == 0 {
        return o;
    }
    let mac = (m as u128) * (k as u128) * (n as u128);
    let nt = jotnar_threads().min(m);
    if nt <= 1 || mac < (1 << 20) {
        unsafe { matmul_f32_rows(a, b, &mut o, m, k, n) };
        return o;
    }
    let rows = (m + nt - 1) / nt;
    std::thread::scope(|s| {
        for (ti, chunk) in o.chunks_mut(rows * n).enumerate() {
            let off = ti * rows * k;
            let len = chunk.len() / n;
            let (a, b) = (a, b);
            s.spawn(move || unsafe { matmul_f32_rows(&a[off..], b, chunk, len, k, n) });
        }
    });
    o
}

#[cfg(not(target_arch = "aarch64"))]
fn matmul_f32_neon(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    matmul_f32(a, b, m, k, n)
}
"#;

// NEON conv2d/softmax for the same f32 acceptance mode. 8 output channels per
// pass reuse each input vector 8x; softmax uses a vector exp (degree-6 Horner
// over 2^n scaling). Both are differential-tested against the scalar helpers
// in the frame profile's f32 acceptance lane.
//
// Deferred with the Frame target; see NEON_MATMUL_F32.
#[allow(dead_code)]
const NEON_CONV_F32: &str = r#"
#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn exp_neon(x: std::arch::aarch64::float32x4_t) -> std::arch::aarch64::float32x4_t {
    use std::arch::aarch64::*;
    let xc = vminq_f32(vmaxq_f32(x, vdupq_n_f32(-87.0)), vdupq_n_f32(88.0));
    let n = vcvtnq_s32_f32(vmulq_f32(xc, vdupq_n_f32(1.442_695_0f32)));
    let nf = vcvtq_f32_s32(n);
    let r = vsubq_f32(xc, vmulq_f32(nf, vdupq_n_f32(0.693_147_2f32)));
    let mut p = vdupq_n_f32(0.001_388_888_9f32);
    p = vfmaq_f32(vdupq_n_f32(0.008_333_333f32), p, r);
    p = vfmaq_f32(vdupq_n_f32(0.041_666_668f32), p, r);
    p = vfmaq_f32(vdupq_n_f32(0.166_666_67f32), p, r);
    p = vfmaq_f32(vdupq_n_f32(0.5f32), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f32), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f32), p, r);
    let scale = vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(n, vdupq_n_s32(127)), 23));
    vmulq_f32(p, scale)
}

#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
unsafe fn conv2d_rows_neon(x: &[f32], wt: &[f32], b: &[f32], h: usize, w: usize,
                           cin: usize, cout: usize, kh: usize, kw: usize,
                           ho: usize, wo: usize, stride: i64, pad: i64,
                           row0: usize, row1: usize, out: &mut [f32]) {
    use std::arch::aarch64::*;
    assert_eq!(x.len(), h * w * cin, "NEON conv: X length");
    assert_eq!(wt.len(), cout * kh * kw * cin, "NEON conv: W length");
    assert_eq!(b.len(), cout, "NEON conv: B length");
    assert_eq!(out.len(), (row1 - row0) * wo * cout, "NEON conv: out length");
    let wstride = kh * kw * cin;
    for oy in row0..row1 {
        for ox in 0..wo {
            let op = out.as_mut_ptr().add(((oy - row0) * wo + ox) * cout);
            let mut co = 0usize;
            while co + 8 <= cout {
                let mut a0 = vdupq_n_f32(0.0);
                let mut a1 = vdupq_n_f32(0.0);
                let mut a2 = vdupq_n_f32(0.0);
                let mut a3 = vdupq_n_f32(0.0);
                let mut a4 = vdupq_n_f32(0.0);
                let mut a5 = vdupq_n_f32(0.0);
                let mut a6 = vdupq_n_f32(0.0);
                let mut a7 = vdupq_n_f32(0.0);
                let mut t0 = 0.0f32;
                let mut t1 = 0.0f32;
                let mut t2 = 0.0f32;
                let mut t3 = 0.0f32;
                let mut t4 = 0.0f32;
                let mut t5 = 0.0f32;
                let mut t6 = 0.0f32;
                let mut t7 = 0.0f32;
                for ky in 0..kh {
                    let iy = oy as i64 * stride + ky as i64 - pad;
                    if iy < 0 || iy >= h as i64 { continue; }
                    let xrow = iy as usize * w;
                    for kx in 0..kw {
                        let ix = ox as i64 * stride + kx as i64 - pad;
                        if ix < 0 || ix >= w as i64 { continue; }
                        let xp = x.as_ptr().add((xrow + ix as usize) * cin);
                        let wp = wt.as_ptr().add(((co * kh + ky) * kw + kx) * cin);
                        let mut ci = 0usize;
                        while ci + 4 <= cin {
                            let xv = vld1q_f32(xp.add(ci));
                            a0 = vfmaq_f32(a0, xv, vld1q_f32(wp.add(ci)));
                            a1 = vfmaq_f32(a1, xv, vld1q_f32(wp.add(ci + wstride)));
                            a2 = vfmaq_f32(a2, xv, vld1q_f32(wp.add(ci + 2 * wstride)));
                            a3 = vfmaq_f32(a3, xv, vld1q_f32(wp.add(ci + 3 * wstride)));
                            a4 = vfmaq_f32(a4, xv, vld1q_f32(wp.add(ci + 4 * wstride)));
                            a5 = vfmaq_f32(a5, xv, vld1q_f32(wp.add(ci + 5 * wstride)));
                            a6 = vfmaq_f32(a6, xv, vld1q_f32(wp.add(ci + 6 * wstride)));
                            a7 = vfmaq_f32(a7, xv, vld1q_f32(wp.add(ci + 7 * wstride)));
                            ci += 4;
                        }
                        while ci < cin {
                            let xv = *xp.add(ci);
                            t0 += xv * *wp.add(ci);
                            t1 += xv * *wp.add(ci + wstride);
                            t2 += xv * *wp.add(ci + 2 * wstride);
                            t3 += xv * *wp.add(ci + 3 * wstride);
                            t4 += xv * *wp.add(ci + 4 * wstride);
                            t5 += xv * *wp.add(ci + 5 * wstride);
                            t6 += xv * *wp.add(ci + 6 * wstride);
                            t7 += xv * *wp.add(ci + 7 * wstride);
                            ci += 1;
                        }
                    }
                }
                *op.add(co) = b[co] + vaddvq_f32(a0) + t0;
                *op.add(co + 1) = b[co + 1] + vaddvq_f32(a1) + t1;
                *op.add(co + 2) = b[co + 2] + vaddvq_f32(a2) + t2;
                *op.add(co + 3) = b[co + 3] + vaddvq_f32(a3) + t3;
                *op.add(co + 4) = b[co + 4] + vaddvq_f32(a4) + t4;
                *op.add(co + 5) = b[co + 5] + vaddvq_f32(a5) + t5;
                *op.add(co + 6) = b[co + 6] + vaddvq_f32(a6) + t6;
                *op.add(co + 7) = b[co + 7] + vaddvq_f32(a7) + t7;
                co += 8;
            }
            while co < cout {
                let mut acc = b[co];
                for ky in 0..kh {
                    let iy = oy as i64 * stride + ky as i64 - pad;
                    if iy < 0 || iy >= h as i64 { continue; }
                    for kx in 0..kw {
                        let ix = ox as i64 * stride + kx as i64 - pad;
                        if ix < 0 || ix >= w as i64 { continue; }
                        for ci in 0..cin {
                            acc += x[(iy as usize * w + ix as usize) * cin + ci]
                                 * wt[((co * kh + ky) * kw + kx) * cin + ci];
                        }
                    }
                }
                *op.add(co) = acc;
                co += 1;
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
fn conv2d_hwc_neon(x: &[f32], wt: &[f32], b: &[f32], h: usize, w: usize, cin: usize,
                   cout: usize, kh: usize, kw: usize, ho: usize, wo: usize,
                   stride: i64, pad: i64) -> Vec<f32> {
    if !NEON_ENABLED {
        return conv2d_hwc_f32(x, wt, b, h, w, cin, cout, kh, kw, ho, wo, stride, pad);
    }
    let mut o = vec![0f32; ho * wo * cout];
    let nt = conv_threads(ho);
    let chunk = (ho + nt - 1) / nt;
    if nt <= 1 || chunk == 0 {
        unsafe {
            conv2d_rows_neon(x, wt, b, h, w, cin, cout, kh, kw, ho, wo,
                             stride, pad, 0, ho, &mut o);
        }
        return o;
    }
    std::thread::scope(|s| {
        for (ri, out_chunk) in o.chunks_mut(chunk * wo * cout).enumerate() {
            let row0 = ri * chunk;
            let row1 = (row0 + chunk).min(ho);
            s.spawn(move || unsafe {
                conv2d_rows_neon(x, wt, b, h, w, cin, cout, kh, kw, ho, wo,
                                 stride, pad, row0, row1, out_chunk);
            });
        }
    });
    o
}

#[cfg(not(target_arch = "aarch64"))]
#[allow(clippy::too_many_arguments)]
fn conv2d_hwc_neon(x: &[f32], wt: &[f32], b: &[f32], h: usize, w: usize, cin: usize,
                   cout: usize, kh: usize, kw: usize, ho: usize, wo: usize,
                   stride: i64, pad: i64) -> Vec<f32> {
    conv2d_hwc_f32(x, wt, b, h, w, cin, cout, kh, kw, ho, wo, stride, pad)
}

#[cfg(target_arch = "aarch64")]
fn softmax_rows_neon(x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    if !NEON_ENABLED {
        return softmax_rows_f32(x, rows, cols);
    }
    assert_eq!(x.len(), rows * cols, "NEON softmax: length");
    use std::arch::aarch64::*;
    let mut o = vec![0f32; x.len()];
    for r in 0..rows {
        let row = &x[r * cols..(r + 1) * cols];
        let orow = &mut o[r * cols..(r + 1) * cols];
        let mut i = 0usize;
        let mut mx = f32::NEG_INFINITY;
        unsafe {
            let mut vm = vdupq_n_f32(f32::NEG_INFINITY);
            while i + 4 <= cols {
                vm = vmaxq_f32(vm, vld1q_f32(row.as_ptr().add(i)));
                i += 4;
            }
            mx = mx.max(vmaxvq_f32(vm));
        }
        while i < cols { mx = mx.max(row[i]); i += 1; }
        let vmx = unsafe { vdupq_n_f32(mx) };
        let mut j = 0usize;
        let mut sum;
        unsafe {
            let mut vs = vdupq_n_f32(0.0);
            while j + 4 <= cols {
                let e = exp_neon(vsubq_f32(vld1q_f32(row.as_ptr().add(j)), vmx));
                vst1q_f32(orow.as_mut_ptr().add(j), e);
                vs = vaddq_f32(vs, e);
                j += 4;
            }
            sum = vaddvq_f32(vs);
        }
        while j < cols {
            let e = (row[j] - mx).exp();
            orow[j] = e;
            sum += e;
            j += 1;
        }
        if sum == 0.0 { continue; }
        let inv = 1.0f32 / sum;
        let vinv = unsafe { vdupq_n_f32(inv) };
        let mut k = 0usize;
        unsafe {
            while k + 4 <= cols {
                let v = vmulq_f32(vld1q_f32(orow.as_ptr().add(k)), vinv);
                vst1q_f32(orow.as_mut_ptr().add(k), v);
                k += 4;
            }
        }
        while k < cols { orow[k] *= inv; k += 1; }
    }
    o
}

#[cfg(not(target_arch = "aarch64"))]
fn softmax_rows_neon(x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    softmax_rows_f32(x, rows, cols)
}
#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn gelu_neon(x: std::arch::aarch64::float32x4_t) -> std::arch::aarch64::float32x4_t {
    use std::arch::aarch64::*;
    let xs = vmulq_f32(x, vdupq_n_f32(0.707_106_77f32));
    let neg = vcltq_f32(xs, vdupq_n_f32(0.0));
    let sign = vbslq_f32(neg, vdupq_n_f32(-1.0), vdupq_n_f32(1.0));
    let ax = vabsq_f32(xs);
    let one = vdupq_n_f32(1.0);
    let t = vdivq_f32(one, vfmaq_f32(one, vdupq_n_f32(0.327_591_1f32), ax));
    let mut p = vdupq_n_f32(1.061_405_4f32);
    p = vfmaq_f32(vdupq_n_f32(-1.453_152f32), p, t);
    p = vfmaq_f32(vdupq_n_f32(1.421_413_7f32), p, t);
    p = vfmaq_f32(vdupq_n_f32(-0.284_496_74f32), p, t);
    p = vfmaq_f32(vdupq_n_f32(0.254_829_6f32), p, t);
    let y = vsubq_f32(one, vmulq_f32(vmulq_f32(p, t), exp_neon(vnegq_f32(vmulq_f32(ax, ax)))));
    let erf = vmulq_f32(sign, y);
    vmulq_f32(vmulq_f32(vdupq_n_f32(0.5f32), x), vaddq_f32(one, erf))
}

#[cfg(target_arch = "aarch64")]
fn gelu_rows_neon(x: &[f32]) -> Vec<f32> {
    if !NEON_ENABLED {
        return gelu_rows_f32(x);
    }
    use std::arch::aarch64::*;
    let mut o = vec![0f32; x.len()];
    let mut i = 0usize;
    unsafe {
        while i + 4 <= x.len() {
            vst1q_f32(o.as_mut_ptr().add(i), gelu_neon(vld1q_f32(x.as_ptr().add(i))));
            i += 4;
        }
    }
    while i < x.len() { o[i] = gelu(x[i]); i += 1; }
    o
}

#[cfg(not(target_arch = "aarch64"))]
fn gelu_rows_neon(x: &[f32]) -> Vec<f32> {
    gelu_rows_f32(x)
}

// Deconv with k == stride and pad 0: exactly one tap per output pixel, so the
// scatter becomes a gather and reuses the conv dot-product shape.
#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
fn deconv2d_hwc_neon(x: &[f32], wt: &[f32], b: &[f32], h: usize, w: usize,
                     cin: usize, cout: usize, kh: usize, kw: usize,
                     ho: usize, wo: usize, stride: i64) -> Vec<f32> {
    if !NEON_ENABLED {
        return deconv2d_hwc_f32(x, wt, b, h, w, cin, cout, kh, kw, ho, wo, stride, 0);
    }
    use std::arch::aarch64::*;
    assert_eq!(x.len(), h * w * cin, "NEON deconv: X length");
    assert_eq!(wt.len(), cout * kh * kw * cin, "NEON deconv: W length");
    assert_eq!(b.len(), cout, "NEON deconv: B length");
    let mut o = vec![0f32; ho * wo * cout];
    let wstride = kh * kw * cin;
    unsafe {
        for oy in 0..ho {
            let iy = oy as i64 / stride;
            let ky = (oy as i64 - iy * stride) as usize;
            if iy < 0 || iy >= h as i64 { continue; }
            for ox in 0..wo {
                let ix = ox as i64 / stride;
                let kx = (ox as i64 - ix * stride) as usize;
                if ix < 0 || ix >= w as i64 { continue; }
                let op = o.as_mut_ptr().add((oy * wo + ox) * cout);
                let xp = x.as_ptr().add((iy as usize * w + ix as usize) * cin);
                let mut ch = 0usize;
                while ch + 8 <= cout {
                    let mut a0 = vdupq_n_f32(0.0);
                    let mut a1 = vdupq_n_f32(0.0);
                    let mut a2 = vdupq_n_f32(0.0);
                    let mut a3 = vdupq_n_f32(0.0);
                    let mut a4 = vdupq_n_f32(0.0);
                    let mut a5 = vdupq_n_f32(0.0);
                    let mut a6 = vdupq_n_f32(0.0);
                    let mut a7 = vdupq_n_f32(0.0);
                    let mut t0 = 0.0f32;
                    let mut t1 = 0.0f32;
                    let mut t2 = 0.0f32;
                    let mut t3 = 0.0f32;
                    let mut t4 = 0.0f32;
                    let mut t5 = 0.0f32;
                    let mut t6 = 0.0f32;
                    let mut t7 = 0.0f32;
                    let wp = wt.as_ptr().add(((ch * kh + ky) * kw + kx) * cin);
                    let mut ci = 0usize;
                    while ci + 4 <= cin {
                        let xv = vld1q_f32(xp.add(ci));
                        a0 = vfmaq_f32(a0, xv, vld1q_f32(wp.add(ci)));
                        a1 = vfmaq_f32(a1, xv, vld1q_f32(wp.add(ci + wstride)));
                        a2 = vfmaq_f32(a2, xv, vld1q_f32(wp.add(ci + 2 * wstride)));
                        a3 = vfmaq_f32(a3, xv, vld1q_f32(wp.add(ci + 3 * wstride)));
                        a4 = vfmaq_f32(a4, xv, vld1q_f32(wp.add(ci + 4 * wstride)));
                        a5 = vfmaq_f32(a5, xv, vld1q_f32(wp.add(ci + 5 * wstride)));
                        a6 = vfmaq_f32(a6, xv, vld1q_f32(wp.add(ci + 6 * wstride)));
                        a7 = vfmaq_f32(a7, xv, vld1q_f32(wp.add(ci + 7 * wstride)));
                        ci += 4;
                    }
                    while ci < cin {
                        let xv = *xp.add(ci);
                        t0 += xv * *wp.add(ci);
                        t1 += xv * *wp.add(ci + wstride);
                        t2 += xv * *wp.add(ci + 2 * wstride);
                        t3 += xv * *wp.add(ci + 3 * wstride);
                        t4 += xv * *wp.add(ci + 4 * wstride);
                        t5 += xv * *wp.add(ci + 5 * wstride);
                        t6 += xv * *wp.add(ci + 6 * wstride);
                        t7 += xv * *wp.add(ci + 7 * wstride);
                        ci += 1;
                    }
                    *op.add(ch) = b[ch] + vaddvq_f32(a0) + t0;
                    *op.add(ch + 1) = b[ch + 1] + vaddvq_f32(a1) + t1;
                    *op.add(ch + 2) = b[ch + 2] + vaddvq_f32(a2) + t2;
                    *op.add(ch + 3) = b[ch + 3] + vaddvq_f32(a3) + t3;
                    *op.add(ch + 4) = b[ch + 4] + vaddvq_f32(a4) + t4;
                    *op.add(ch + 5) = b[ch + 5] + vaddvq_f32(a5) + t5;
                    *op.add(ch + 6) = b[ch + 6] + vaddvq_f32(a6) + t6;
                    *op.add(ch + 7) = b[ch + 7] + vaddvq_f32(a7) + t7;
                    ch += 8;
                }
                while ch < cout {
                    let mut acc = b[ch];
                    for ci in 0..cin {
                        acc += x[((iy as usize) * w + (ix as usize)) * cin + ci]
                            * wt[((ch * kh + ky) * kw + kx) * cin + ci];
                    }
                    *op.add(ch) = acc;
                    ch += 1;
                }
            }
        }
    }
    o
}

#[cfg(not(target_arch = "aarch64"))]
#[allow(clippy::too_many_arguments)]
fn deconv2d_hwc_neon(x: &[f32], wt: &[f32], b: &[f32], h: usize, w: usize,
                     cin: usize, cout: usize, kh: usize, kw: usize,
                     ho: usize, wo: usize, stride: i64) -> Vec<f32> {
    deconv2d_hwc_f32(x, wt, b, h, w, cin, cout, kh, kw, ho, wo, stride, 0)
}
"#;

fn scalar_or_index(kind: &str, name: &str, idx: &str) -> Result<String> {
    if is_literal(name) {
        if kind == "I" {
            Ok(format!("{name}i64"))
        } else {
            Ok(name.to_string())
        }
    } else {
        // stream handled by caller via indexed expression; this helper is
        // only for the right operand position (kept for clarity).
        Ok(format!("{name}[{idx}]"))
    }
}

fn pattern_rust(
    mn: &str,
    outs: &[String],
    args: &[String],
    streams: &HashMap<String, StreamInfo>,
    config: &Config,
) -> Result<String> {
    let o = outs[0].as_str();
    let get = |n: &str| {
        streams
            .get(n)
            .ok_or_else(|| Error::asm(format!("Rust backend: unknown stream '{n}'")))
    };
    let elems = |n: &str| -> Result<usize> {
        get(n)?
            .elems()
            .ok_or_else(|| Error::unimplemented(format!("Rust backend: dynamic shape in {n}")))
    };
    match mn {
        "ADD" | "SUB" | "MUL" | "DIV" => {
            let (a, b) = (args[0].as_str(), args[1].as_str());
            let n = if is_literal(a) { elems(b)? } else { elems(a)? };
            let aexpr = if is_literal(a) {
                a.to_string()
            } else {
                format!("{a}[i]")
            };
            let op = match mn {
                "ADD" => "+",
                "SUB" => "-",
                "MUL" => "*",
                _ => "/",
            };
            let bexpr = scalar_or_index("F", b, "i")?;
            Ok(format!(
                "for i in 0..{n} {{ {o}[i] = {aexpr} {op} {bexpr}; }}"
            ))
        }
        "IADD" | "ISUB" | "IMUL" | "IDIV" => {
            let (a, b) = (args[0].as_str(), args[1].as_str());
            let n = if is_literal(a) { elems(b)? } else { elems(a)? };
            let aexpr = if is_literal(a) {
                format!("{a}i64")
            } else {
                format!("{a}[i]")
            };
            let bexpr = scalar_or_index("I", b, "i")?;
            if mn == "IDIV" {
                return Ok(format!(
                    "for i in 0..{n} {{ let bv = {bexpr}; if bv == 0 || ({aexpr} == i64::MIN && bv == -1) {{ std::process::exit(30); }} {o}[i] = {aexpr} / bv; }}"
                ));
            }
            let op = match mn {
                "IADD" => "+",
                "ISUB" => "-",
                _ => "*",
            };
            Ok(format!(
                "for i in 0..{n} {{ {o}[i] = {aexpr} {op} {bexpr}; }}"
            ))
        }
        "MATMUL" | "BATCH_MATMUL" => {
            let (a, b) = (args[0].as_str(), args[1].as_str());
            let ash = get(a)?.shape.clone();
            let bsh = get(b)?.shape.clone();
            if ash.len() == 2 {
                let (m, k, n) = match (ash[0], ash[1], bsh[1]) {
                    (Some(m), Some(k), Some(n)) => (m, k, n),
                    _ => return Err(Error::unimplemented("Rust backend: dynamic dim in MATMUL")),
                };
                let mm = if config.get("accept") == Some("f32") {
                    "matmul_f32_neon"
                } else {
                    "matmul"
                };
                Ok(format!("{o} = {mm}(&{a}, &{b}, {m}, {k}, {n});"))
            } else {
                Err(Error::unimplemented(
                    "Rust backend BATCH_MATMUL (3D) not yet",
                ))
            }
        }
        "MATMUL_BIAS" => {
            let (a, b, bias) = (args[0].as_str(), args[1].as_str(), args[2].as_str());
            let ash = get(a)?.shape.clone();
            let bsh = get(b)?.shape.clone();
            let (Some(m), Some(k), Some(n)) = (
                ash.first().copied().flatten(),
                ash.get(1).copied().flatten(),
                bsh.get(1).copied().flatten(),
            ) else {
                return Err(Error::unimplemented(
                    "Rust backend: dynamic dim in MATMUL_BIAS",
                ));
            };
            Ok(format!("{o} = matmul(&{a}, &{b}, {m}, {k}, {n}); for i in 0..{m} {{ for j in 0..{n} {{ {o}[i * {n} + j] += {bias}[j]; }} }}"))
        }
        "RELU" => {
            let a = args[0].as_str();
            let n = elems(a)?;
            Ok(format!(
                "for i in 0..{n} {{ {o}[i] = if {a}[i] > 0.0 {{ {a}[i] }} else {{ 0.0 }}; }}"
            ))
        }
        "GELU" => {
            let a = args[0].as_str();
            let n = elems(a)?;
            if config.get("accept") == Some("f32") {
                Ok(format!("{o} = gelu_rows_neon(&{a});"))
            } else {
                Ok(format!("for i in 0..{n} {{ {o}[i] = gelu({a}[i]); }}"))
            }
        }
        "SIGMOID" => {
            let a = args[0].as_str();
            let n = elems(a)?;
            Ok(format!("for i in 0..{n} {{ {o}[i] = sigmoid({a}[i]); }}"))
        }
        "SILU" => {
            let a = args[0].as_str();
            let n = elems(a)?;
            Ok(format!("for i in 0..{n} {{ {o}[i] = silu({a}[i]); }}"))
        }
        "SOFTMAX" | "SOFTMAX_WIDE" => {
            let a = args[0].as_str();
            let sh = get(a)?.shape.clone();
            if sh.len() != 2 {
                return Err(Error::unimplemented("Rust SOFTMAX needs 2D"));
            }
            let (rows, cols) = match (sh[0], sh[1]) {
                (Some(r), Some(c)) => (r, c),
                _ => return Err(Error::unimplemented("Rust backend: dynamic dim in SOFTMAX")),
            };
            let sm = if config.get("accept") == Some("f32") {
                "softmax_rows_neon"
            } else {
                "softmax_rows"
            };
            Ok(format!("{o} = {sm}(&{a}, {rows}, {cols});"))
        }
        "LAYERNORM" => {
            // LAYERNORM(x, w, b) — check C pattern arg order.
            let (x, w, b) = (args[0].as_str(), args[1].as_str(), args[2].as_str());
            let sh = get(x)?.shape.clone();
            if sh.len() != 2 {
                return Err(Error::unimplemented("Rust LAYERNORM needs 2D"));
            }
            let (rows, cols) = match (sh[0], sh[1]) {
                (Some(r), Some(c)) => (r, c),
                _ => {
                    return Err(Error::unimplemented(
                        "Rust backend: dynamic dim in LAYERNORM",
                    ))
                }
            };
            let eps = config
                .get_f64("eps_ln")
                .ok_or_else(|| Error::asm("Rust LAYERNORM needs CONFIG eps_ln"))?;
            Ok(format!(
                "{o} = layernorm_rows(&{x}, &{w}, &{b}, {rows}, {cols}, {eps:?});"
            ))
        }
        "DECONV2D" => {
            let (x, wt, b) = (args[0].as_str(), args[1].as_str(), args[2].as_str());
            let xsh = get(x)?.shape.clone();
            let wsh = get(wt)?.shape.clone();
            if xsh.len() != 3 || wsh.len() != 4 {
                return Err(Error::unimplemented("Rust DECONV2D needs HWC + 4D weight"));
            }
            let (Some(h), Some(ww), Some(cin)) = (xsh[0], xsh[1], xsh[2]) else {
                return Err(Error::unimplemented(
                    "Rust backend: dynamic dim in DECONV2D input",
                ));
            };
            let (Some(cout), Some(kh), Some(kw)) = (wsh[0], wsh[1], wsh[2]) else {
                return Err(Error::unimplemented(
                    "Rust backend: dynamic dim in DECONV2D weight",
                ));
            };
            let stride: i64 = args[3]
                .parse()
                .map_err(|_| Error::asm("Rust DECONV2D: bad stride literal"))?;
            let pad: i64 = args[4]
                .parse()
                .map_err(|_| Error::asm("Rust DECONV2D: bad pad literal"))?;
            let ho = ((h as i64 - 1) * stride - 2 * pad + kh as i64) as usize;
            let wo = ((ww as i64 - 1) * stride - 2 * pad + kw as i64) as usize;
            // The gather NEON form covers exactly k == stride with pad 0 (one
            // tap per output pixel, which is what the DPT reassemble uses).
            if config.get("accept") == Some("f32")
                && kh as i64 == stride
                && kw as i64 == stride
                && pad == 0
            {
                Ok(format!(
                    "{o} = deconv2d_hwc_neon(&{x}, &{wt}, &{b}, {h}, {ww}, {cin}, {cout}, {kh}, {kw}, {ho}, {wo}, {stride});"
                ))
            } else {
                Ok(format!(
                    "{o} = deconv2d_hwc(&{x}, &{wt}, &{b}, {h}, {ww}, {cin}, {cout}, {kh}, {kw}, {ho}, {wo}, {stride}, {pad});"
                ))
            }
        }
        "CONV2D" => {
            let (x, wt, b) = (args[0].as_str(), args[1].as_str(), args[2].as_str());
            let xsh = get(x)?.shape.clone();
            let wsh = get(wt)?.shape.clone();
            if xsh.len() != 3 || wsh.len() != 4 {
                return Err(Error::unimplemented("Rust CONV2D needs HWC + 4D weight"));
            }
            let (Some(h), Some(ww), Some(cin)) = (xsh[0], xsh[1], xsh[2]) else {
                return Err(Error::unimplemented(
                    "Rust backend: dynamic dim in CONV2D input",
                ));
            };
            let (Some(cout), Some(kh), Some(kw)) = (wsh[0], wsh[1], wsh[2]) else {
                return Err(Error::unimplemented(
                    "Rust backend: dynamic dim in CONV2D weight",
                ));
            };
            let stride: i64 = args[3]
                .parse()
                .map_err(|_| Error::asm("Rust CONV2D: bad stride literal"))?;
            let pad: i64 = args[4]
                .parse()
                .map_err(|_| Error::asm("Rust CONV2D: bad pad literal"))?;
            let ho = ((h as i64 + 2 * pad - kh as i64) / stride + 1) as usize;
            let wo = ((ww as i64 + 2 * pad - kw as i64) / stride + 1) as usize;
            let conv = if config.get("accept") == Some("f32") {
                "conv2d_hwc_neon"
            } else {
                "conv2d_hwc"
            };
            Ok(format!(
                "{o} = {conv}(&{x}, &{wt}, &{b}, {h}, {ww}, {cin}, {cout}, {kh}, {kw}, {ho}, {wo}, {stride}, {pad});"
            ))
        }
        "RESIZE2D" => {
            let x = args[0].as_str();
            let sh = get(x)?.shape.clone();
            if sh.len() != 3 {
                return Err(Error::unimplemented("Rust RESIZE2D needs HWC"));
            }
            let (Some(h), Some(w), Some(c)) = (sh[0], sh[1], sh[2]) else {
                return Err(Error::unimplemented(
                    "Rust backend: dynamic dim in RESIZE2D",
                ));
            };
            let ho: usize = args[1]
                .parse()
                .map_err(|_| Error::asm("Rust RESIZE2D: bad ho literal"))?;
            let wo: usize = args[2]
                .parse()
                .map_err(|_| Error::asm("Rust RESIZE2D: bad wo literal"))?;
            let align: i64 = args[3]
                .parse()
                .map_err(|_| Error::asm("Rust RESIZE2D: bad align literal"))?;
            Ok(format!(
                "{o} = resize2d_hwc(&{x}, {h}, {w}, {c}, {ho}, {wo}, {});",
                align != 0
            ))
        }
        "CONV" => {
            // C parity: same-size, single-channel, edge-replicate,
            // odd kernel. `infer_shapes` has already validated the
            // geometry, so unwrap the static dims here.
            let (x, k) = (args[0].as_str(), args[1].as_str());
            let xsh = get(x)?.shape.clone();
            let ksh = get(k)?.shape.clone();
            let (Some(h), Some(w)) = (xsh[0], xsh[1]) else {
                return Err(Error::unimplemented(
                    "Rust backend: dynamic dim in CONV input",
                ));
            };
            let (Some(kh), Some(kw)) = (ksh[0], ksh[1]) else {
                return Err(Error::unimplemented(
                    "Rust backend: dynamic dim in CONV kernel",
                ));
            };
            let (rh, rw) = (kh / 2, kw / 2);
            Ok(format!(
                "for oy in 0..{h} {{\n\
                 \x20 for ox in 0..{w} {{\n\
                 \x20   let mut acc = 0.0;\n\
                 \x20   for ky in 0..{kh} {{\n\
                 \x20     let iy0 = oy as i64 + ky as i64 - {rh};\n\
                 \x20     let iy = if iy0 < 0 {{ 0usize }} else if iy0 >= {h} as i64 {{ {} }} else {{ iy0 as usize }};\n\
                 \x20     for kx in 0..{kw} {{\n\
                 \x20       let ix0 = ox as i64 + kx as i64 - {rw};\n\
                 \x20       let ix = if ix0 < 0 {{ 0usize }} else if ix0 >= {w} as i64 {{ {} }} else {{ ix0 as usize }};\n\
                 \x20       acc += {x}[iy * {w} + ix] * {k}[ky * {kw} + kx];\n\
                 \x20     }}\n\
                 \x20   }}\n\
                 \x20   {o}[oy * {w} + ox] = acc;\n\
                 \x20 }}\n\
                 }}",
                h - 1,
                w - 1,
            ))
        }
        "DECONV" => Err(Error::unimplemented(
            "Rust backend DECONV not yet (next slice)",
        )),
        "INTERP" => Err(Error::unimplemented(
            "Rust backend INTERP not yet (next slice)",
        )),
        "GATHER" => Err(Error::unimplemented(
            "Rust backend GATHER not yet (next slice)",
        )),
        "SLICE" => {
            // v0.2 contract: 2D axis 0/1 with baked bounds, F/I (T is
            // refused by the backend contract).
            let x = args[0].as_str();
            let sh = get(x)?.shape.clone();
            if sh.len() != 2 {
                return Err(Error::unimplemented("Rust SLICE needs 2D"));
            }
            let (Some(h), Some(w)) = (sh[0], sh[1]) else {
                return Err(Error::unimplemented("Rust backend: dynamic dim in SLICE"));
            };
            let ax: usize = args[1]
                .parse()
                .map_err(|_| Error::asm("Rust SLICE: bad axis literal"))?;
            let lo: usize = args[2]
                .parse()
                .map_err(|_| Error::asm("Rust SLICE: bad lo literal"))?;
            let hi: usize = args[3]
                .parse()
                .map_err(|_| Error::asm("Rust SLICE: bad hi literal"))?;
            if ax > 1 || lo > hi || hi > if ax == 0 { h } else { w } {
                return Err(Error::asm("Rust SLICE: bad bounds"));
            }
            let (outer, inner) = if ax == 0 { (hi - lo, w) } else { (h, hi - lo) };
            let src = if ax == 0 {
                format!("{x}[(r + {lo}) * {w} + c]")
            } else {
                format!("{x}[r * {w} + (c + {lo})]")
            };
            Ok(format!(
                "for r in 0..{outer} {{ for c in 0..{inner} {{ {o}[r * {inner} + c] = {src}; }} }}"
            ))
        }
        "TRANSPOSE" => {
            let x = args[0].as_str();
            let sh = get(x)?.shape.clone();
            if sh.len() != 2 {
                return Err(Error::unimplemented("Rust TRANSPOSE needs 2D"));
            }
            let (Some(r), Some(c)) = (sh[0], sh[1]) else {
                return Err(Error::unimplemented(
                    "Rust backend: dynamic dim in TRANSPOSE",
                ));
            };
            Ok(format!(
                "for t_i in 0..{r} {{ for t_j in 0..{c} {{ {o}[t_j * {r} + t_i] = {x}[t_i * {c} + t_j]; }} }}"
            ))
        }
        "CONCAT" => {
            // 2D axis-1 and 3D HWC axis-2 concat.
            let (a, b) = (args[0].as_str(), args[1].as_str());
            let ash = get(a)?.shape.clone();
            let bsh = get(b)?.shape.clone();
            let axis = args[2]
                .parse::<i64>()
                .map_err(|_| Error::unimplemented("Rust backend: CONCAT axis"))?;
            if ash.len() == 2 && bsh.len() == 2 && axis == 0 {
                let (Some(ra), Some(wa), Some(rb), Some(wb)) = (ash[0], ash[1], bsh[0], bsh[1])
                else {
                    return Err(Error::unimplemented("Rust backend: dynamic dim in CONCAT"));
                };
                if wa != wb {
                    return Err(Error::unimplemented(format!(
                        "Rust backend: axis-0 CONCAT({a},{b}) needs equal widths: {ash:?} vs {bsh:?}"
                    )));
                }
                Ok(format!(
                    "for n_i in 0..{ra} {{ {o}[n_i * {wa}..(n_i + 1) * {wa}].copy_from_slice(&{a}[n_i * {wa}..(n_i + 1) * {wa}]); }}\n\
                     for n_i in 0..{rb} {{ {o}[({ra} + n_i) * {wa}..({ra} + n_i + 1) * {wa}].copy_from_slice(&{b}[n_i * {wa}..(n_i + 1) * {wa}]); }}"
                ))
            } else if ash.len() == 2 && bsh.len() == 2 && axis == 1 {
                let (Some(rows), Some(da), Some(db)) = (ash[0], ash[1], bsh[1]) else {
                    return Err(Error::unimplemented("Rust backend: dynamic dim in CONCAT"));
                };
                Ok(format!(
                    "for n_i in 0..{rows} {{\n\
                     \x20 for n_j in 0..{da} {{ {o}[n_i * {} + n_j] = {a}[n_i * {da} + n_j]; }}\n\
                     \x20 for n_j in 0..{db} {{ {o}[n_i * {} + {da} + n_j] = {b}[n_i * {db} + n_j]; }}\n\
                     }}",
                    da + db,
                    da + db,
                ))
            } else if ash.len() == 3 && bsh.len() == 3 && axis == 2 {
                let (Some(h), Some(w), Some(ca), Some(cb)) = (ash[0], ash[1], ash[2], bsh[2])
                else {
                    return Err(Error::unimplemented("Rust backend: dynamic dim in CONCAT"));
                };
                let co = ca + cb;
                Ok(format!(
                    "for n_y in 0..{h} {{ for n_x in 0..{w} {{\n\
                     \x20 for n_c in 0..{ca} {{ {o}[(n_y * {w} + n_x) * {co} + n_c] = \
                     {a}[(n_y * {w} + n_x) * {ca} + n_c]; }}\n\
                     \x20 for n_c in 0..{cb} {{ {o}[(n_y * {w} + n_x) * {co} + {ca} + n_c] = \
                     {b}[(n_y * {w} + n_x) * {cb} + n_c]; }}\n\
                     }}}}"
                ))
            } else {
                Err(Error::unimplemented(
                    "Rust backend: CONCAT needs 2D axis0/axis1 or 3D HWC axis2",
                ))
            }
        }
        "RESHAPE2" | "RESHAPE3" => {
            let a = args[0].as_str();
            let n = elems(a)?;
            Ok(format!("{o} = {a}[..{n}].to_vec();"))
        }
        "ADD_BWD" => {
            let d = args[0].as_str();
            let (o0, o1) = (outs[0].as_str(), outs[1].as_str());
            Ok(format!("{o0} = {d}.clone(); {o1} = {d}.clone();"))
        }
        "SUB_BWD" => {
            let d = args[0].as_str();
            let (o0, o1) = (outs[0].as_str(), outs[1].as_str());
            Ok(format!(
                "{o0} = {d}.clone(); {o1} = {d}.iter().map(|&x| -x).collect();"
            ))
        }
        "MUL_BWD" => {
            let (a, b, d) = (args[0].as_str(), args[1].as_str(), args[2].as_str());
            let (o0, o1) = (outs[0].as_str(), outs[1].as_str());
            Ok(format!(
                "let (da, db) = mul_bwd(&{a}, &{b}, &{d}); {o0} = da; {o1} = db;"
            ))
        }
        "GELU_BWD" => {
            let (x, d) = (args[0].as_str(), args[1].as_str());
            Ok(format!("{o} = gelu_grad(&{x}, &{d});"))
        }
        "SILU_BWD" => {
            let (x, d) = (args[0].as_str(), args[1].as_str());
            Ok(format!("{o} = silu_bwd(&{x}, &{d});"))
        }
        "RELU_BWD" => {
            let (x, d) = (args[0].as_str(), args[1].as_str());
            Ok(format!("{o} = relu_bwd(&{x}, &{d});"))
        }
        "MATMUL_BWD" => {
            let (a, b, d) = (args[0].as_str(), args[1].as_str(), args[2].as_str());
            let ash = get(a)?.shape.clone();
            let bsh = get(b)?.shape.clone();
            let (Some(m), Some(k), Some(n)) = (
                ash.first().copied().flatten(),
                ash.get(1).copied().flatten(),
                bsh.get(1).copied().flatten(),
            ) else {
                return Err(Error::unimplemented(
                    "Rust backend: dynamic dim in MATMUL_BWD",
                ));
            };
            let (o0, o1) = (outs[0].as_str(), outs[1].as_str());
            Ok(format!(
                "let (da, db) = mm_bwd(&{a}, &{b}, &{d}, {m}, {k}, {n}); {o0} = da; {o1} = db;"
            ))
        }
        "MATMUL_BIAS_BWD" => {
            let (a, b, bias, d) = (
                args[0].as_str(),
                args[1].as_str(),
                args[2].as_str(),
                args[3].as_str(),
            );
            let ash = get(a)?.shape.clone();
            let bsh = get(b)?.shape.clone();
            let (Some(m), Some(k), Some(n)) = (
                ash.first().copied().flatten(),
                ash.get(1).copied().flatten(),
                bsh.get(1).copied().flatten(),
            ) else {
                return Err(Error::unimplemented(
                    "Rust backend: dynamic dim in MATMUL_BIAS_BWD",
                ));
            };
            let (o0, o1, o2) = (outs[0].as_str(), outs[1].as_str(), outs[2].as_str());
            let _ = bias;
            Ok(format!("let (da, db, dbi) = mmb_bwd(&{a}, &{b}, &{d}, {m}, {k}, {n}); {o0} = da; {o1} = db; {o2} = dbi;"))
        }
        "LAYERNORM_BWD" => {
            let (x, w, d) = (args[0].as_str(), args[1].as_str(), args[2].as_str());
            let sh = get(x)?.shape.clone();
            let (Some(rows), Some(cols)) =
                (sh.first().copied().flatten(), sh.get(1).copied().flatten())
            else {
                return Err(Error::unimplemented(
                    "Rust backend: dynamic dim in LAYERNORM_BWD",
                ));
            };
            let eps = config
                .get_f64("eps_ln")
                .ok_or_else(|| Error::asm("Rust LAYERNORM_BWD needs CONFIG eps_ln"))?;
            let (o0, o1, o2) = (outs[0].as_str(), outs[1].as_str(), outs[2].as_str());
            Ok(format!("let (dx, dw, db) = ln_bwd(&{x}, &{w}, &{d}, {rows}, {cols}, {eps:?}); {o0} = dx; {o1} = dw; {o2} = db;"))
        }
        "SOFTMAX_BWD" => {
            let (y, d) = (args[0].as_str(), args[1].as_str());
            let sh = get(y)?.shape.clone();
            let (Some(rows), Some(cols)) =
                (sh.first().copied().flatten(), sh.get(1).copied().flatten())
            else {
                return Err(Error::unimplemented(
                    "Rust backend: dynamic dim in SOFTMAX_BWD",
                ));
            };
            Ok(format!("{o} = sm_bwd(&{y}, &{d}, {rows}, {cols});"))
        }
        "TRANSPOSE_BWD" => {
            let d = args[0].as_str();
            let sh = get(d)?.shape.clone();
            let (Some(r), Some(c)) = (sh.first().copied().flatten(), sh.get(1).copied().flatten())
            else {
                return Err(Error::unimplemented(
                    "Rust backend: dynamic dim in TRANSPOSE_BWD",
                ));
            };
            Ok(format!("{o} = transpose2(&{d}, {r}, {c});"))
        }
        "CONCAT_BWD" => {
            let (a, b, d) = (args[0].as_str(), args[1].as_str(), args[2].as_str());
            let axis: usize = args[3]
                .parse()
                .map_err(|_| Error::unimplemented("Rust backend: CONCAT_BWD axis"))?;
            let ash: Vec<usize> = get(a)?
                .shape
                .iter()
                .map(|d| {
                    d.ok_or_else(|| Error::unimplemented("Rust backend: dynamic dim in CONCAT_BWD"))
                })
                .collect::<Result<_>>()?;
            let bsh: Vec<usize> = get(b)?
                .shape
                .iter()
                .map(|d| {
                    d.ok_or_else(|| Error::unimplemented("Rust backend: dynamic dim in CONCAT_BWD"))
                })
                .collect::<Result<_>>()?;
            let (outer, la, lb) = crate::ops::concat_plan(&ash, &bsh, axis)
                .map_err(|e| Error::unimplemented(format!("Rust backend: CONCAT_BWD: {e}")))?;
            let (o0, o1) = (outs[0].as_str(), outs[1].as_str());
            Ok(format!("let (da, db) = cat_bwd(&{d}, {outer}, {la}, {outer}, {lb}, 1); {o0} = da; {o1} = db;"))
        }
        "SLICE_BWD" => {
            let (x, d) = (args[0].as_str(), args[1].as_str());
            let axis: i64 = args[2]
                .parse()
                .map_err(|_| Error::unimplemented("Rust backend: SLICE_BWD axis"))?;
            let start: i64 = args[3]
                .parse()
                .map_err(|_| Error::unimplemented("Rust backend: SLICE_BWD start"))?;
            let end: i64 = args[4]
                .parse()
                .map_err(|_| Error::unimplemented("Rust backend: SLICE_BWD end"))?;
            let sh = get(x)?.shape.clone();
            let (ra, ca) = if sh.len() == 1 {
                (Some(1), sh[0])
            } else {
                (sh[0], sh[1])
            };
            let (Some(ra), Some(ca)) = (ra, ca) else {
                return Err(Error::unimplemented(
                    "Rust backend: dynamic dim in SLICE_BWD",
                ));
            };
            Ok(format!(
                "{o} = slice_bwd(&{d}, {axis}, {start}, {end}, {ra}, {ca});"
            ))
        }
        "RESHAPE_BWD" => {
            let x = args[0].as_str();
            let d = args[1].as_str();
            let n = elems(x)?;
            Ok(format!("{o} = {d}[..{n}].to_vec();"))
        }
        "CONV2D_BWD" => {
            let (x, w, d) = (args[0].as_str(), args[1].as_str(), args[2].as_str());
            let stride: i64 = args[3]
                .parse()
                .map_err(|_| Error::unimplemented("Rust backend: CONV2D_BWD stride"))?;
            let pad: i64 = args[4]
                .parse()
                .map_err(|_| Error::unimplemented("Rust backend: CONV2D_BWD pad"))?;
            let xsh = get(x)?.shape.clone();
            let wsh = get(w)?.shape.clone();
            let dsh = get(d)?.shape.clone();
            let (Some(h), Some(ww), Some(cin)) = (xsh[0], xsh[1], xsh[2]) else {
                return Err(Error::unimplemented(
                    "Rust backend: dynamic CONV2D_BWD input",
                ));
            };
            let (Some(cout), Some(kh), Some(kw)) = (wsh[0], wsh[1], wsh[2]) else {
                return Err(Error::unimplemented(
                    "Rust backend: dynamic CONV2D_BWD weight",
                ));
            };
            let (Some(ho), Some(wo)) = (dsh[0], dsh[1]) else {
                return Err(Error::unimplemented(
                    "Rust backend: dynamic CONV2D_BWD dout",
                ));
            };
            let (o0, o1, o2) = (outs[0].as_str(), outs[1].as_str(), outs[2].as_str());
            Ok(format!("let (dx, dw, db) = conv2d_bwd(&{x}, &{w}, &{d}, {h}, {ww}, {cin}, {cout}, {kh}, {kw}, {ho}, {wo}, {stride}, {pad}); {o0} = dx; {o1} = dw; {o2} = db;"))
        }
        "DECONV2D_BWD" => {
            let (x, w, d) = (args[0].as_str(), args[1].as_str(), args[2].as_str());
            let stride: i64 = args[3]
                .parse()
                .map_err(|_| Error::unimplemented("Rust backend: DECONV2D_BWD stride"))?;
            let pad: i64 = args[4]
                .parse()
                .map_err(|_| Error::unimplemented("Rust backend: DECONV2D_BWD pad"))?;
            let xsh = get(x)?.shape.clone();
            let wsh = get(w)?.shape.clone();
            let dsh = get(d)?.shape.clone();
            let (Some(h), Some(ww), Some(cin)) = (xsh[0], xsh[1], xsh[2]) else {
                return Err(Error::unimplemented(
                    "Rust backend: dynamic DECONV2D_BWD input",
                ));
            };
            let (Some(cout), Some(kh), Some(kw)) = (wsh[0], wsh[1], wsh[2]) else {
                return Err(Error::unimplemented(
                    "Rust backend: dynamic DECONV2D_BWD weight",
                ));
            };
            let (Some(ho), Some(wo)) = (dsh[0], dsh[1]) else {
                return Err(Error::unimplemented(
                    "Rust backend: dynamic DECONV2D_BWD dout",
                ));
            };
            let (o0, o1, o2) = (outs[0].as_str(), outs[1].as_str(), outs[2].as_str());
            Ok(format!("let (dx, dw, db) = deconv2d_bwd(&{x}, &{w}, &{d}, {h}, {ww}, {cin}, {cout}, {kh}, {kw}, {ho}, {wo}, {stride}, {pad}); {o0} = dx; {o1} = dw; {o2} = db;"))
        }
        "RESIZE2D_BWD" => {
            let (x, d) = (args[0].as_str(), args[1].as_str());
            let ho: i64 = args[2]
                .parse()
                .map_err(|_| Error::unimplemented("Rust backend: RESIZE2D_BWD ho"))?;
            let wo: i64 = args[3]
                .parse()
                .map_err(|_| Error::unimplemented("Rust backend: RESIZE2D_BWD wo"))?;
            let align: i64 = args[4].parse().unwrap_or(0);
            let xsh = get(x)?.shape.clone();
            let (Some(h), Some(ww), Some(c)) = (xsh[0], xsh[1], xsh[2]) else {
                return Err(Error::unimplemented(
                    "Rust backend: dynamic RESIZE2D_BWD input",
                ));
            };
            Ok(format!(
                "{o} = resize2d_bwd(&{d}, {h}, {ww}, {c}, {ho}, {wo}, {align} != 0);"
            ))
        }
        "ADAM" => {
            let (p, g, m, v) = (
                args[0].as_str(),
                args[1].as_str(),
                args[2].as_str(),
                args[3].as_str(),
            );
            let step = if is_literal(args[4].as_str()) {
                args[4].to_string()
            } else {
                format!("{}[0]", args[4])
            };
            let lr = if is_literal(args[5].as_str()) {
                args[5].to_string()
            } else {
                format!("{}[0]", args[5])
            };
            let b1 = args[6].as_str();
            let b2 = args[7].as_str();
            let (o0, o1, o2) = (outs[0].as_str(), outs[1].as_str(), outs[2].as_str());
            Ok(format!("let (p2, m2, v2) = adam2(&{p}, &{g}, &{m}, &{v}, {step}, {lr}, {b1}, {b2}); {o0} = p2; {o1} = m2; {o2} = v2;"))
        }
        "GT" | "CLIP" | "POOLAVG" | "SQRT" | "SQUARE" => {
            Err(Error::unimplemented(format!("Rust backend {mn} not yet")))
        }
        other => Err(Error::unimplemented(format!(
            "Rust backend {other} not yet (fail loud)"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codegen::infer::StreamInfo;
    use std::collections::HashMap;

    #[test]
    fn dynamic_dims_are_typed_errors() {
        let mut streams = HashMap::new();
        streams.insert("A".to_string(), StreamInfo::f(vec![Some(2), None]));
        streams.insert("B".to_string(), StreamInfo::f(vec![None, Some(2)]));
        let r = pattern_rust(
            "MATMUL",
            &["OUT".to_string()],
            &["A".to_string(), "B".to_string()],
            &streams,
            &Config::default(),
        );
        assert!(r.is_err());
        assert!(r.unwrap_err().to_string().contains("dynamic dim"));
    }
}
