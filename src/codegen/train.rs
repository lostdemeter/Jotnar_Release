//! Emit a standalone training program (forward + gated VJPs + Adam) for a
//! float listing. The tape is resolved at emit time, so the emitted program is
//! specialised code with no interpreter dispatch. Helpers are f32 and mirror
//! the math that `grad.rs` gates against finite differences in f64.

use crate::asm::{self, AsmOptions};
use crate::codegen::infer::infer_shapes;
use crate::codegen::CompileOptions;
use crate::error::{Error, Result};
use crate::payload::Feeds;

pub(crate) const HELPERS: &str = r#"
fn load(p: &str) -> Vec<f32> {
    let raw = std::fs::read(p).expect("read");
    raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0],c[1],c[2],c[3]])).collect()
}
fn save(p: &str, v: &[f32]) {
    let mut b = Vec::with_capacity(v.len()*4);
    for x in v { b.extend_from_slice(&x.to_le_bytes()); }
    std::fs::write(p, b).expect("write");
}
fn zeros(n: usize) -> Vec<f32> { vec![0.0; n] }
fn add_into(dst: &mut [f32], src: &[f32]) { for (d, s) in dst.iter_mut().zip(src) { *d += s; } }
fn sub_into(dst: &mut [f32], src: &[f32]) { for (d, s) in dst.iter_mut().zip(src) { *d -= s; } }
fn add2(a: &[f32], b: &[f32]) -> Vec<f32> { a.iter().zip(b).map(|(x,y)| x+y).collect() }
fn sub2(a: &[f32], b: &[f32]) -> Vec<f32> { a.iter().zip(b).map(|(x,y)| x-y).collect() }
fn mul2(a: &[f32], b: &[f32]) -> Vec<f32> { a.iter().zip(b).map(|(x,y)| x*y).collect() }

fn mm(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut o = zeros(m*n);
    for i in 0..m {
        for p in 0..k {
            let av = a[i*k+p];
            let bp = &b[p*n..(p+1)*n];
            let op = &mut o[i*n..(i+1)*n];
            for j in 0..n { op[j] += av * bp[j]; }
        }
    }
    o
}
fn mm_bwd(a: &[f32], b: &[f32], dout: &[f32], m: usize, k: usize, n: usize)
    -> (Vec<f32>, Vec<f32>)
{
    let mut da = zeros(m*k);
    let mut db = zeros(k*n);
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
fn mmb(a: &[f32], b: &[f32], bias: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut o = mm(a, b, m, k, n);
    for i in 0..m { for j in 0..n { o[i*n+j] += bias[j]; } }
    o
}
fn mmb_bwd(a: &[f32], b: &[f32], dout: &[f32], m: usize, k: usize, n: usize)
    -> (Vec<f32>, Vec<f32>, Vec<f32>)
{
    let (da, db) = mm_bwd(a, b, dout, m, k, n);
    let mut dbi = zeros(n);
    for i in 0..m { for j in 0..n { dbi[j] += dout[i*n+j]; } }
    (da, db, dbi)
}

fn ln(x: &[f32], w: &[f32], b: &[f32], rows: usize, cols: usize, eps: f32) -> Vec<f32> {
    let mut o = zeros(rows*cols);
    for r in 0..rows {
        let row = &x[r*cols..(r+1)*cols];
        let mean = row.iter().sum::<f32>() / cols as f32;
        let var = row.iter().map(|v| (v-mean)*(v-mean)).sum::<f32>() / cols as f32;
        let std = (var + eps).sqrt();
        for j in 0..cols { o[r*cols+j] = (row[j]-mean)/std * w[j] + b[j]; }
    }
    o
}
fn ln_bwd(x: &[f32], w: &[f32], dout: &[f32], rows: usize, cols: usize, eps: f32)
    -> (Vec<f32>, Vec<f32>, Vec<f32>)
{
    let mut dx = zeros(rows*cols);
    let mut dw = zeros(cols);
    let mut db = zeros(cols);
    for r in 0..rows {
        let row = &x[r*cols..(r+1)*cols];
        let mean = row.iter().sum::<f32>() / cols as f32;
        let var = row.iter().map(|v| (v-mean)*(v-mean)).sum::<f32>() / cols as f32;
        let std = (var + eps).sqrt();
        let mut dg = vec![0.0f32; cols];
        let mut m1 = 0.0f32;
        let mut m2 = 0.0f32;
        for j in 0..cols {
            let xhat = (row[j]-mean)/std;
            let g = dout[r*cols+j];
            dw[j] += g * xhat;
            db[j] += g;
            dg[j] = g * w[j];
            m1 += dg[j];
            m2 += dg[j] * xhat;
        }
        m1 /= cols as f32;
        m2 /= cols as f32;
        for j in 0..cols {
            let xhat = (row[j]-mean)/std;
            dx[r*cols+j] = (dg[j] - m1 - xhat*m2) / std;
        }
    }
    (dx, dw, db)
}

fn sm(x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut o = zeros(rows*cols);
    for r in 0..rows {
        let row = &x[r*cols..(r+1)*cols];
        let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut s = 0.0;
        for j in 0..cols { let e = (row[j]-mx).exp(); o[r*cols+j] = e; s += e; }
        if s != 0.0 { for j in 0..cols { o[r*cols+j] /= s; } }
    }
    o
}
fn sm_bwd(y: &[f32], dout: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut dx = zeros(rows*cols);
    for r in 0..rows {
        let dot: f32 = (0..cols).map(|j| dout[r*cols+j] * y[r*cols+j]).sum();
        for j in 0..cols { dx[r*cols+j] = y[r*cols+j] * (dout[r*cols+j] - dot); }
    }
    dx
}

fn tr(x: &[f32], r: usize, c: usize) -> Vec<f32> {
    let mut o = zeros(r*c);
    for i in 0..r { for j in 0..c { o[j*r+i] = x[i*c+j]; } }
    o
}

fn cat2(a: &[f32], b: &[f32], ra: usize, ca: usize, rb: usize, cb: usize, axis: usize) -> Vec<f32> {
    if axis == 0 {
        let mut o = Vec::with_capacity((ra+rb)*ca);
        o.extend_from_slice(a); o.extend_from_slice(b);
        o
    } else {
        let mut o = zeros(ra*(ca+cb));
        for i in 0..ra {
            o[i*(ca+cb)..i*(ca+cb)+ca].copy_from_slice(&a[i*ca..(i+1)*ca]);
            o[i*(ca+cb)+ca..(i+1)*(ca+cb)].copy_from_slice(&b[i*cb..(i+1)*cb]);
        }
        o
    }
}
fn cat_bwd(dout: &[f32], ra: usize, ca: usize, rb: usize, cb: usize, axis: usize)
    -> (Vec<f32>, Vec<f32>)
{
    if axis == 0 {
        (dout[..ra*ca].to_vec(), dout[ra*ca..].to_vec())
    } else {
        let mut da = zeros(ra*ca);
        let mut db = zeros(rb*cb);
        for i in 0..ra {
            da[i*ca..(i+1)*ca].copy_from_slice(&dout[i*(ca+cb)..i*(ca+cb)+ca]);
            db[i*cb..(i+1)*cb].copy_from_slice(&dout[i*(ca+cb)+ca..(i+1)*(ca+cb)]);
        }
        (da, db)
    }
}

fn slice2(x: &[f32], axis: usize, start: usize, end: usize, ra: usize, ca: usize) -> Vec<f32> {
    if axis == 0 {
        x[start*ca..end*ca].to_vec()
    } else {
        let mut o = zeros(ra*(end-start));
        for i in 0..ra { o[i*(end-start)..(i+1)*(end-start)].copy_from_slice(&x[i*ca+start..i*ca+end]); }
        o
    }
}
fn slice_bwd(dout: &[f32], axis: usize, start: usize, end: usize, ra: usize, ca: usize) -> Vec<f32> {
    let mut dx = zeros(ra*ca);
    if axis == 0 {
        dx[start*ca..end*ca].copy_from_slice(dout);
    } else {
        for i in 0..ra { dx[i*ca+start..i*ca+end].copy_from_slice(&dout[i*(end-start)..(i+1)*(end-start)]); }
    }
    dx
}
fn reshape_copy(x: &[f32], n: usize) -> Vec<f32> { x[..n].to_vec() }

fn relu_v(x: &[f32]) -> Vec<f32> { x.iter().map(|v| v.max(0.0)).collect() }
fn relu_bwd(x: &[f32], d: &[f32]) -> Vec<f32> {
    x.iter().zip(d).map(|(v,g)| if *v > 0.0 { *g } else { 0.0 }).collect()
}
fn sigmoid(x: f32) -> f32 { 1.0 / (1.0 + (-x).exp()) }
fn silu_v(x: &[f32]) -> Vec<f32> { x.iter().map(|v| v * sigmoid(*v)).collect() }
fn silu_bwd(x: &[f32], d: &[f32]) -> Vec<f32> {
    x.iter().zip(d).map(|(v,g)| { let s = sigmoid(*v); g * (s + v*s*(1.0-s)) }).collect()
}
fn sigmoid_v(x: &[f32]) -> Vec<f32> { x.iter().map(|v| sigmoid(*v)).collect() }
fn sigmoid_bwd(x: &[f32], d: &[f32]) -> Vec<f32> {
    x.iter().zip(d).map(|(v,g)| { let s = sigmoid(*v); g * s * (1.0-s) }).collect()
}
fn erf_approx(x: f32) -> f32 {
    let s = x.signum();
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t
        - 0.284496736) * t + 0.254829592) * t * (-ax * ax).exp();
    s * y
}
fn gelu(x: f32) -> f32 { 0.5 * x * (1.0 + erf_approx(x * 0.70710677)) }
fn gelu_vec(v: &[f32]) -> Vec<f32> { v.iter().map(|x| gelu(*x)).collect() }
fn gelu_grad(v: &[f32], d: &[f32]) -> Vec<f32> {
    v.iter().zip(d).map(|(x, g)| {
        let cdf = 0.5 * (1.0 + erf_approx(x * 0.70710677));
        let pdf = (-0.5 * x * x).exp() / (2.0 * std::f32::consts::PI).sqrt();
        g * (cdf + x * pdf)
    }).collect()
}

#[allow(clippy::too_many_arguments)]
fn conv2d(x: &[f32], wt: &[f32], b: &[f32], h: usize, w: usize, cin: usize, cout: usize,
          kh: usize, kw: usize, ho: usize, wo: usize, stride: i64, pad: i64) -> Vec<f32> {
    let mut o = zeros(ho*wo*cout);
    for oy in 0..ho {
        for ox in 0..wo {
            for co in 0..cout {
                let mut acc = b[co];
                for ky in 0..kh {
                    let iy = oy as i64 * stride + ky as i64 - pad;
                    if iy < 0 || iy >= h as i64 { continue; }
                    for kx in 0..kw {
                        let ix = ox as i64 * stride + kx as i64 - pad;
                        if ix < 0 || ix >= w as i64 { continue; }
                        let xb = ((iy as usize * w + ix as usize) * cin) as usize;
                        let wb = ((co * kh + ky) * kw + kx) * cin;
                        for ci in 0..cin { acc += x[xb+ci] * wt[wb+ci]; }
                    }
                }
                o[(oy*wo+ox)*cout+co] = acc;
            }
        }
    }
    o
}
#[allow(clippy::too_many_arguments)]
fn conv2d_bwd(x: &[f32], wt: &[f32], dout: &[f32], h: usize, w: usize, cin: usize,
              cout: usize, kh: usize, kw: usize, ho: usize, wo: usize, stride: i64, pad: i64)
    -> (Vec<f32>, Vec<f32>, Vec<f32>)
{
    let mut dx = zeros(h*w*cin);
    let mut dw = zeros(cout*kh*kw*cin);
    let mut db = zeros(cout);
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

#[allow(clippy::too_many_arguments)]
fn deconv2d(x: &[f32], wt: &[f32], b: &[f32], h: usize, w: usize, cin: usize, cout: usize,
            kh: usize, kw: usize, ho: usize, wo: usize, stride: i64, pad: i64) -> Vec<f32> {
    let mut o = zeros(ho*wo*cout);
    for ch in 0..cout { for i in 0..ho*wo { o[i*cout+ch] = b[ch]; } }
    for iy in 0..h {
        for ix in 0..w {
            for ky in 0..kh {
                let oy = iy as i64 * stride - pad + ky as i64;
                if oy < 0 || oy >= ho as i64 { continue; }
                for kx in 0..kw {
                    let ox = ix as i64 * stride - pad + kx as i64;
                    if ox < 0 || ox >= wo as i64 { continue; }
                    for ch in 0..cout {
                        let mut acc = 0.0f32;
                        for ci in 0..cin {
                            acc += x[(iy*w+ix)*cin+ci] * wt[((ch*kh+ky)*kw+kx)*cin+ci];
                        }
                        o[(oy as usize*wo+ox as usize)*cout+ch] += acc;
                    }
                }
            }
        }
    }
    o
}
#[allow(clippy::too_many_arguments)]
fn deconv2d_bwd(x: &[f32], wt: &[f32], dout: &[f32], h: usize, w: usize, cin: usize,
                cout: usize, kh: usize, kw: usize, ho: usize, wo: usize, stride: i64, pad: i64)
    -> (Vec<f32>, Vec<f32>, Vec<f32>)
{
    let mut dx = zeros(h*w*cin);
    let mut dw = zeros(cout*kh*kw*cin);
    let mut db = zeros(cout);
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

fn resize2d(x: &[f32], h: usize, w: usize, c: usize, ho: usize, wo: usize, align: bool) -> Vec<f32> {
    let mut o = zeros(ho*wo*c);
    for oy in 0..ho {
        let sy = if align { if ho > 1 { oy as f32 * (h as f32 - 1.0) / (ho as f32 - 1.0) } else { 0.0 } }
                 else { (oy as f32 + 0.5) * h as f32 / ho as f32 - 0.5 };
        let sy = sy.max(0.0).min(h as f32 - 1.0);
        let y0 = sy.floor() as usize;
        let y1 = (y0+1).min(h-1);
        let wy = sy - y0 as f32;
        for ox in 0..wo {
            let sx = if align { if wo > 1 { ox as f32 * (w as f32 - 1.0) / (wo as f32 - 1.0) } else { 0.0 } }
                     else { (ox as f32 + 0.5) * w as f32 / wo as f32 - 0.5 };
            let sx = sx.max(0.0).min(w as f32 - 1.0);
            let x0 = sx.floor() as usize;
            let x1 = (x0+1).min(w-1);
            let wx = sx - x0 as f32;
            for cc in 0..c {
                let v00 = x[(y0*w+x0)*c+cc];
                let v01 = x[(y0*w+x1)*c+cc];
                let v10 = x[(y1*w+x0)*c+cc];
                let v11 = x[(y1*w+x1)*c+cc];
                o[(oy*wo+ox)*c+cc] = (1.0-wy)*(1.0-wx)*v00 + (1.0-wy)*wx*v01
                                   + wy*(1.0-wx)*v10 + wy*wx*v11;
            }
        }
    }
    o
}
fn resize2d_bwd(dout: &[f32], h: usize, w: usize, c: usize, ho: usize, wo: usize, align: bool) -> Vec<f32> {
    let mut dx = zeros(h*w*c);
    for oy in 0..ho {
        let sy = if align { if ho > 1 { oy as f32 * (h as f32 - 1.0) / (ho as f32 - 1.0) } else { 0.0 } }
                 else { (oy as f32 + 0.5) * h as f32 / ho as f32 - 0.5 };
        let sy = sy.max(0.0).min(h as f32 - 1.0);
        let y0 = sy.floor() as usize;
        let y1 = (y0+1).min(h-1);
        let wy = sy - y0 as f32;
        for ox in 0..wo {
            let sx = if align { if wo > 1 { ox as f32 * (w as f32 - 1.0) / (wo as f32 - 1.0) } else { 0.0 } }
                     else { (ox as f32 + 0.5) * w as f32 / wo as f32 - 0.5 };
            let sx = sx.max(0.0).min(w as f32 - 1.0);
            let x0 = sx.floor() as usize;
            let x1 = (x0+1).min(w-1);
            let wx = sx - x0 as f32;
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

#[allow(dead_code)]
fn adam(p: &mut [f32], g: &[f32], m: &mut [f32], v: &mut [f32], t: f32, lr: f32) {
    let b1 = 0.9f32; let b2 = 0.999f32;
    let mh = 1.0 - b1.powf(t); let vh = 1.0 - b2.powf(t);
    for i in 0..p.len() {
        m[i] = b1*m[i] + (1.0-b1)*g[i];
        v[i] = b2*v[i] + (1.0-b2)*g[i]*g[i];
        p[i] -= lr * (m[i]/mh) / ((v[i]/vh).sqrt() + 1e-8);
    }
}
"#;

fn shape(
    streams: &std::collections::HashMap<String, crate::codegen::infer::StreamInfo>,
    n: &str,
) -> Result<Vec<usize>> {
    streams
        .get(n)
        .ok_or_else(|| Error::asm(format!("emit-train: unknown stream '{n}'")))
        .and_then(|s| s.static_shape(n))
}

fn lit(ins_args: &[String], i: usize, op: &str) -> Result<String> {
    ins_args
        .get(i)
        .and_then(|a| a.parse::<i64>().ok())
        .map(|v| v.to_string())
        .ok_or_else(|| Error::asm(format!("emit-train: {op} needs a literal at arg {i}")))
}

pub fn emit_train(text: &str, opts: &CompileOptions, sample: Feeds) -> Result<String> {
    let bound = asm::assemble(text, &opts.asm)?;
    let streams = infer_shapes(&bound, &sample)?;
    let params: Vec<String> = match bound.config.get("train") {
        Some(s) => s
            .split(',')
            .map(|x| x.trim().to_string())
            .filter(|x| !x.is_empty())
            .collect(),
        None => return Err(Error::asm("emit-train needs CONFIG train p1,p2,...")),
    };
    for p in &params {
        if !streams.contains_key(p) {
            return Err(Error::asm(format!("train param '{p}' is not a stream")));
        }
    }
    let eps = bound.config.get_f64("eps_ln").unwrap_or(1e-5) as f32;
    let in_names: Vec<String> = bound.inputs.iter().map(|d| d.name.clone()).collect();
    let mut fwd: Vec<String> = Vec::new();
    let mut bwd: Vec<String> = Vec::new();

    for ins in &bound.instrs {
        if ins.mn.starts_with("__") {
            return Err(Error::unimplemented(format!(
                "emit-train: {} unsupported",
                ins.mn
            )));
        }
        let out = ins.outs[0].clone();
        let a = ins.args.get(0).cloned().unwrap_or_default();
        let b = ins.args.get(1).cloned().unwrap_or_default();
        let osh = shape(&streams, &out)?;
        let o_n = streams[&out].elems().ok_or_else(|| Error::asm("dynamic"))?;
        match ins.mn.as_str() {
            "MATMUL" => {
                let ash = shape(&streams, &a)?;
                let bsh = shape(&streams, &b)?;
                let (m, k, n) = (ash[0], ash[1], bsh[1]);
                fwd.push(format!("    let {out} = mm(&{a}, &{b}, {m}, {k}, {n});"));
                bwd.push(format!(
                    "    {{ let (da, db) = mm_bwd(&{a}, &{b}, &d_{out}, {m}, {k}, {n}); add_into(&mut d_{a}, &da); add_into(&mut d_{b}, &db); }}"
                ));
            }
            "MATMUL_BIAS" => {
                let ash = shape(&streams, &a)?;
                let bsh = shape(&streams, &b)?;
                let (m, k, n) = (ash[0], ash[1], bsh[1]);
                let bias = ins.args[2].clone();
                fwd.push(format!(
                    "    let {out} = mmb(&{a}, &{b}, &{bias}, {m}, {k}, {n});"
                ));
                bwd.push(format!(
                    "    {{ let (da, db, dbi) = mmb_bwd(&{a}, &{b}, &d_{out}, {m}, {k}, {n}); add_into(&mut d_{a}, &da); add_into(&mut d_{b}, &db); add_into(&mut d_{bias}, &dbi); }}"
                ));
            }
            "GELU" | "SILU" | "RELU" | "SIGMOID" => {
                let (fv, bv) = match ins.mn.as_str() {
                    "GELU" => ("gelu_vec", "gelu_grad"),
                    "SILU" => ("silu_v", "silu_bwd"),
                    "RELU" => ("relu_v", "relu_bwd"),
                    _ => ("sigmoid_v", "sigmoid_bwd"),
                };
                fwd.push(format!("    let {out} = {fv}(&{a});"));
                bwd.push(format!(
                    "    {{ add_into(&mut d_{a}, &{bv}(&{a}, &d_{out})); }}"
                ));
            }
            "ADD" | "SUB" | "MUL" => {
                let fn_ = match ins.mn.as_str() {
                    "ADD" => "add2",
                    "SUB" => "sub2",
                    _ => "mul2",
                };
                fwd.push(format!("    let {out} = {fn_}(&{a}, &{b});"));
                let body = match ins.mn.as_str() {
                    "ADD" => format!("add_into(&mut d_{a}, &d_{out}); add_into(&mut d_{b}, &d_{out});"),
                    "SUB" => format!("add_into(&mut d_{a}, &d_{out}); sub_into(&mut d_{b}, &d_{out});"),
                    _ => format!("let da = mul2(&{b}, &d_{out}); let db = mul2(&{a}, &d_{out}); add_into(&mut d_{a}, &da); add_into(&mut d_{b}, &db);"),
                };
                bwd.push(format!("    {{ {body} }}"));
            }
            "LAYERNORM" => {
                let xsh = shape(&streams, &a)?;
                let (rows, cols) = (xsh[0], xsh[1]);
                let bias = ins.args[2].clone();
                fwd.push(format!(
                    "    let {out} = ln(&{a}, &{b}, &{bias}, {rows}, {cols}, {eps}f32);"
                ));
                bwd.push(format!(
                    "    {{ let (dx, dw, db) = ln_bwd(&{a}, &{b}, &d_{out}, {rows}, {cols}, {eps}f32); add_into(&mut d_{a}, &dx); add_into(&mut d_{b}, &dw); add_into(&mut d_{bias}, &db); }}"
                ));
            }
            "SOFTMAX" | "SOFTMAX_WIDE" => {
                let xsh = shape(&streams, &a)?;
                let (rows, cols) = (xsh[0], xsh[1]);
                fwd.push(format!("    let {out} = sm(&{a}, {rows}, {cols});"));
                bwd.push(format!(
                    "    {{ add_into(&mut d_{a}, &sm_bwd(&{out}, &d_{out}, {rows}, {cols})); }}"
                ));
            }
            "TRANSPOSE" => {
                let xsh = shape(&streams, &a)?;
                let (r, c) = (xsh[0], xsh[1]);
                fwd.push(format!("    let {out} = tr(&{a}, {r}, {c});"));
                bwd.push(format!(
                    "    {{ add_into(&mut d_{a}, &tr(&d_{out}, {c}, {r})); }}"
                ));
            }
            "CONCAT" => {
                let ash = shape(&streams, &a)?;
                let bsh = shape(&streams, &b)?;
                let axis = lit(&ins.args, 2, "CONCAT")?;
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
                fwd.push(format!(
                    "    let {out} = cat2(&{a}, &{b}, {ra}, {ca}, {rb}, {cb}, {axis});"
                ));
                bwd.push(format!(
                    "    {{ let (da, db) = cat_bwd(&d_{out}, {ra}, {ca}, {rb}, {cb}, {axis}); add_into(&mut d_{a}, &da); add_into(&mut d_{b}, &db); }}"
                ));
            }
            "SLICE" => {
                let xsh = shape(&streams, &a)?;
                let axis = lit(&ins.args, 1, "SLICE")?;
                let start = lit(&ins.args, 2, "SLICE")?;
                let end = lit(&ins.args, 3, "SLICE")?;
                let (ra, ca) = if xsh.len() == 1 {
                    (1, xsh[0])
                } else {
                    (xsh[0], xsh[1])
                };
                fwd.push(format!(
                    "    let {out} = slice2(&{a}, {axis}, {start}, {end}, {ra}, {ca});"
                ));
                bwd.push(format!(
                    "    {{ add_into(&mut d_{a}, &slice_bwd(&d_{out}, {axis}, {start}, {end}, {ra}, {ca})); }}"
                ));
            }
            "RESHAPE2" | "RESHAPE3" => {
                let a_n = streams[&a].elems().ok_or_else(|| Error::asm("dynamic"))?;
                fwd.push(format!("    let {out} = reshape_copy(&{a}, {o_n});"));
                bwd.push(format!(
                    "    {{ add_into(&mut d_{a}, &reshape_copy(&d_{out}, {a_n})); }}"
                ));
            }
            "CONV2D" => {
                let xsh = shape(&streams, &a)?;
                let wsh = shape(&streams, &b)?;
                let bias = ins.args[2].clone();
                let stride = lit(&ins.args, 3, "CONV2D")?;
                let pad = lit(&ins.args, 4, "CONV2D")?;
                let (h, w, cin) = (xsh[0], xsh[1], xsh[2]);
                let (cout, kh, kw) = (wsh[0], wsh[1], wsh[2]);
                let (ho, wo) = (osh[0], osh[1]);
                fwd.push(format!("    let {out} = conv2d(&{a}, &{b}, &{bias}, {h}, {w}, {cin}, {cout}, {kh}, {kw}, {ho}, {wo}, {stride}, {pad});"));
                bwd.push(format!(
                    "    {{ let (dx, dw, db) = conv2d_bwd(&{a}, &{b}, &d_{out}, {h}, {w}, {cin}, {cout}, {kh}, {kw}, {ho}, {wo}, {stride}, {pad}); add_into(&mut d_{a}, &dx); add_into(&mut d_{b}, &dw); add_into(&mut d_{bias}, &db); }}"
                ));
            }
            "DECONV2D" => {
                let xsh = shape(&streams, &a)?;
                let wsh = shape(&streams, &b)?;
                let bias = ins.args[2].clone();
                let stride = lit(&ins.args, 3, "DECONV2D")?;
                let pad = lit(&ins.args, 4, "DECONV2D")?;
                let (h, w, cin) = (xsh[0], xsh[1], xsh[2]);
                let (cout, kh, kw) = (wsh[0], wsh[1], wsh[2]);
                let (ho, wo) = (osh[0], osh[1]);
                fwd.push(format!("    let {out} = deconv2d(&{a}, &{b}, &{bias}, {h}, {w}, {cin}, {cout}, {kh}, {kw}, {ho}, {wo}, {stride}, {pad});"));
                bwd.push(format!(
                    "    {{ let (dx, dw, db) = deconv2d_bwd(&{a}, &{b}, &d_{out}, {h}, {w}, {cin}, {cout}, {kh}, {kw}, {ho}, {wo}, {stride}, {pad}); add_into(&mut d_{a}, &dx); add_into(&mut d_{b}, &dw); add_into(&mut d_{bias}, &db); }}"
                ));
            }
            "RESIZE2D" => {
                let xsh = shape(&streams, &a)?;
                let ho = lit(&ins.args, 1, "RESIZE2D")?;
                let wo = lit(&ins.args, 2, "RESIZE2D")?;
                let align = lit(&ins.args, 3, "RESIZE2D")?;
                let (h, w, c) = (xsh[0], xsh[1], xsh[2]);
                let al = if align == "0" { "false" } else { "true" };
                fwd.push(format!(
                    "    let {out} = resize2d(&{a}, {h}, {w}, {c}, {ho}, {wo}, {al});"
                ));
                bwd.push(format!(
                    "    {{ add_into(&mut d_{a}, &resize2d_bwd(&d_{out}, {h}, {w}, {c}, {ho}, {wo}, {al})); }}"
                ));
            }
            other => {
                return Err(Error::unimplemented(format!(
                    "emit-train: no VJP emission for {other}"
                )))
            }
        }
    }
    bwd.reverse();

    let t_n = streams.get("T").and_then(|s| s.elems()).unwrap_or(1);
    let mut src = String::new();
    src.push_str("// generated by jotnar emit-train (forward + VJPs + Adam)\n");
    src.push_str(HELPERS);
    src.push_str("\nfn main() {\n");
    src.push_str("    let args: Vec<String> = std::env::args().collect();\n");
    src.push_str("    let dir = &args[1];\n");
    src.push_str("    let steps: usize = args[2].parse().unwrap();\n");
    src.push_str("    let lr: f32 = args[3].parse().unwrap();\n");
    for n in &in_names {
        src.push_str(&format!(
            "    let mut {n} = load(&format!(\"{{}}/{n}.f32\", dir));\n"
        ));
    }
    for p in &params {
        let n = streams[p].elems().unwrap();
        src.push_str(&format!(
            "    let mut m_{p} = zeros({n});\n    let mut v_{p} = zeros({n});\n"
        ));
    }
    src.push_str("    for step in 1..=steps {\n");
    for f in &fwd {
        src.push_str(f);
        src.push('\n');
    }
    src.push_str(&format!(
        "        let loss: f32 = L.iter().sum::<f32>() / {t_n} as f32;\n"
    ));
    let mut names: Vec<&String> = streams.keys().collect();
    names.sort();
    for n in names {
        let e = streams[n].elems().ok_or_else(|| Error::asm("dynamic"))?;
        src.push_str(&format!("        let mut d_{n} = zeros({e});\n"));
    }
    src.push_str("        for x in d_L.iter_mut() { *x = 1.0; }\n");
    for b in &bwd {
        src.push_str(b);
        src.push('\n');
    }
    for p in &params {
        src.push_str(&format!(
            "        adam(&mut {p}, &d_{p}, &mut m_{p}, &mut v_{p}, step as f32, lr);\n"
        ));
    }
    src.push_str(
        "        if step % 10 == 0 || step == 1 { println!(\"step {step} loss {loss:.6}\"); }\n",
    );
    src.push_str("    }\n");
    for p in &params {
        src.push_str(&format!(
            "    save(&format!(\"{{}}/trained_{p}.f32\", dir), &{p});\n"
        ));
    }
    src.push_str("}\n");
    Ok(src)
}
