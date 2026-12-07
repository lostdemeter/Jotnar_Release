//! Interpreter dispatch for the opt-in T+mantissa (T2) value format.
//!
//! A stream is T2 when its [`Triple`] carries a mantissa plane. The frozen T
//! ops never see such a stream: this module intercepts the supported set and
//! runs the integer reference semantics in [`phi_core::t2`]. Unsupported ops
//! fail loud rather than silently dropping the residual.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use ndarray::{ArrayD, IxDyn};

use crate::error::{Error, Result};
use crate::ir::Config;
use crate::value::{Arg, Triple, Value};

use super::arg_i64;

/// The lattice LUT pair depends only on `f`. Building it costs ~210 KB, and it
/// was being rebuilt for every T2 instruction. One process-wide table per `f`
/// is shared by every worker thread.
static TABLES: OnceLock<Mutex<HashMap<i64, Arc<phi_core::t2::Tables>>>> = OnceLock::new();

fn tables_for(f: i64) -> Arc<phi_core::t2::Tables> {
    let cache = TABLES.get_or_init(|| Mutex::new(HashMap::new()));
    let mut cache = cache.lock().expect("T2 table cache poisoned");
    cache
        .entry(f)
        .or_insert_with(|| Arc::new(phi_core::t2::Tables::new(f)))
        .clone()
}

fn m_bits(config: &Config) -> Option<i64> {
    config.get_i64("t2")
}

fn eps(config: &Config) -> f64 {
    config.get_f64_or("eps_ln", 1e-6)
}

/// Typed T2 constant: fill an `[rows, cols]` T2 array with `value`.
pub fn op_t2const(args: &[Arg], config: &Config) -> Result<Vec<Value>> {
    let literal = |i: usize, what: &str| -> Result<f64> {
        match args.get(i) {
            Some(Arg::Literal(v)) => Ok(*v),
            _ => Err(Error::runtime(format!(
                "T2CONST: {what} must be a numeric literal"
            ))),
        }
    };
    let value = literal(0, "value")?;
    if !value.is_finite() {
        return Err(Error::runtime(
            "T2CONST: value must be finite; a typed constant is not a sensor boundary",
        ));
    }
    let rows = literal(1, "rows")? as i64;
    let cols = literal(2, "cols")? as i64;
    if rows <= 0 || cols <= 0 {
        return Err(Error::runtime(
            "T2CONST: rows and cols must be positive integers",
        ));
    }
    let m_bits = m_bits(config)
        .ok_or_else(|| Error::runtime("T2CONST requires CONFIG t2 <mantissa bits>"))?;
    let a = ArrayD::<f64>::from_elem(IxDyn(&[rows as usize, cols as usize]), value);
    Ok(vec![Value::Triple(phi_core::t2::encode_array(&a, m_bits))])
}

/// The canonical 64-bit T2 code used by the host seam:
/// `s:8 | e:16 | m:32 | z:1`.
fn pack_t2_code(s: i8, e: i32, m: i32, z: u8) -> i64 {
    ((s as i64 & 0xFF) << 57)
        | ((e as i64 & 0xFFFF) << 41)
        | ((m as i64 & 0xFFFF_FFFF) << 9)
        | (z as i64 & 1)
}

/// Dense index lookup over a packed-code table. Returns `-1` for a code that is
/// not in the table; `GATHER` then refuses the negative index, so an unknown
/// code cannot silently select a row.
pub fn op_t2idx(args: &[Arg], _: &Config) -> Result<Vec<Value>> {
    let src = triple(args, 0, "T2IDX")?;
    let codes = match args.get(1).and_then(|a| a.value()) {
        Some(Value::I64(a)) => a.clone(),
        other => {
            return Err(Error::runtime(format!(
                "T2IDX: CODES must be an I64 stream, got {}",
                other.map(|v| v.kind().as_str()).unwrap_or("missing")
            )))
        }
    };
    let m_plane = src
        .m
        .as_ref()
        .ok_or_else(|| Error::runtime("T2IDX: argument 0 is not a T2 stream"))?;
    let n = src.s.len();
    let mut out: Vec<i64> = Vec::with_capacity(n);
    for (((s, e), m), z) in src
        .s
        .iter()
        .zip(src.e.iter())
        .zip(m_plane.iter())
        .zip(src.z.iter())
    {
        let code = pack_t2_code(*s, *e, *m, *z);
        let mut found = -1i64;
        for (k, c) in codes.iter().enumerate() {
            if *c == code {
                found = k as i64;
                break;
            }
        }
        out.push(found);
    }
    let arr = ArrayD::from_shape_vec(IxDyn(&[n]), out)
        .map_err(|e| Error::runtime(format!("T2IDX: cannot shape output: {e}")))?;
    Ok(vec![Value::I64(arr)])
}

/// Masked select over two T2 streams. All four planes are copied, so the
/// residual is preserved exactly; this is a structural op, not arithmetic.
fn select_t2(mask_v: &Value, a: &Triple, b: &Triple) -> Result<Triple> {
    let mask =
        match mask_v {
            Value::Bool(m) => m.clone(),
            Value::I64(m) => m.mapv(|v| v != 0),
            Value::U8(m) => m.mapv(|v| v != 0),
            Value::F32(_) | Value::F64(_) => return Err(Error::runtime(
                "SELECT: mask must be bool/int, got floats (float truthiness is silent coercion)",
            )),
            other => {
                return Err(Error::runtime(format!(
                    "SELECT: mask must be bool/int, got {}",
                    other.kind()
                )))
            }
        };
    let (am, bm) = match (a.m.as_ref(), b.m.as_ref()) {
        (Some(am), Some(bm)) => (am, bm),
        _ => {
            return Err(Error::runtime(
                "SELECT: both branches must be T2 streams when a T2 branch is present",
            ))
        }
    };
    if mask.shape() != a.s.shape() || mask.shape() != b.s.shape() {
        return Err(Error::runtime(format!(
            "SELECT: mask shape {:?} vs branch shapes {:?} and {:?}",
            mask.shape(),
            a.s.shape(),
            b.s.shape()
        )));
    }
    let n = a.numel();
    let mut s = Vec::with_capacity(n);
    let mut e = Vec::with_capacity(n);
    let mut m = Vec::with_capacity(n);
    let mut z = Vec::with_capacity(n);
    for i in 0..n {
        let pick_a = mask.as_slice().unwrap()[i];
        let (sv, ev, mv, zv) = if pick_a {
            (
                a.s.as_slice().unwrap()[i],
                a.e.as_slice().unwrap()[i],
                am.as_slice().unwrap()[i],
                a.z.as_slice().unwrap()[i],
            )
        } else {
            (
                b.s.as_slice().unwrap()[i],
                b.e.as_slice().unwrap()[i],
                bm.as_slice().unwrap()[i],
                b.z.as_slice().unwrap()[i],
            )
        };
        s.push(sv);
        e.push(ev);
        m.push(mv);
        z.push(zv);
    }
    Triple::from_vecs_opt(&a.shape(), s, e, z, Some(m))
}

/// Numeric class for ordering: negative = 0, zero = 1, positive = 2.
fn t2_class(z: u8, s: i8) -> i64 {
    if z != 0 {
        1
    } else if s > 0 {
        2
    } else {
        0
    }
}

/// Compare two nonzero T2 magnitudes exactly within the phi-ladder integer
/// model. Exponents differ on the phi ladder, so the operand with the larger
/// exponent is scaled by `phi^(-d/K)` (`tabs.base(d)`) at the bridge scale.
/// When the fixed comparison ties, the larger exponent wins; that tie-break is
/// deterministic and only fires at the bridge resolution.
fn t2_mag_cmp(
    e1: i32,
    m1: i32,
    e2: i32,
    m2: i32,
    tabs: &phi_core::t2::Tables,
    m_bits: i64,
) -> std::cmp::Ordering {
    use std::cmp::Ordering;
    let scale = 1i128 << m_bits;
    let a1 = scale + m1 as i128;
    let a2 = scale + m2 as i128;
    if e1 == e2 {
        return a1.cmp(&a2);
    }
    let f = tabs.f;
    if e1 > e2 {
        let d = (e1 - e2) as i64;
        let base = tabs.base(d) as i128; // phi^(-d/K) * 2^f
        let lhs = a1 << f;
        let rhs = a2 * base;
        match lhs.cmp(&rhs) {
            Ordering::Equal => Ordering::Greater, // tie: larger exponent
            other => other,
        }
    } else {
        let d = (e2 - e1) as i64;
        let base = tabs.base(d) as i128;
        let lhs = a1 * base;
        let rhs = a2 << f;
        match lhs.cmp(&rhs) {
            Ordering::Equal => Ordering::Less, // tie: smaller exponent
            other => other,
        }
    }
}

/// Elementwise T2 greater-than. Returns an integer mask (0/1, kind I).
/// Ordering is numeric: negative < zero < positive; negative values compare by
/// decreasing magnitude, positive values by increasing magnitude.
fn gt_t2(a: &Triple, b: &Triple, tabs: &phi_core::t2::Tables, m_bits: i64) -> Result<Value> {
    let (am, bm) = match (a.m.as_ref(), b.m.as_ref()) {
        (Some(am), Some(bm)) => (am, bm),
        _ => return Err(Error::runtime("GT: both operands must be T2 streams")),
    };
    if a.shape() != b.shape() {
        return Err(Error::runtime(format!(
            "GT: shape mismatch {:?} vs {:?}",
            a.shape(),
            b.shape()
        )));
    }
    let n = a.numel();
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let (as_, ae, amv, az) = (
            a.s.as_slice().unwrap()[i],
            a.e.as_slice().unwrap()[i],
            am.as_slice().unwrap()[i],
            a.z.as_slice().unwrap()[i],
        );
        let (bs, be, bmv, bz) = (
            b.s.as_slice().unwrap()[i],
            b.e.as_slice().unwrap()[i],
            bm.as_slice().unwrap()[i],
            b.z.as_slice().unwrap()[i],
        );
        let ca = t2_class(az, as_);
        let cb = t2_class(bz, bs);
        let gt = if ca != cb {
            ca > cb
        } else if ca == 1 {
            false
        } else {
            let ord = t2_mag_cmp(ae, amv, be, bmv, tabs, m_bits);
            if ca == 2 {
                ord == std::cmp::Ordering::Greater
            } else {
                ord == std::cmp::Ordering::Less
            }
        };
        out.push(gt as i64);
    }
    let arr = ArrayD::from_shape_vec(IxDyn(&a.shape()), out)
        .map_err(|e| Error::runtime(format!("GT: cannot shape output: {e}")))?;
    Ok(Value::I64(arr))
}

fn triple<'a>(args: &'a [Arg], i: usize, op: &str) -> Result<&'a Triple> {
    match args.get(i).and_then(|a| a.value()) {
        Some(Value::Triple(t)) => Ok(t),
        _ => Err(Error::runtime(format!(
            "{op}: argument {i} must be a T2 stream"
        ))),
    }
}

/// Route an instruction when any argument is T2. `None` means "not T2".
pub fn dispatch(name: &str, args: &[Arg], config: &Config) -> Option<Result<Vec<Value>>> {
    let any_t2 = args
        .iter()
        .any(|a| matches!(a.value(), Some(Value::Triple(t)) if t.is_t2()));
    if !any_t2 {
        return None;
    }
    Some(run(name, args, config))
}

fn run(name: &str, args: &[Arg], config: &Config) -> Result<Vec<Value>> {
    let (m, f) = phi_core::t2::check_widths(m_bits(config), config.get_i64("bridge_f"))?;
    let m = match m {
        Some(m) => m,
        None => {
            return Err(Error::runtime(
                "T2 stream without CONFIG t2 <mantissa bits>",
            ))
        }
    };
    let tabs = tables_for(f);
    let common_e = config.get_i64("common_e");
    if let Some(e) = common_e {
        if !(0..=65535).contains(&e) {
            return Err(Error::runtime(format!(
                "CONFIG common_e must be 0..=65535 (got {e})"
            )));
        }
    }
    let one = |v: Triple| Ok(vec![Value::Triple(v)]);
    match name {
        "MUL" => one(phi_core::t2::mul_array(
            triple(args, 0, name)?,
            triple(args, 1, name)?,
            m,
        )?),
        "SQUARE" => {
            let x = triple(args, 0, name)?;
            one(phi_core::t2::mul_array(x, x, m)?)
        }
        "ADD" | "SUB" => {
            let a = triple(args, 0, name)?;
            let b = triple(args, 1, name)?;
            if let Some(e) = common_e {
                one(phi_core::t2::add_common_array(
                    a,
                    b,
                    name == "SUB",
                    e as i32,
                    m,
                )?)
            } else {
                one(phi_core::t2::add_array(a, b, name == "SUB", &tabs, m)?)
            }
        }
        "DIV" => one(phi_core::t2::div_array(
            triple(args, 0, name)?,
            triple(args, 1, name)?,
            &tabs,
            m,
        )?),
        "T2IDX" => op_t2idx(args, config),
        "SELECT" => {
            let mask_v = args
                .first()
                .ok_or_else(|| Error::runtime("SELECT: missing mask"))?
                .stream("SELECT", "mask")?;
            let a = triple(args, 1, name)?;
            let b = triple(args, 2, name)?;
            one(select_t2(mask_v, a, b)?)
        }
        "GT" => Ok(vec![gt_t2(
            triple(args, 0, name)?,
            triple(args, 1, name)?,
            &tabs,
            m,
        )?]),
        "MATMUL" => one(phi_core::t2::matmul2_mt(
            triple(args, 0, name)?,
            triple(args, 1, name)?,
            &tabs,
            m,
            super::thread_budget(),
        )?),
        "BATCH_MATMUL" => one(phi_core::t2::batch_matmul(
            triple(args, 0, name)?,
            triple(args, 1, name)?,
            &tabs,
            m,
            super::thread_budget(),
        )?),
        "ROTARY" => {
            let x = triple(args, 0, name)?;
            let pos = args
                .get(1)
                .ok_or_else(|| Error::runtime("ROTARY: missing pos"))?
                .stream("ROTARY", "pos")?
                .as_i64("ROTARY")?;
            let posv: Vec<i64> = pos.iter().copied().collect();
            one(phi_core::t2::rotary(
                x,
                &posv,
                &tabs,
                m,
                config.get_f64_or("rope_base", 10000.0),
            )?)
        }
        "ARGMAX" => {
            let x = triple(args, 0, name)?;
            let axis = if args.len() > 1 {
                arg_i64(args, 1, name, "axis")?
            } else {
                -1
            };
            Ok(vec![Value::I64(phi_core::t2::argmax(x, axis)?)])
        }
        "LAYERNORM" => one(phi_core::t2::layernorm(
            triple(args, 0, name)?,
            triple(args, 1, name)?,
            triple(args, 2, name)?,
            &tabs,
            m,
            eps(config),
        )?),
        "RMSNORM" => one(phi_core::t2::rmsnorm(
            triple(args, 0, name)?,
            triple(args, 1, name)?,
            &tabs,
            m,
            eps(config),
        )?),
        "GELU" => one(phi_core::t2::gelu(triple(args, 0, name)?, &tabs, m)?),
        "SILU" => one(phi_core::t2::silu(triple(args, 0, name)?, &tabs, m)?),
        "SOFTMAX" | "SOFTMAX_WIDE" => one(phi_core::t2::softmax_mt(
            triple(args, 0, name)?,
            &tabs,
            m,
            super::thread_budget(),
        )?),
        "RELU" => one(phi_core::t2::relu_array(triple(args, 0, name)?)?),
        "CONV2D" => {
            let stride = arg_i64(args, 3, name, "stride")?;
            let pad = arg_i64(args, 4, name, "pad")?;
            one(phi_core::t2::conv2d_mt(
                triple(args, 0, name)?,
                triple(args, 1, name)?,
                triple(args, 2, name)?,
                stride,
                pad,
                &tabs,
                m,
                super::thread_budget(),
            )?)
        }
        "DECONV2D" => {
            let stride = arg_i64(args, 3, name, "stride")?;
            let pad = arg_i64(args, 4, name, "pad")?;
            one(phi_core::t2::deconv2d_mt(
                triple(args, 0, name)?,
                triple(args, 1, name)?,
                triple(args, 2, name)?,
                stride,
                pad,
                &tabs,
                m,
                super::thread_budget(),
            )?)
        }
        "RESIZE2D" => {
            let ho = arg_i64(args, 1, name, "ho")? as usize;
            let wo = arg_i64(args, 2, name, "wo")? as usize;
            let align = arg_i64(args, 3, name, "align")? != 0;
            one(phi_core::t2::resize2d(
                triple(args, 0, name)?,
                ho,
                wo,
                align,
                &tabs,
                m,
            )?)
        }
        "SLICE" => {
            let axis = arg_i64(args, 1, name, "axis")? as usize;
            let lo = arg_i64(args, 2, name, "lo")? as usize;
            let hi = arg_i64(args, 3, name, "hi")? as usize;
            one(phi_core::t2::slice2d(triple(args, 0, name)?, axis, lo, hi)?)
        }
        "RESHAPE2" => {
            let d0 = arg_i64(args, 1, name, "d0")? as usize;
            let d1 = arg_i64(args, 2, name, "d1")? as usize;
            one(phi_core::t2::reshape2(triple(args, 0, name)?, d0, d1)?)
        }
        "RESHAPE3" => {
            let d0 = arg_i64(args, 1, name, "d0")? as usize;
            let d1 = arg_i64(args, 2, name, "d1")? as usize;
            let d2 = arg_i64(args, 3, name, "d2")? as usize;
            one(phi_core::t2::reshape3(triple(args, 0, name)?, d0, d1, d2)?)
        }
        "TRANSPOSE" => one(transpose(triple(args, 0, name)?)?),
        "CONCAT" => {
            let axis = arg_i64(args, 2, name, "axis")?;
            one(concat(
                triple(args, 0, name)?,
                triple(args, 1, name)?,
                axis,
            )?)
        }
        // GATHER selects whole rows. The general reference copies all four
        // planes when the table carries a mantissa, so delegate rather than
        // dropping `m` here.
        "GATHER" => super::linalg::op_gather(args, config),
        other => Err(Error::unimplemented(format!(
            "T2: no non-FPU reference for {other} (supported: MUL, SQUARE, ADD, SUB, \
             MATMUL, LAYERNORM, GELU, SILU, SOFTMAX, SOFTMAX_WIDE, RELU, CONV2D, \
             DECONV2D, RESIZE2D, SLICE, RESHAPE2, RESHAPE3, TRANSPOSE, CONCAT, DIV, \
             GATHER, SELECT, GT, T2IDX)"
        ))),
    }
}

fn transpose(t: &Triple) -> Result<Triple> {
    let sh = t.shape();
    if sh.len() != 2 {
        return Err(Error::runtime("T2 TRANSPOSE needs 2-D"));
    }
    let (r, c) = (sh[0], sh[1]);
    let m = t.m.as_ref().expect("t2");
    let (ts, te, tm, tz) = (
        t.s.as_slice().unwrap(),
        t.e.as_slice().unwrap(),
        m.as_slice().unwrap(),
        t.z.as_slice().unwrap(),
    );
    let mut s = vec![1i8; r * c];
    let mut e = vec![0i32; r * c];
    let mut mv = vec![0i32; r * c];
    let mut z = vec![0u8; r * c];
    for i in 0..r {
        for j in 0..c {
            let src = i * c + j;
            let dst = j * r + i;
            s[dst] = ts[src];
            e[dst] = te[src];
            mv[dst] = tm[src];
            z[dst] = tz[src];
        }
    }
    Triple::from_vecs_opt(&[c, r], s, e, z, Some(mv))
}

fn concat(a: &Triple, b: &Triple, axis: i64) -> Result<Triple> {
    let ash = a.shape();
    let bsh = b.shape();
    if ash.len() != 2 || bsh.len() != 2 {
        return Err(Error::runtime("T2 CONCAT needs 2-D inputs"));
    }
    let (ar, ac) = (ash[0], ash[1]);
    let (br, bc) = (bsh[0], bsh[1]);
    let (rows, cols) = match axis {
        1 if ar == br => (ar, ac + bc),
        0 if ac == bc => (ar + br, ac),
        _ => {
            return Err(Error::runtime(
                "T2 CONCAT needs same rows on axis 1 or same width on axis 0",
            ))
        }
    };
    let n = rows * cols;
    let mut s = vec![1i8; n];
    let mut e = vec![0i32; n];
    let mut m = vec![0i32; n];
    let mut z = vec![0u8; n];
    {
        let (as_, ae_, am_, az_) = (
            a.s.as_slice().unwrap(),
            a.e.as_slice().unwrap(),
            a.m.as_ref().expect("t2").as_slice().unwrap(),
            a.z.as_slice().unwrap(),
        );
        let (bs_, be_, bm_, bz_) = (
            b.s.as_slice().unwrap(),
            b.e.as_slice().unwrap(),
            b.m.as_ref().expect("t2").as_slice().unwrap(),
            b.z.as_slice().unwrap(),
        );
        match axis {
            1 => {
                for i in 0..ar {
                    for j in 0..ac {
                        let src = i * ac + j;
                        let dst = i * cols + j;
                        s[dst] = as_[src];
                        e[dst] = ae_[src];
                        m[dst] = am_[src];
                        z[dst] = az_[src];
                    }
                    for j in 0..bc {
                        let src = i * bc + j;
                        let dst = i * cols + ac + j;
                        s[dst] = bs_[src];
                        e[dst] = be_[src];
                        m[dst] = bm_[src];
                        z[dst] = bz_[src];
                    }
                }
            }
            0 => {
                let an = ar * ac;
                let bn = br * bc;
                s[..an].copy_from_slice(&as_[..an]);
                e[..an].copy_from_slice(&ae_[..an]);
                m[..an].copy_from_slice(&am_[..an]);
                z[..an].copy_from_slice(&az_[..an]);
                s[an..an + bn].copy_from_slice(&bs_[..bn]);
                e[an..an + bn].copy_from_slice(&be_[..bn]);
                m[an..an + bn].copy_from_slice(&bm_[..bn]);
                z[an..an + bn].copy_from_slice(&bz_[..bn]);
            }
            _ => unreachable!(),
        }
    }
    Triple::from_vecs_opt(&[rows, cols], s, e, z, Some(m))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::value::Arg;
    use ndarray::{ArrayD, IxDyn};

    #[test]
    fn tables_are_shared_across_threads() {
        let a = tables_for(24);
        let b = std::thread::spawn(|| tables_for(24)).join().unwrap();
        assert!(std::sync::Arc::ptr_eq(&a, &b));
    }

    #[test]
    fn t2const_fills_the_requested_shape() {
        let mut cfg = Config::new();
        cfg.insert("t2", "24");
        let args = vec![Arg::Literal(1.0), Arg::Literal(2.0), Arg::Literal(3.0)];
        let out = op_t2const(&args, &cfg).unwrap();
        let Value::Triple(t) = &out[0] else {
            panic!("T2CONST must return a triple")
        };
        assert_eq!(t.s.shape(), &[2, 3]);
        let decoded = phi_core::t2::decode_array(t, 24).unwrap();
        for v in decoded.iter() {
            assert!((v - 1.0).abs() < 1e-6, "{v}");
        }
    }

    #[test]
    fn t2idx_finds_dense_indices() {
        let mut cfg = Config::new();
        cfg.insert("t2", "24");
        let a = ArrayD::from_shape_vec(IxDyn(&[2, 1]), vec![0.5, 0.75]).unwrap();
        let t = phi_core::t2::encode_array(&a, 24);
        let m = t.m.as_ref().unwrap();
        let codes: Vec<i64> = (0..2)
            .map(|i| pack_t2_code(t.s[[i, 0]], t.e[[i, 0]], m[[i, 0]], t.z[[i, 0]]))
            .collect();
        let codes_arr = ArrayD::from_shape_vec(IxDyn(&[2]), codes).unwrap();
        let args = vec![
            Arg::Stream(Value::Triple(t)),
            Arg::Stream(Value::I64(codes_arr)),
        ];
        let out = op_t2idx(&args, &cfg).unwrap();
        let Value::I64(v) = &out[0] else {
            panic!("T2IDX must return I64")
        };
        assert_eq!(v[[0]], 0);
        assert_eq!(v[[1]], 1);
    }

    fn t2_one(v: f64) -> Triple {
        let a = ArrayD::from_shape_vec(IxDyn(&[1]), vec![v]).unwrap();
        phi_core::t2::encode_array(&a, 24)
    }

    #[test]
    fn select_copies_the_mantissa_plane() {
        let cfg = Config::new();
        let a = t2_one(0.5);
        let b = t2_one(0.75);
        let mask = ArrayD::from_shape_vec(IxDyn(&[1]), vec![true]).unwrap();
        let out = select_t2(&Value::Bool(mask), &a, &b).unwrap();
        assert_eq!(out.m.as_ref().unwrap()[[0]], a.m.as_ref().unwrap()[[0]]);
        let decoded = phi_core::t2::decode_array(&out, 24).unwrap();
        assert!((decoded[[0]] - 0.5).abs() < 1e-6);

        let mask = ArrayD::from_shape_vec(IxDyn(&[1]), vec![false]).unwrap();
        let out = select_t2(&Value::Bool(mask), &a, &b).unwrap();
        assert_eq!(out.m.as_ref().unwrap()[[0]], b.m.as_ref().unwrap()[[0]]);
        let decoded = phi_core::t2::decode_array(&out, 24).unwrap();
        assert!((decoded[[0]] - 0.75).abs() < 1e-6);
    }

    #[test]
    fn gt_matches_numeric_order_across_exponents() {
        let tabs = tables_for(24);
        let vals = [
            0.0, 1e-6, 0.01, 0.1, 0.5, 0.9, 1.0, 1.4, 2.0, 10.0, 1e3, -1e-6, -0.1, -0.5, -2.0,
            -10.0,
        ];
        for &x in &vals {
            for &y in &vals {
                let out = gt_t2(&t2_one(x), &t2_one(y), &tabs, 24).unwrap();
                let Value::I64(gt) = out else {
                    panic!("GT must return I64")
                };
                let want = (x > y) as i64;
                assert_eq!(gt[[0]], want, "GT({x},{y})");
            }
        }
    }
}
