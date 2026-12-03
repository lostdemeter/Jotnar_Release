//! Portable JSON payloads for the CLI and differential tests.
//!
//! Format:
//! ```json
//! {
//!   "streams": {
//!     "x": {"kind": "F64", "shape": [2, 3], "data": [...]},
//!     "t": {"kind": "T", "shape": [2, 3], "s": [...], "e": [...], "z": [...]}
//!   }
//! }
//! ```
//!
//! Kinds: `F64`, `F32`, `I64`, `U8`, `Bool`, `T`. Integer data is carried as
//! JSON numbers; values above 2^53 are not exactly representable in JSON, so
//! large int64 fixtures should use the Python helper's string form (accepted
//! here) or stay within the exact range.

use std::collections::BTreeMap;
use std::path::Path;

use ndarray::ArrayD;
use serde_json::{json, Value as Json};

use crate::error::{Error, Result};
use crate::value::{Triple, Value};

pub type Feeds = BTreeMap<String, Value>;

fn num_i64(v: &Json, what: &str) -> Result<i64> {
    if let Some(n) = v.as_i64() {
        return Ok(n);
    }
    if let Some(s) = v.as_str() {
        return s
            .parse::<i64>()
            .map_err(|e| Error::runtime(format!("{what}: bad int {s}: {e}")));
    }
    if let Some(f) = v.as_f64() {
        return Ok(f as i64);
    }
    Err(Error::runtime(format!("{what}: expected an integer")))
}

fn num_f64(v: &Json, what: &str) -> Result<f64> {
    v.as_f64()
        .or_else(|| v.as_str().and_then(|s| s.parse().ok()))
        .ok_or_else(|| Error::runtime(format!("{what}: expected a number")))
}

fn shape_of(v: &Json) -> Result<Vec<usize>> {
    let arr = v
        .get("shape")
        .and_then(|s| s.as_array())
        .ok_or_else(|| Error::runtime("payload stream needs a shape array"))?;
    arr.iter()
        .map(|d| {
            d.as_u64()
                .map(|x| x as usize)
                .ok_or_else(|| Error::runtime("shape dims must be non-negative integers"))
        })
        .collect()
}

fn data_of<'a>(v: &'a Json, key: &str) -> Result<&'a Vec<Json>> {
    v.get(key)
        .and_then(|d| d.as_array())
        .ok_or_else(|| Error::runtime(format!("payload stream needs '{key}' array")))
}

fn decode_stream(v: &Json, name: &str) -> Result<Value> {
    if v.is_null() {
        return Ok(Value::None);
    }
    let kind = v
        .get("kind")
        .and_then(|k| k.as_str())
        .ok_or_else(|| Error::runtime(format!("stream '{name}': missing kind")))?;
    let shape = shape_of(v)?;
    let expected: usize = shape.iter().product();
    match kind {
        "T" => {
            let s: Vec<i8> = data_of(v, "s")?
                .iter()
                .map(|x| num_i64(x, "T.s").map(|v| v as i8))
                .collect::<Result<_>>()?;
            let e: Vec<i32> = data_of(v, "e")?
                .iter()
                .map(|x| num_i64(x, "T.e").map(|v| v as i32))
                .collect::<Result<_>>()?;
            let z: Vec<u8> = data_of(v, "z")?
                .iter()
                .map(|x| num_i64(x, "T.z").map(|v| v as u8))
                .collect::<Result<_>>()?;
            if s.len() != expected || e.len() != expected || z.len() != expected {
                return Err(Error::runtime(format!(
                    "stream '{name}': T planes do not match shape {shape:?}"
                )));
            }
            // Optional T2 mantissa plane; its presence selects the phi-float
            // format for this stream. Kept under kind "T" so frozen T
            // payloads and listings are byte-compatible.
            let m = match v.get("m") {
                Some(arr) => {
                    let arr = arr.as_array().ok_or_else(|| {
                        Error::runtime(format!("stream '{name}': T.m must be an array"))
                    })?;
                    let mv: Vec<i32> = arr
                        .iter()
                        .map(|x| num_i64(x, "T.m").map(|v| v as i32))
                        .collect::<Result<_>>()?;
                    if mv.len() != expected {
                        return Err(Error::runtime(format!(
                            "stream '{name}': T.m does not match shape {shape:?}"
                        )));
                    }
                    Some(mv)
                }
                None => None,
            };
            Ok(Value::Triple(Triple::from_vecs_opt(&shape, s, e, z, m)?))
        }
        "F64" | "F" => {
            let d: Vec<f64> = data_of(v, "data")?
                .iter()
                .map(|x| num_f64(x, "F64.data"))
                .collect::<Result<_>>()?;
            Ok(Value::F64(crate::value::array_from_vec(&shape, d)?))
        }
        "F32" => {
            let d: Vec<f32> = data_of(v, "data")?
                .iter()
                .map(|x| num_f64(x, "F32.data").map(|v| v as f32))
                .collect::<Result<_>>()?;
            Ok(Value::F32(crate::value::array_from_vec(&shape, d)?))
        }
        "I64" | "I" => {
            let d: Vec<i64> = data_of(v, "data")?
                .iter()
                .map(|x| num_i64(x, "I64.data"))
                .collect::<Result<_>>()?;
            Ok(Value::I64(crate::value::array_from_vec(&shape, d)?))
        }
        "U8" => {
            let d: Vec<u8> = data_of(v, "data")?
                .iter()
                .map(|x| num_i64(x, "U8.data").map(|v| v as u8))
                .collect::<Result<_>>()?;
            Ok(Value::U8(crate::value::array_from_vec(&shape, d)?))
        }
        "Bool" => {
            let d: Vec<bool> = data_of(v, "data")?
                .iter()
                .map(|x| {
                    x.as_bool()
                        .ok_or_else(|| Error::runtime("Bool.data entries must be true/false"))
                })
                .collect::<Result<_>>()?;
            Ok(Value::Bool(crate::value::array_from_vec(&shape, d)?))
        }
        "None" => Ok(Value::None),
        other => Err(Error::runtime(format!(
            "stream '{name}': unknown kind '{other}'"
        ))),
    }
}

pub fn feeds_from_json(v: &Json) -> Result<Feeds> {
    let obj = v
        .get("streams")
        .and_then(|s| s.as_object())
        .ok_or_else(|| Error::runtime("payload needs a 'streams' object"))?;
    let mut feeds = BTreeMap::new();
    for (name, sv) in obj {
        feeds.insert(name.clone(), decode_stream(sv, name)?);
    }
    Ok(feeds)
}

/// Decode a binary payload body.
///
/// The metadata is a JSON object with a `streams` map. Each stream declares
/// `kind`, `shape`, `off`, and `bytes`; the raw values follow as little-endian
/// bytes in the supplied body. This is the frame path for streaming workloads:
/// it avoids expanding a 640x360 image into JSON on every frame.
pub fn feeds_from_binary(meta: &Json, bytes: &[u8]) -> Result<Feeds> {
    let obj = meta
        .get("streams")
        .and_then(|s| s.as_object())
        .ok_or_else(|| Error::runtime("binary payload needs a 'streams' object"))?;
    let mut feeds = BTreeMap::new();
    for (name, sv) in obj {
        let kind = sv
            .get("kind")
            .and_then(|k| k.as_str())
            .ok_or_else(|| Error::runtime(format!("stream '{name}': missing kind")))?;
        let shape = shape_of(sv)?;
        let values: usize = shape.iter().product();
        let width = match kind {
            "F32" => 4,
            "F64" | "I64" => 8,
            "U8" | "Bool" => 1,
            other => {
                return Err(Error::runtime(format!(
                    "stream '{name}': binary kind '{other}' is not supported"
                )))
            }
        };
        let len = sv
            .get("bytes")
            .and_then(|x| x.as_u64())
            .ok_or_else(|| Error::runtime(format!("stream '{name}': missing bytes")))?
            as usize;
        let expected = values
            .checked_mul(width)
            .ok_or_else(|| Error::runtime(format!("stream '{name}': byte count overflows")))?;
        if len != expected {
            return Err(Error::runtime(format!(
                "stream '{name}': shape {shape:?} needs {expected} bytes, header says {len}"
            )));
        }
        let off = sv.get("off").and_then(|x| x.as_u64()).unwrap_or(0) as usize;
        let end = off
            .checked_add(len)
            .ok_or_else(|| Error::runtime(format!("stream '{name}': range overflows")))?;
        if end > bytes.len() {
            return Err(Error::runtime(format!(
                "stream '{name}': range {off}..{end} exceeds body {}",
                bytes.len()
            )));
        }
        let slice = &bytes[off..end];
        let value = match kind {
            "F32" => {
                let data = slice
                    .chunks_exact(4)
                    .map(|c| {
                        let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                        if !v.is_finite() {
                            return Err(Error::runtime(format!(
                                "stream '{name}' contains NaN or infinity"
                            )));
                        }
                        Ok(v)
                    })
                    .collect::<Result<Vec<_>>>()?;
                Value::F32(crate::value::array_from_vec(&shape, data)?)
            }
            "F64" => {
                let data = slice
                    .chunks_exact(8)
                    .map(|c| {
                        let v =
                            f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
                        if !v.is_finite() {
                            return Err(Error::runtime(format!(
                                "stream '{name}' contains NaN or infinity"
                            )));
                        }
                        Ok(v)
                    })
                    .collect::<Result<Vec<_>>>()?;
                Value::F64(crate::value::array_from_vec(&shape, data)?)
            }
            "I64" => {
                let data = slice
                    .chunks_exact(8)
                    .map(|c| i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
                    .collect::<Vec<_>>();
                Value::I64(crate::value::array_from_vec(&shape, data)?)
            }
            "U8" => Value::U8(crate::value::array_from_vec(&shape, slice.to_vec())?),
            "Bool" => Value::Bool(crate::value::array_from_vec(
                &shape,
                slice.iter().map(|b| *b != 0).collect(),
            )?),
            other => {
                return Err(Error::runtime(format!(
                    "stream '{name}': binary kind '{other}' is not supported"
                )))
            }
        };
        feeds.insert(name.clone(), value);
    }
    Ok(feeds)
}

/// Shape-only payload for `jotnar build`/`emit-*`: no data arrays are read,
/// zero-valued streams are created from the declared shapes.
pub fn feeds_from_json_shapes(v: &Json) -> Result<Feeds> {
    let obj = v
        .get("streams")
        .and_then(|s| s.as_object())
        .ok_or_else(|| Error::runtime("payload needs a 'streams' object"))?;
    let mut feeds = BTreeMap::new();
    for (name, sv) in obj {
        let kind = sv
            .get("kind")
            .and_then(|k| k.as_str())
            .ok_or_else(|| Error::runtime(format!("stream '{name}': missing kind")))?;
        let shape = shape_of(sv)?;
        let val = match kind {
            "F64" | "F" => Value::F64(ArrayD::zeros(ndarray::IxDyn(&shape))),
            "F32" => Value::F32(ArrayD::zeros(ndarray::IxDyn(&shape))),
            "I64" | "I" => {
                let expected: usize = shape.iter().product();
                let vals: Vec<i64> = match sv.get("data") {
                    Some(d) => d
                        .as_array()
                        .ok_or_else(|| {
                            Error::runtime(format!("stream '{name}': data must be an array"))
                        })?
                        .iter()
                        .map(|x| num_i64(x, "I64.data"))
                        .collect::<Result<_>>()?,
                    None => vec![0; expected],
                };
                if vals.len() != expected {
                    return Err(Error::runtime(format!(
                        "stream '{name}': I64 data does not match shape {shape:?}"
                    )));
                }
                Value::I64(crate::value::array_from_vec(&shape, vals)?)
            }
            "U8" => Value::U8(ArrayD::zeros(ndarray::IxDyn(&shape))),
            "Bool" => Value::Bool(ArrayD::from_elem(ndarray::IxDyn(&shape), false)),
            "T" => {
                let n: usize = shape.iter().product();
                Value::Triple(
                    Triple::from_vecs(&shape, vec![1i8; n], vec![0i32; n], vec![0u8; n])
                        .map_err(|e| Error::runtime(format!("stream '{name}': {e}")))?,
                )
            }
            other => {
                return Err(Error::runtime(format!(
                    "stream '{name}': unknown kind '{other}'"
                )))
            }
        };
        feeds.insert(name.clone(), val);
    }
    Ok(feeds)
}

pub fn read_payload_shapes(path: &Path) -> Result<Feeds> {
    let text = std::fs::read_to_string(path)?;
    let v: Json = serde_json::from_str(&text)?;
    feeds_from_json_shapes(&v)
}

pub fn read_payload(path: &Path) -> Result<Feeds> {
    let text = std::fs::read_to_string(path)?;
    let v: Json = serde_json::from_str(&text)?;
    feeds_from_json(&v)
}

/// Read a host-driven `repeat()` sequence:
/// `{"iterations": [{"streams": {...}}, ...]}`.
pub fn read_sequence(path: &Path) -> Result<Vec<Feeds>> {
    let text = std::fs::read_to_string(path)?;
    let v: Json = serde_json::from_str(&text)?;
    let its = v
        .get("iterations")
        .and_then(|x| x.as_array())
        .ok_or_else(|| Error::runtime("repeat payload needs an 'iterations' array"))?;
    its.iter().map(feeds_from_json).collect()
}

fn arr_json<T, F>(a: &ArrayD<T>, mut f: F) -> Json
where
    F: FnMut(&T) -> Json,
{
    Json::Array(a.iter().map(&mut f).collect())
}

pub fn value_to_json(v: &Value) -> Result<Json> {
    match v {
        Value::F64(a) => Ok(json!({
            "kind": "F64",
            "shape": a.shape(),
            "data": arr_json(a, |x| json!(x)),
        })),
        Value::F32(a) => Ok(json!({
            "kind": "F32",
            "shape": a.shape(),
            "data": arr_json(a, |x| json!(x)),
        })),
        Value::I64(a) => Ok(json!({
            "kind": "I64",
            "shape": a.shape(),
            "data": arr_json(a, |x| json!(x.to_string())),
        })),
        Value::U8(a) => Ok(json!({
            "kind": "U8",
            "shape": a.shape(),
            "data": arr_json(a, |x| json!(x)),
        })),
        Value::Bool(a) => Ok(json!({
            "kind": "Bool",
            "shape": a.shape(),
            "data": arr_json(a, |x| json!(x)),
        })),
        Value::Triple(t) => {
            let mut obj = serde_json::Map::new();
            obj.insert("kind".into(), json!("T"));
            obj.insert("shape".into(), json!(t.shape()));
            obj.insert("s".into(), arr_json(&t.s, |x| json!(x)));
            obj.insert("e".into(), arr_json(&t.e, |x| json!(x)));
            obj.insert("z".into(), arr_json(&t.z, |x| json!(x)));
            if let Some(m) = &t.m {
                obj.insert("m".into(), arr_json(m, |x| json!(x)));
            }
            Ok(Json::Object(obj))
        }
        Value::None => Ok(Json::Null),
    }
}

pub fn feeds_to_json(feeds: &Feeds, outputs: Option<&[String]>) -> Result<Json> {
    let mut map = serde_json::Map::new();
    match outputs {
        Some(names) => {
            for name in names {
                let v = feeds
                    .get(name)
                    .ok_or_else(|| Error::runtime(format!("missing output '{name}'")))?;
                map.insert(name.clone(), value_to_json(v)?);
            }
        }
        None => {
            for (k, v) in feeds {
                map.insert(k.clone(), value_to_json(v)?);
            }
        }
    }
    Ok(Json::Object(
        [("streams".to_string(), Json::Object(map))]
            .into_iter()
            .collect(),
    ))
}

/// A small helper used by tests and callers that build payloads in Rust.
pub fn value_from_parts(kind: &str, shape: &[usize], data: &[f64]) -> Result<Value> {
    match kind {
        "F64" => Ok(Value::F64(crate::value::array_from_vec(
            shape,
            data.to_vec(),
        )?)),
        "F32" => Ok(Value::F32(crate::value::array_from_vec(
            shape,
            data.iter().map(|v| *v as f32).collect(),
        )?)),
        "I64" => Ok(Value::I64(crate::value::array_from_vec(
            shape,
            data.iter().map(|v| *v as i64).collect(),
        )?)),
        other => Err(Error::runtime(format!("unknown helper kind {other}"))),
    }
}

#[cfg(test)]
mod binary_payload_tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn binary_f32_round_trip() {
        let meta = json!({
            "streams": {
                "X": {"kind": "F32", "shape": [2, 2], "off": 0, "bytes": 16}
            }
        });
        let mut bytes = Vec::new();
        for v in [1.0f32, 2.0, 3.0, 4.0] {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        let feeds = feeds_from_binary(&meta, &bytes).unwrap();
        match feeds.get("X").unwrap() {
            Value::F32(a) => assert_eq!(a.shape(), &[2, 2]),
            other => panic!("expected F32, got {other:?}"),
        }
    }

    #[test]
    fn binary_rejects_wrong_length_and_bad_floats() {
        let meta = json!({
            "streams": {"X": {"kind": "F32", "shape": [2], "bytes": 8}}
        });
        assert!(feeds_from_binary(&meta, &[0u8; 4]).is_err());
        let mut nan = Vec::new();
        nan.extend_from_slice(&f32::NAN.to_le_bytes());
        nan.extend_from_slice(&0.0f32.to_le_bytes());
        assert!(feeds_from_binary(&meta, &nan).is_err());
    }

    #[test]
    fn binary_u8_and_offset() {
        let meta = json!({
            "streams": {"X": {"kind": "U8", "shape": [3], "off": 2, "bytes": 3}}
        });
        let feeds = feeds_from_binary(&meta, &[9, 9, 1, 2, 255]).unwrap();
        match feeds.get("X").unwrap() {
            Value::U8(a) => assert_eq!(a.iter().copied().collect::<Vec<_>>(), vec![1, 2, 255]),
            other => panic!("expected U8, got {other:?}"),
        }
    }
}
