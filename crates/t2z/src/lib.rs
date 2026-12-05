//! Direct reader for T2Z1 geometric model containers.
//!
//! A T2Z1 file stores one or more T2 tensors as a per-tensor dictionary plus a
//! packed index stream (fixed-width or static rANS). This reader decodes those
//! streams back to the canonical `s/e/m/z` planes and can materialize a layer
//! in the same on-disk layout the compiled Jotnar listings already consume.
//!
//! The container is a storage codec. Decoding does not requantize and does not
//! change the four integer planes.

use std::fs::{self, File};
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};

use memmap2::Mmap;
use serde::Deserialize;
use sha2::{Digest, Sha256};

pub const MAGIC: &[u8; 4] = b"T2Z1";
pub const FOOTER_LEN: usize = 32;
const RANS_MAGIC: &[u8; 4] = b"RANS";
const RANS_TOT: u32 = 1 << 16;
const RANS_L: u32 = 1 << 23;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
    #[error("json: {0}")]
    Json(#[from] serde_json::Error),
    #[error("bad container: {0}")]
    Bad(String),
    #[error("tensor {tensor}: {message}")]
    Tensor { tensor: String, message: String },
}

pub type Result<T> = std::result::Result<T, Error>;

#[derive(Debug, Clone, Deserialize)]
pub struct Header {
    pub format: String,
    #[serde(default)]
    pub k: u32,
    #[serde(default)]
    pub bias: i64,
    #[serde(default)]
    pub m_bits: i64,
    #[serde(default)]
    pub data_len: u64,
    #[serde(default)]
    pub codec: String,
    #[serde(default)]
    pub graphs: Vec<GraphMeta>,
    #[serde(default)]
    pub tensors: Vec<TensorMeta>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct GraphMeta {
    pub name: String,
    pub rel: u64,
    pub len: u64,
    #[serde(default)]
    pub sha256: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct PlaneHash {
    #[serde(default)]
    pub s: String,
    #[serde(default)]
    pub e: String,
    #[serde(default)]
    pub m: String,
    #[serde(default)]
    pub z: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct TensorMeta {
    #[serde(default)]
    pub dir: String,
    pub name: String,
    #[serde(default)]
    pub key: String,
    #[serde(default)]
    pub codec: String,
    #[serde(default)]
    pub shape: Vec<usize>,
    pub n: usize,
    #[serde(default)]
    pub k: usize,
    #[serde(default)]
    pub bits: u32,
    #[serde(default)]
    pub entropy: String,
    #[serde(default)]
    pub dict_rel: u64,
    #[serde(default)]
    pub dict_len: u64,
    #[serde(default)]
    pub stream_rel: u64,
    #[serde(default)]
    pub stream_len: u64,
    #[serde(default)]
    pub plane_sha256: Option<PlaneHash>,
}

impl TensorMeta {
    pub fn key(&self) -> &str {
        if self.key.is_empty() {
            &self.name
        } else {
            &self.key
        }
    }

    pub fn is_t2(&self) -> bool {
        self.codec.is_empty() || self.codec == "t2"
    }
}

#[derive(Debug, Clone)]
pub struct Planes {
    pub s: Vec<i8>,
    pub e: Vec<u16>,
    pub m: Vec<i32>,
    pub z: Vec<u8>,
}

impl Planes {
    pub fn len(&self) -> usize {
        self.s.len()
    }

    pub fn is_empty(&self) -> bool {
        self.s.is_empty()
    }

    pub fn hashes(&self) -> PlaneHashes {
        PlaneHashes {
            s: hex_digest(&self.s.iter().map(|v| *v as u8).collect::<Vec<_>>()),
            e: hex_digest(
                &self
                    .e
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            ),
            m: hex_digest(
                &self
                    .m
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            ),
            z: hex_digest(&self.z),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlaneHashes {
    pub s: String,
    pub e: String,
    pub m: String,
    pub z: String,
}

#[derive(Debug, Clone)]
pub struct ExtractReport {
    pub dir: String,
    pub tensors: usize,
    pub params: usize,
    pub bytes: u64,
}

pub struct Container {
    mmap: Mmap,
    header: Header,
    data_start: usize,
}

impl Container {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let file = File::open(path)?;
        let mmap = unsafe { Mmap::map(&file)? };
        if mmap.len() < 8 + FOOTER_LEN {
            return Err(Error::Bad(format!(
                "{}: file is too short for a T2Z1 container",
                path.display()
            )));
        }
        if &mmap[0..4] != MAGIC {
            return Err(Error::Bad(format!("{}: bad magic", path.display())));
        }
        let hlen = u32::from_le_bytes(mmap[4..8].try_into().expect("4 bytes")) as usize;
        let data_start = 8usize
            .checked_add(hlen)
            .ok_or_else(|| Error::Bad("header length overflow".into()))?;
        if data_start > mmap.len().saturating_sub(FOOTER_LEN) {
            return Err(Error::Bad(format!(
                "{}: header length {hlen} exceeds file size",
                path.display()
            )));
        }
        let header: Header = serde_json::from_slice(&mmap[8..data_start])?;
        if header.format != "t2z/1" {
            return Err(Error::Bad(format!(
                "{}: unsupported format {}",
                path.display(),
                header.format
            )));
        }
        let data_len = usize::try_from(header.data_len)
            .map_err(|_| Error::Bad("data_len does not fit usize".into()))?;
        if data_start + data_len > mmap.len().saturating_sub(FOOTER_LEN) {
            return Err(Error::Bad(format!(
                "{}: data section exceeds file size",
                path.display()
            )));
        }
        Ok(Self {
            mmap,
            header,
            data_start,
        })
    }

    pub fn header(&self) -> &Header {
        &self.header
    }

    pub fn graphs(&self) -> &[GraphMeta] {
        &self.header.graphs
    }

    pub fn tensors(&self) -> &[TensorMeta] {
        &self.header.tensors
    }

    pub fn tensor(&self, key_or_name: &str) -> Option<&TensorMeta> {
        self.header
            .tensors
            .iter()
            .find(|t| t.key() == key_or_name || t.name == key_or_name)
    }

    pub fn dir_tensors<'a>(&'a self, dir: &'a str) -> impl Iterator<Item = &'a TensorMeta> + 'a {
        self.header.tensors.iter().filter(move |t| t.dir == dir)
    }

    pub fn data(&self) -> &[u8] {
        &self.mmap[self.data_start..self.data_start + self.header.data_len as usize]
    }

    pub fn graph_bytes(&self, graph: &GraphMeta) -> Result<&[u8]> {
        self.range(graph.rel, graph.len)
    }

    fn range(&self, rel: u64, len: u64) -> Result<&[u8]> {
        let rel = usize::try_from(rel).map_err(|_| Error::Bad("offset overflow".into()))?;
        let len = usize::try_from(len).map_err(|_| Error::Bad("length overflow".into()))?;
        let end = rel
            .checked_add(len)
            .ok_or_else(|| Error::Bad("range overflow".into()))?;
        let data = self.data();
        if end > data.len() {
            return Err(Error::Bad(format!(
                "range {rel}..{end} exceeds data section {}",
                data.len()
            )));
        }
        Ok(&data[rel..end])
    }

    /// Verify the container footer (sha256 over every byte before it).
    pub fn verify_footer(&self) -> Result<bool> {
        let end = self.mmap.len() - FOOTER_LEN;
        let mut h = Sha256::new();
        h.update(&self.mmap[..end]);
        let got = h.finalize();
        Ok(got.as_slice() == &self.mmap[end..])
    }

    /// Decode one tensor back to its four canonical planes.
    pub fn read_planes(&self, meta: &TensorMeta) -> Result<Planes> {
        if !meta.is_t2() {
            return Err(tensor_err(
                meta,
                format!("codec {:?} is not T2", meta.codec),
            ));
        }
        let k = meta.k;
        if k == 0 {
            return Err(tensor_err(meta, "empty dictionary"));
        }
        let dict = self.range(meta.dict_rel, meta.dict_len)?;
        if dict.len() < 8 * k {
            return Err(tensor_err(
                meta,
                format!("dictionary is {} bytes, need {}", dict.len(), 8 * k),
            ));
        }
        let ds = &dict[..k];
        let de = &dict[k..3 * k];
        let dm = &dict[3 * k..7 * k];
        let dz = &dict[7 * k..8 * k];

        let indices = self.read_indices(meta)?;
        if indices.len() != meta.n {
            return Err(tensor_err(
                meta,
                format!("decoded {} indices, want {}", indices.len(), meta.n),
            ));
        }

        let mut s = Vec::with_capacity(meta.n);
        let mut e = Vec::with_capacity(meta.n);
        let mut m = Vec::with_capacity(meta.n);
        let mut z = Vec::with_capacity(meta.n);
        for &idx in &indices {
            let idx = idx as usize;
            if idx >= k {
                return Err(tensor_err(
                    meta,
                    format!("index {idx} outside dictionary of {k}"),
                ));
            }
            s.push(ds[idx] as i8);
            e.push(u16::from_le_bytes([de[2 * idx], de[2 * idx + 1]]));
            m.push(i32::from_le_bytes([
                dm[4 * idx],
                dm[4 * idx + 1],
                dm[4 * idx + 2],
                dm[4 * idx + 3],
            ]));
            z.push(dz[idx]);
        }
        Ok(Planes { s, e, m, z })
    }

    fn read_indices(&self, meta: &TensorMeta) -> Result<Vec<u16>> {
        let stream = self.range(meta.stream_rel, meta.stream_len)?;
        if meta.entropy == "rans" {
            rans_decode(stream, meta.n, meta.k).map_err(|m| tensor_err(meta, m))
        } else {
            unpack_indices(stream, meta.n, meta.bits).map_err(|m| tensor_err(meta, m))
        }
    }

    /// Decode and check the four plane hashes stored in the header.
    pub fn verify_tensor(&self, meta: &TensorMeta) -> Result<PlaneHashes> {
        let planes = self.read_planes(meta)?;
        let got = planes.hashes();
        if let Some(want) = &meta.plane_sha256 {
            if got.s != want.s || got.e != want.e || got.m != want.m || got.z != want.z {
                return Err(tensor_err(
                    meta,
                    format!(
                        "plane hash mismatch: got s={} e={} m={} z={}",
                        got.s, got.e, got.m, got.z
                    ),
                ));
            }
        }
        Ok(got)
    }

    /// Materialize every tensor in `dir` into `out` in the cache plane layout:
    /// `NAME.s.bin` (1-bit packed), `NAME.e.bin` (u16 LE), `NAME.m.bin`
    /// (i32 LE), `NAME.z.bin` (1-bit packed).
    pub fn extract_dir(&self, dir: &str, out: impl AsRef<Path>) -> Result<ExtractReport> {
        let out = out.as_ref();
        fs::create_dir_all(out)?;
        let metas: Vec<&TensorMeta> = self.dir_tensors(dir).collect();
        if metas.is_empty() {
            return Err(Error::Bad(format!("no tensors for directory {dir:?}")));
        }
        let mut params = 0usize;
        let mut bytes = 0u64;
        for meta in metas.iter() {
            let planes = self.read_planes(meta)?;
            params += planes.len();
            bytes += write_planes(out, &meta.name, &planes)?;
        }
        Ok(ExtractReport {
            dir: dir.to_string(),
            tensors: metas.len(),
            params,
            bytes,
        })
    }

    /// Write the four planes for all tensors in `dir` to `out`, verifying each
    /// tensor's plane hashes first.
    pub fn extract_dir_verified(&self, dir: &str, out: impl AsRef<Path>) -> Result<ExtractReport> {
        let out = out.as_ref();
        fs::create_dir_all(out)?;
        let metas: Vec<&TensorMeta> = self.dir_tensors(dir).collect();
        if metas.is_empty() {
            return Err(Error::Bad(format!("no tensors for directory {dir:?}")));
        }
        let mut params = 0usize;
        let mut bytes = 0u64;
        for meta in metas.iter() {
            let planes = self.read_planes(meta)?;
            if let Some(want) = &meta.plane_sha256 {
                let got = planes.hashes();
                if got.s != want.s || got.e != want.e || got.m != want.m || got.z != want.z {
                    return Err(tensor_err(meta, "plane hash mismatch"));
                }
            }
            params += planes.len();
            bytes += write_planes(out, &meta.name, &planes)?;
        }
        Ok(ExtractReport {
            dir: dir.to_string(),
            tensors: metas.len(),
            params,
            bytes,
        })
    }

    /// Write the embedded graph blobs to `out`.
    pub fn extract_graphs(&self, out: impl AsRef<Path>) -> Result<usize> {
        let out = out.as_ref();
        fs::create_dir_all(out)?;
        for graph in &self.header.graphs {
            let bytes = self.graph_bytes(graph)?;
            fs::write(out.join(&graph.name), bytes)?;
        }
        Ok(self.header.graphs.len())
    }
}

fn tensor_err(meta: &TensorMeta, message: impl Into<String>) -> Error {
    Error::Tensor {
        tensor: meta.key().to_string(),
        message: message.into(),
    }
}

fn write_planes(out: &Path, name: &str, planes: &Planes) -> Result<u64> {
    let n = planes.len();
    let mut total = 0u64;

    let s = pack_sign(&planes.s);
    let z = pack_bits(&planes.z);
    for (ext, bytes) in [("s", s.as_slice()), ("z", z.as_slice())] {
        let path = out.join(format!("{name}.{ext}.bin"));
        fs::write(&path, bytes)?;
        total += bytes.len() as u64;
    }

    let path = out.join(format!("{name}.e.bin"));
    let mut f = BufWriter::new(File::create(&path)?);
    for chunk in planes.e.chunks(4096) {
        let mut buf = Vec::with_capacity(chunk.len() * 2);
        for v in chunk {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        f.write_all(&buf)?;
    }
    f.flush()?;
    total += (n * 2) as u64;

    let path = out.join(format!("{name}.m.bin"));
    let mut f = BufWriter::new(File::create(&path)?);
    for chunk in planes.m.chunks(4096) {
        let mut buf = Vec::with_capacity(chunk.len() * 4);
        for v in chunk {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        f.write_all(&buf)?;
    }
    f.flush()?;
    total += (n * 4) as u64;

    Ok(total)
}

fn pack_sign(values: &[i8]) -> Vec<u8> {
    let mut out = vec![0u8; (values.len() + 7) / 8];
    for (i, v) in values.iter().enumerate() {
        if *v > 0 {
            out[i / 8] |= 1 << (i % 8);
        }
    }
    out
}

fn pack_bits(values: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; (values.len() + 7) / 8];
    for (i, v) in values.iter().enumerate() {
        if *v != 0 {
            out[i / 8] |= 1 << (i % 8);
        }
    }
    out
}

fn hex_digest(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    h.finalize()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect::<String>()
}

fn unpack_indices(stream: &[u8], n: usize, bits: u32) -> std::result::Result<Vec<u16>, String> {
    if bits == 16 {
        if stream.len() < n * 2 {
            return Err(format!(
                "16-bit stream is {} bytes, need {}",
                stream.len(),
                n * 2
            ));
        }
        return Ok(stream[..n * 2]
            .chunks_exact(2)
            .map(|b| u16::from_le_bytes([b[0], b[1]]))
            .collect());
    }
    if bits == 0 || bits > 16 {
        return Err(format!("unsupported fixed index width {bits}"));
    }
    let need = (n * bits as usize + 7) / 8;
    if stream.len() < need {
        return Err(format!("bit stream is {} bytes, need {need}", stream.len()));
    }
    let mask = (1u32 << bits) - 1;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let bit = i * bits as usize;
        let byte = bit / 8;
        let shift = bit % 8;
        let span = (shift + bits as usize + 7) / 8;
        let mut word = 0u32;
        for b in 0..span {
            word |= (stream[byte + b] as u32) << (8 * b);
        }
        out.push(((word >> shift) & mask) as u16);
    }
    Ok(out)
}

/// Decode the static rANS stream used by T2Z1's `rans` entropy mode.
///
/// Layout: `RANS`, u32 K, u64 N, u32 freq[K], payload. The decoder mirrors the
/// C reference (`rans.c`) byte for byte.
fn rans_decode(
    stream: &[u8],
    n: usize,
    expected_k: usize,
) -> std::result::Result<Vec<u16>, String> {
    if stream.len() < 16 {
        return Err("rANS stream is too short".into());
    }
    if &stream[0..4] != RANS_MAGIC {
        return Err("rANS bad magic".into());
    }
    let k = u32::from_le_bytes(stream[4..8].try_into().expect("4 bytes")) as usize;
    let count = u64::from_le_bytes(stream[8..16].try_into().expect("8 bytes")) as usize;
    if k == 0 || k > RANS_TOT as usize {
        return Err(format!("rANS bad K={k}"));
    }
    if k != expected_k {
        return Err(format!(
            "rANS K={k} does not match dictionary K={expected_k}"
        ));
    }
    if count != n {
        return Err(format!("rANS N={count} does not match tensor n={n}"));
    }
    let freq_end = 16usize
        .checked_add(4 * k)
        .ok_or_else(|| "rANS frequency table overflow".to_string())?;
    if freq_end > stream.len() {
        return Err("rANS short frequency table".into());
    }
    let mut freq = Vec::with_capacity(k);
    let mut sum = 0u32;
    for i in 0..k {
        let off = 16 + 4 * i;
        let f = u32::from_le_bytes(stream[off..off + 4].try_into().expect("4 bytes"));
        sum = sum.wrapping_add(f);
        freq.push(f);
    }
    if sum != RANS_TOT {
        return Err(format!("rANS frequency sum {sum} != {RANS_TOT}"));
    }

    let mut start = vec![0u32; k];
    let mut sym = vec![0u16; RANS_TOT as usize];
    let mut acc = 0u32;
    for s in 0..k {
        start[s] = acc;
        let f = freq[s] as usize;
        for j in 0..f {
            sym[acc as usize + j] = s as u16;
        }
        acc += freq[s];
    }
    if acc != RANS_TOT {
        return Err("rANS symbol table did not fill".into());
    }

    let payload = &stream[freq_end..];
    let mut ptr = 0usize;
    let mut x = 0u32;
    for _ in 0..4 {
        let b = *payload
            .get(ptr)
            .ok_or_else(|| "rANS state underflow".to_string())?;
        x = (x << 8) | b as u32;
        ptr += 1;
    }
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let slot = x & 0xffff;
        let s = sym[slot as usize];
        out.push(s);
        x = freq[s as usize]
            .wrapping_mul(x >> 16)
            .wrapping_add(slot)
            .wrapping_sub(start[s as usize]);
        while x < RANS_L {
            let b = *payload
                .get(ptr)
                .ok_or_else(|| "rANS payload underflow".to_string())?;
            x = (x << 8) | b as u32;
            ptr += 1;
        }
    }
    Ok(out)
}

/// Parse a little-endian `.npy` float32 array into a flat vector.
pub fn read_npy_f32(path: impl AsRef<Path>) -> Result<Vec<f32>> {
    let mut f = File::open(path)?;
    let mut magic = [0u8; 6];
    f.read_exact(&mut magic)?;
    if &magic != b"\x93NUMPY" {
        return Err(Error::Bad("not an .npy file".into()));
    }
    let mut version = [0u8; 2];
    f.read_exact(&mut version)?;
    let header_len = if version[0] == 1 {
        let mut b = [0u8; 2];
        f.read_exact(&mut b)?;
        u16::from_le_bytes(b) as usize
    } else {
        let mut b = [0u8; 4];
        f.read_exact(&mut b)?;
        u32::from_le_bytes(b) as usize
    };
    let mut header = vec![0u8; header_len];
    f.read_exact(&mut header)?;
    let header = String::from_utf8_lossy(&header);
    if !header.contains("'<f4'") && !header.contains("\"<f4\"") {
        return Err(Error::Bad(format!("unsupported .npy dtype: {header}")));
    }
    let mut bytes = Vec::new();
    f.read_to_end(&mut bytes)?;
    if bytes.len() % 4 != 0 {
        return Err(Error::Bad("float32 payload is not a multiple of 4".into()));
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect())
}

pub fn write_t2_planes(
    out: impl AsRef<Path>,
    name: &str,
    values: &[f64],
    m_bits: i64,
) -> Result<u64> {
    let out = out.as_ref();
    fs::create_dir_all(out)?;
    let mut s = Vec::with_capacity(values.len());
    let mut e = Vec::with_capacity(values.len());
    let mut m = Vec::with_capacity(values.len());
    let mut z = Vec::with_capacity(values.len());
    for &v in values {
        let t = phi_core::t2::encode(v, m_bits);
        s.push(t.s);
        e.push(t.e as u16);
        m.push(t.m);
        z.push(t.z);
    }
    write_planes(out, name, &Planes { s, e, m, z })
}

/// Convenience for callers that want a layer directory under a model root.
pub fn layer_dir(root: impl AsRef<Path>, index: usize) -> PathBuf {
    root.as_ref().join(format!("layer{index}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_sign_round_trips_through_unpack() {
        let values: Vec<i8> = (0..37).map(|i| if i % 3 == 0 { -1 } else { 1 }).collect();
        let packed = pack_sign(&values);
        assert_eq!(packed.len(), 5);
        // Mirror the compiled C reader: bit N is the sign of element N.
        for (i, v) in values.iter().enumerate() {
            let bit = (packed[i / 8] >> (i % 8)) & 1;
            assert_eq!(bit, u8::from(*v > 0), "element {i}");
        }
    }

    #[test]
    fn fixed_indices_round_trip() {
        let n = 19;
        let bits = 5;
        let values: Vec<u16> = (0..n as u16).map(|i| i % 17).collect();
        let mut stream = vec![0u8; (n * bits + 7) / 8];
        for (i, v) in values.iter().enumerate() {
            let bit = i * bits;
            let byte = bit / 8;
            let shift = bit % 8;
            let word = (*v as u32) << shift;
            stream[byte] |= word as u8;
            if shift + bits > 8 {
                stream[byte + 1] |= (word >> 8) as u8;
            }
            if shift + bits > 16 {
                stream[byte + 2] |= (word >> 16) as u8;
            }
        }
        assert_eq!(unpack_indices(&stream, n, bits as u32).unwrap(), values);
    }
}
