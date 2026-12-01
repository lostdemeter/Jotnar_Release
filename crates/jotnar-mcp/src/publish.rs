//! Publish: freeze a certified run as a host-facing interface.
//!
//! The failure mode this prevents: emit C/Rust, then slowly start editing and
//! importing the emission until it is the codebase and Jotnar is gone.
//!
//! `publish` copies the *listing*, the *artifact*, and the *certificate* into
//! `published/<slug>/v<N>/`, and generates a Python binding from the manifest.
//! It deliberately does not publish the emitted source. The host imports the
//! binding; the binding runs the artifact; the artifact was built from the
//! listing. To change behaviour, change the listing and publish a new version.

use std::path::Path;

use serde_json::{json, Value as Json};

use jotnar_lab::model as cert;

use crate::certify::sha256_hex;

fn read_json(path: &Path) -> Result<Json, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    serde_json::from_str(&text).map_err(|e| format!("{}: bad JSON: {e}", path.display()))
}

fn slugify(name: &str) -> String {
    let mut s: String = name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() {
                c.to_ascii_lowercase()
            } else {
                '_'
            }
        })
        .collect();
    while s.contains("__") {
        s = s.replace("__", "_");
    }
    let s = s.trim_matches('_').to_string();
    if s.is_empty() || s.chars().next().map(|c| c.is_ascii_digit()).unwrap_or(true) {
        format!("j_{s}")
    } else {
        s
    }
}

fn next_version(slug_dir: &Path) -> u32 {
    let mut max = 0u32;
    if let Ok(rd) = std::fs::read_dir(slug_dir) {
        for entry in rd.flatten() {
            let name = entry.file_name().to_string_lossy().to_string();
            if let Some(v) = name.strip_prefix('v').and_then(|x| x.parse::<u32>().ok()) {
                max = max.max(v);
            }
        }
    }
    max + 1
}

fn norm_kind(kind: &str) -> Option<&'static str> {
    match kind {
        "I" | "I64" => Some("I64"),
        "F" | "F64" => Some("F64"),
        "F32" => Some("F32"),
        "U8" => Some("U8"),
        "Bool" => Some("Bool"),
        _ => None,
    }
}

fn shape_of(v: &Json) -> Vec<u64> {
    v.get("shape")
        .and_then(|s| s.as_array())
        .map(|a| a.iter().map(|d| d.as_u64().unwrap_or(0)).collect())
        .unwrap_or_default()
}

/// One stream spec: name, dtype, shape. `pool` is the payload/outputs JSON.
/// Float outputs must carry a declared agreement; the publisher refuses a bare
/// float claim.
fn spec(
    pool: &Json,
    name: &str,
    agreement: Option<&Json>,
    is_output: bool,
) -> Result<Json, String> {
    let s = pool
        .get("streams")
        .and_then(|m| m.get(name))
        .ok_or_else(|| format!("stream '{name}' missing from the recorded payload/outputs"))?;
    let raw = s
        .get("kind")
        .and_then(|k| k.as_str())
        .ok_or_else(|| format!("stream '{name}': missing kind"))?;
    if raw == "T" {
        if s.get("m").is_none() {
            return Err(format!(
                "stream '{name}': frozen T (no m plane) is not publishable yet; use T2"
            ));
        }
        return Ok(json!({
            "name": name,
            "dtype": "T2",
            "shape": shape_of(s),
            "m_bits": s.get("m_bits").and_then(|v| v.as_i64()).unwrap_or(jotnar::t2::DEFAULT_M),
            "planes": [
                {"name": "s", "dtype": "I8",  "bytes": 1},
                {"name": "e", "dtype": "I32", "bytes": 4},
                {"name": "m", "dtype": "I32", "bytes": 4},
                {"name": "z", "dtype": "U8",  "bytes": 1}
            ]
        }));
    }
    let dtype = norm_kind(raw)
        .ok_or_else(|| format!("stream '{name}': dtype '{raw}' cannot be published yet"))?;
    let mut out = json!({
        "name": name,
        "dtype": dtype,
        "shape": shape_of(s),
    });
    if is_output && (dtype == "F32" || dtype == "F64") {
        let a = agreement
            .and_then(|m| m.get("outputs"))
            .and_then(|o| o.get(name))
            .ok_or_else(|| {
                format!(
                    "output '{name}' is {dtype} and has no agreement; certify it with an 'agreement' block"
                )
            })?;
        out["agreement"] = a.clone();
    }
    Ok(out)
}

fn rel_artifact(role: &str, dir: &Path, file: &str) -> Result<cert::Artifact, String> {
    let p = dir.join(file);
    let bytes = std::fs::read(&p).map_err(|e| format!("{}: {e}", p.display()))?;
    Ok(cert::Artifact {
        role: role.to_string(),
        path: file.to_string(),
        sha256: sha256_hex(&bytes),
        bytes: bytes.len() as u64,
    })
}

pub fn publish(args: &Json) -> Result<Json, String> {
    let name = args
        .get("name")
        .and_then(|v| v.as_str())
        .ok_or_else(|| "missing 'name' (the certified run to publish)".to_string())?;
    if !crate::certify::valid_name(name) {
        return Err(
            "invalid 'name': use letters, digits, '-', '_' or '.' (no path separators)".into(),
        );
    }
    let target = args
        .get("target")
        .and_then(|v| v.as_str())
        .unwrap_or("nonfpu");
    if !matches!(target, "nonfpu" | "c" | "rust" | "cuda" | "hip" | "vulkan") {
        return Err(format!(
            "publish supports nonfpu, c, rust, cuda, hip, and vulkan (got '{target}')"
        ));
    }

    let run = crate::ctx().out.join(name);
    let cert_path = run.join("certificate.json");
    if !cert_path.exists() {
        return Err(format!(
            "no certificate at {}; run certify first",
            cert_path.display()
        ));
    }

    // Only a current PASS is publishable. A refused, failed, blocked, or
    // historical certificate is an honest result, but it is not a certified
    // host interface.
    let cert_json = read_json(&cert_path)?;
    let status = cert_json
        .get("status")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let verdict = cert_json
        .get("verdict")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    if status != "current" || verdict != "pass" {
        return Err(format!(
            "certificate is not a current pass (status={status}, verdict={verdict}); publish requires a current PASS"
        ));
    }
    let verify = jotnar_lab::doom::verify(&cert_path, true).map_err(|e| e.to_string())?;
    if !verify.starts_with("PASS") {
        return Err(format!("certificate does not verify as PASS: {verify}"));
    }

    let stem = format!("{name}-{target}");
    let exe = run.join(&stem);
    let manifest_path = run.join(format!("{stem}.manifest.json"));
    let listing_path = run.join("listing.asm");
    let payload_path = run.join("payload.json");
    let outputs_path = run.join("outputs.json");
    for p in [
        &exe,
        &manifest_path,
        &listing_path,
        &payload_path,
        &outputs_path,
    ] {
        if !p.exists() {
            return Err(format!("missing {}", p.display()));
        }
    }

    let manifest = read_json(&manifest_path)?;
    let payload = read_json(&payload_path)?;
    let reference = read_json(&outputs_path)?;
    let agreement_path = run.join("agreement.json");
    let agreement = if agreement_path.exists() {
        Some(read_json(&agreement_path)?)
    } else {
        None
    };
    let run_block = manifest.get("serve").filter(|v| !v.is_null()).map(|s| {
        json!({
            "mode": "serve",
            "input": s.get("input"),
            "output": s.get("output"),
        })
    });

    let order = |key: &str| -> Result<Vec<String>, String> {
        manifest
            .get(key)
            .and_then(|v| v.as_array())
            .map(|a| {
                a.iter()
                    .filter_map(|x| x.as_str().map(|s| s.to_string()))
                    .collect()
            })
            .ok_or_else(|| format!("manifest is missing '{key}'"))
    };
    let input_names = order("inputs")?;
    let output_names = order("outputs")?;

    let mut inputs = Vec::new();
    for n in &input_names {
        inputs.push(spec(&payload, n, None, false)?);
    }
    let mut outputs = Vec::new();
    for n in &output_names {
        outputs.push(spec(&reference, n, agreement.as_ref(), true)?);
    }

    // Exact kinds are published as claims. Float outputs must carry a declared
    // agreement class; a bare float output is refused.
    for s in &outputs {
        let dt = s["dtype"].as_str().unwrap_or("");
        if (dt == "F32" || dt == "F64") && s.get("agreement").is_none() {
            return Err(format!(
                "output '{}' is {dt} and has no agreement; certify it with an 'agreement' block",
                s["name"]
            ));
        }
    }

    let slug = slugify(name);
    let slug_dir = crate::ctx().published.join(&slug);
    std::fs::create_dir_all(&slug_dir)
        .map_err(|e| format!("cannot create {}: {e}", slug_dir.display()))?;
    let _lock = crate::runlock::acquire(&slug_dir, "publish")?;
    let version = next_version(&slug_dir);
    let dir = slug_dir.join(format!("v{version}"));
    std::fs::create_dir_all(&dir).map_err(|e| format!("cannot create {}: {e}", dir.display()))?;

    // Copy the seam. Deliberately no emitted .c/.rs: the emission is a build
    // artifact, not an integration surface.
    std::fs::copy(&exe, dir.join("artifact")).map_err(|e| format!("copy artifact: {e}"))?;
    std::fs::copy(&manifest_path, dir.join("manifest.json"))
        .map_err(|e| format!("copy manifest: {e}"))?;
    std::fs::copy(&listing_path, dir.join("listing.asm"))
        .map_err(|e| format!("copy listing: {e}"))?;
    std::fs::copy(&payload_path, dir.join("payload.json"))
        .map_err(|e| format!("copy payload: {e}"))?;
    std::fs::copy(&outputs_path, dir.join("outputs.json"))
        .map_err(|e| format!("copy outputs: {e}"))?;

    let artifact_bytes = std::fs::read(dir.join("artifact")).map_err(|e| e.to_string())?;
    let listing_bytes = std::fs::read(dir.join("listing.asm")).map_err(|e| e.to_string())?;
    let artifact_sha = sha256_hex(&artifact_bytes);
    let listing_sha = sha256_hex(&listing_bytes);

    // The run certificate names artifacts in the run directory. Publishing
    // moves a subset, so issue a *derived* certificate scoped to this seam:
    // same gate and verdict, re-hashed artefact paths, and an explicit
    // `supersedes` pointer back to the run certificate.
    let original = cert::Certificate::read(&cert_path).map_err(|e| e.to_string())?;
    let original_id = original.id.clone();
    let original_sha = original.certificate_sha256.clone().unwrap_or_default();

    let artifacts = vec![
        rel_artifact(&format!("executable:{target}"), &dir, "artifact")?,
        rel_artifact(&format!("manifest:{target}"), &dir, "manifest.json")?,
        rel_artifact("listing", &dir, "listing.asm")?,
        rel_artifact("payload", &dir, "payload.json")?,
        rel_artifact("outputs", &dir, "outputs.json")?,
    ];

    let mut published_cert = original;
    published_cert.id = format!("published/{slug}/v{version}");
    published_cert.supersedes = Some(original_id.clone());
    published_cert.artifacts = artifacts;
    published_cert.assumptions.push(format!(
        "this certificate is derived from {original_id} ({original_sha}) and re-hashes the published subset"
    ));
    published_cert.derivation.trace = format!(
        "{}; published by jotnar-mcp as published/{slug}/v{version}",
        published_cert.derivation.trace
    );
    published_cert.provenance.command = format!("jotnar-mcp publish {name}");
    published_cert.provenance.cwd = dir.display().to_string();
    published_cert.certificate_sha256 = None;
    published_cert.seal();
    let cert_errs = published_cert.validate();
    if !cert_errs.is_empty() {
        return Err(format!(
            "derived certificate is invalid: {}",
            cert_errs.join("; ")
        ));
    }
    let certificate_sha = published_cert
        .certificate_sha256
        .clone()
        .unwrap_or_default();
    published_cert
        .write(&dir.join("certificate.json"))
        .map_err(|e| format!("write certificate.json: {e}"))?;

    let mut argv_order = Vec::new();
    argv_order.extend(input_names.iter().cloned());
    argv_order.extend(output_names.iter().cloned());

    let interface = json!({
        "schema": "jotnar.interface",
        "schema_version": 1,
        "name": name,
        "slug": slug,
        "version": version,
        "published_at": cert::now_iso(),
        "target": target,
        "executable": "artifact",
        "listing_sha256": listing_sha,
        "certificate_sha256": certificate_sha,
        "artifact_sha256": artifact_sha,
        "inputs": inputs.clone(),
        "outputs": outputs.clone(),
        "argv_order": argv_order,
        "run": run_block,
        "rules": [
            "the computation lives in listing.asm; this interface only marshals bytes",
            "do not edit artifact, binding.py, or interface.json",
            "to change behaviour, edit the listing in Jotnar mode and publish a new version",
            "the emitted C/Rust source is a build artifact and is intentionally not published",
            "float outputs carry a declared agreement class; they are not bit-exact"
        ]
    });
    std::fs::write(
        dir.join("interface.json"),
        serde_json::to_string_pretty(&interface).unwrap_or_default(),
    )
    .map_err(|e| format!("write interface.json: {e}"))?;

    let binding = binding_source(name, &slug, version, &certificate_sha);
    std::fs::write(dir.join("binding.py"), binding)
        .map_err(|e| format!("write binding.py: {e}"))?;

    // Package scaffolding so `import published.<slug>` works.
    let published_root = crate::ctx().published.clone();
    std::fs::create_dir_all(&published_root).map_err(|e| e.to_string())?;
    let root_init = published_root.join("__init__.py");
    if !root_init.exists() {
        std::fs::write(&root_init, "\"\"\"Published Jotnar interfaces.\"\"\"\n")
            .map_err(|e| e.to_string())?;
    }
    std::fs::write(
        slug_dir.join("__init__.py"),
        format!(
            "from .v{version}.binding import call, describe, agreement, check_agreement, constant, constant_file, constants_from_dir, read_f32, cache_dir, Constant, INTERFACE\n\n__all__ = [\"call\", \"describe\", \"agreement\", \"check_agreement\", \"constant\", \"constant_file\", \"constants_from_dir\", \"read_f32\", \"cache_dir\", \"Constant\", \"INTERFACE\"]\n"
        ),
    )
    .map_err(|e| e.to_string())?;
    std::fs::write(
        dir.join("__init__.py"),
        "from .binding import call, describe, agreement, check_agreement, constant, constant_file, constants_from_dir, read_f32, cache_dir, Constant, INTERFACE\n\n__all__ = [\"call\", \"describe\", \"agreement\", \"check_agreement\", \"constant\", \"constant_file\", \"constants_from_dir\", \"read_f32\", \"cache_dir\", \"Constant\", \"INTERFACE\"]\n",
    )
    .map_err(|e| e.to_string())?;

    let mut md = String::new();
    md.push_str(&format!("# {name} — published interface v{version}\n\n"));
    md.push_str("Source of truth: `listing.asm`\n\n");
    md.push_str(&format!("- target: `{target}`\n"));
    md.push_str(&format!("- artifact sha256: `{artifact_sha}`\n"));
    md.push_str(&format!("- certificate sha256: `{certificate_sha}`\n\n"));
    md.push_str(&format!(
        "## Call\n\n```python\nfrom published import {slug}\n\nout = {slug}.call({})\n```\n\n",
        call_hint(&inputs)
    ));
    md.push_str("## Inputs\n\n| stream | dtype | shape |\n| --- | --- | --- |\n");
    for s in &inputs {
        md.push_str(&format!(
            "| `{}` | {} | {} |\n",
            s["name"].as_str().unwrap_or(""),
            dtype_label(s),
            s["shape"]
        ));
    }
    md.push_str("\n## Outputs\n\n| stream | dtype | shape |\n| --- | --- | --- |\n");
    for s in &outputs {
        md.push_str(&format!(
            "| `{}` | {} | {} |\n",
            s["name"].as_str().unwrap_or(""),
            dtype_label(s),
            s["shape"]
        ));
    }
    md.push_str("\n## Rules\n\n");
    md.push_str("- The computation lives in the listing. This interface only marshals bytes.\n");
    md.push_str("- Do not edit `artifact`, `binding.py`, or `interface.json`.\n");
    md.push_str("- To change behaviour: edit the listing in Jotnar mode and publish again.\n");
    md.push_str("- The emitted C/Rust source is a build artifact and is not part of this seam.\n");
    md.push_str("- Constant inputs can be cached with `<slug>.constant(name, planes)`; the cache lives in `$JOTNAR_CACHE` or `~/.cache/jotnar/<slug>/<version>`.\n");
    md.push_str("- When `JOTNAR_RECEIPTS` is set, every `call` appends a receipt; the host gate uses it to prove consumption.\n");

    let with_agreement: Vec<&Json> = outputs
        .iter()
        .filter(|s| s.get("agreement").is_some())
        .collect();
    if !with_agreement.is_empty() {
        md.push_str("\n## Agreement\n\n");
        md.push_str("Float outputs are claims of agreement, not bit-exactness. `check_agreement(reference, out)` recomputes these.\n\n");
        md.push_str("| stream | label | corr_min | max_abs | mean_abs | measured | pass |\n");
        md.push_str("| --- | --- | ---: | ---: | ---: | --- | --- |\n");
        for s in with_agreement {
            let a = &s["agreement"];
            let m = &a["measured"];
            md.push_str(&format!(
                "| `{}` | {} | {} | {} | {} | corr={} max={} mean={} | {} |\n",
                s["name"].as_str().unwrap_or(""),
                a["label"].as_str().unwrap_or(""),
                a["corr_min"],
                a["max_abs"],
                a["mean_abs"],
                m["corr"],
                m["max_abs"],
                m["mean_abs"],
                a["pass"]
            ));
        }
    }
    std::fs::write(dir.join("INTERFACE.md"), md).map_err(|e| format!("write INTERFACE.md: {e}"))?;

    // Content-addressed manifest of the seam.
    let mut sums = String::new();
    for f in [
        "artifact",
        "manifest.json",
        "certificate.json",
        "listing.asm",
        "payload.json",
        "outputs.json",
        "interface.json",
        "binding.py",
        "INTERFACE.md",
    ] {
        let p = dir.join(f);
        let bytes = std::fs::read(&p).map_err(|e| format!("{}: {e}", p.display()))?;
        sums.push_str(&format!("{}  {}\n", sha256_hex(&bytes), f));
    }
    std::fs::write(dir.join("SHA256SUMS"), sums).map_err(|e| format!("write SHA256SUMS: {e}"))?;

    Ok(json!({
        "ok": true,
        "published": dir.display().to_string(),
        "version": version,
        "import": format!("from published import {slug}"),
        "call": format!("{slug}.call({})", call_hint(&inputs)),
        "artifact_sha256": interface["artifact_sha256"],
        "certificate_sha256": interface["certificate_sha256"],
        "argv_order": interface["argv_order"],
        "next": "Switch to /outside and import the binding. Do not reimplement the computation; if it must change, return to /jotnar and publish again."
    }))
}

fn dtype_label(s: &Json) -> String {
    if s["dtype"] == "T2" {
        "T2 (s:i8, e:i32, m:i32, z:u8)".to_string()
    } else {
        s["dtype"].as_str().unwrap_or("").to_string()
    }
}

fn call_hint(inputs: &[Json]) -> String {
    if inputs.len() > 12 {
        return "**inputs  # use constants_from_dir(<inputs_dir>) for constant weights".to_string();
    }
    inputs
        .iter()
        .map(|s| {
            let name = s["name"].as_str().unwrap_or("");
            if s["dtype"] == "T2" {
                format!("{name}=dict(s=[...], e=[...], m=[...], z=[...])")
            } else {
                format!("{name}=[...]")
            }
        })
        .collect::<Vec<_>>()
        .join(", ")
}

fn binding_source(name: &str, slug: &str, version: u32, cert_sha: &str) -> String {
    let template = r#""""Generated Jotnar binding for __NAME__ v__VERSION__.

Source of truth: listing.asm in this directory.
Certificate: __CERT__

Do not edit this file, the artifact, or interface.json. The computation lives
in Jotnar; this module only marshals bytes. To change behaviour, edit the
listing and publish a new version.

Usage:
    from published import __SLUG__
    out = __SLUG__.call(PX=[3], PY=[4], QX=[1], QY=[2])
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
import subprocess
import tempfile

_HERE = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(_HERE, "interface.json"), encoding="utf-8") as _f:
    INTERFACE = json.load(_f)

_ARTIFACT = os.path.join(_HERE, INTERFACE["executable"])
_CACHE_ROOT = os.environ.get("JOTNAR_CACHE") or os.path.join(
    os.path.expanduser("~"),
    ".cache",
    "jotnar",
    INTERFACE["slug"],
    str(INTERFACE["version"]),
)
_FMT = {
    "I64": ("q", 8),
    "F64": ("d", 8),
    "F32": ("f", 4),
    "I32": ("i", 4),
    "I8": ("b", 1),
    "U8": ("B", 1),
    "Bool": ("B", 1),
}


def describe():
    """Return the published interface declaration."""
    return INTERFACE


def agreement():
    """Declared agreement bounds for float outputs."""
    return {
        s["name"]: s["agreement"]
        for s in INTERFACE["outputs"]
        if s.get("agreement")
    }


def _stats(got, reference):
    n = len(got)
    if n == 0 or len(reference) != n:
        raise ValueError("agreement: length mismatch")
    mg = sum(got) / n
    mr = sum(reference) / n
    vg = sum((x - mg) ** 2 for x in got)
    vr = sum((x - mr) ** 2 for x in reference)
    if vg == 0.0 or vr == 0.0:
        corr = 1.0 if list(got) == list(reference) else 0.0
    else:
        cov = sum((a - mg) * (b - mr) for a, b in zip(got, reference))
        corr = cov / ((vg ** 0.5) * (vr ** 0.5))
    max_abs = max(abs(a - b) for a, b in zip(got, reference))
    mean_abs = sum(abs(a - b) for a, b in zip(got, reference)) / n
    return corr, max_abs, mean_abs


def check_agreement(reference, outputs):
    """Check float outputs against the declared bounds. Returns a report."""
    report = {}
    for spec in INTERFACE["outputs"]:
        a = spec.get("agreement")
        if not a:
            continue
        name = spec["name"]
        got = outputs[name]
        ref = reference[name]
        if isinstance(got, dict):
            raise TypeError(f"{name}: agreement is for float streams, not T2 planes")
        corr, max_abs, mean_abs = _stats(list(got), list(ref))
        ok = True
        if a.get("corr_min") is not None and corr < a["corr_min"]:
            ok = False
        if a.get("max_abs") is not None and max_abs > a["max_abs"]:
            ok = False
        if a.get("mean_abs") is not None and mean_abs > a["mean_abs"]:
            ok = False
        report[name] = {
            "corr": corr,
            "max_abs": max_abs,
            "mean_abs": mean_abs,
            "pass": ok,
        }
    return report


def cache_dir():
    """Where constant inputs are cached."""
    return _CACHE_ROOT


class Constant:
    """A pre-marshalled input. Write once, reuse across calls."""

    def __init__(self, name, paths, sha256):
        self.name = name
        self.paths = list(paths)
        self.sha256 = sha256

    def __repr__(self):
        return f"Constant({self.name!r}, sha256={self.sha256[:12]}...)"


def _size(shape):
    n = 1
    for d in shape:
        n *= int(d)
    return n


def _pack(values, dtype, name):
    if dtype not in _FMT:
        raise TypeError(f"{name}: no binding for dtype {dtype!r}")
    fmt, _width = _FMT[dtype]
    if dtype == "Bool":
        return bytes(1 if v else 0 for v in values)
    try:
        return b"".join(struct.pack("<" + fmt, v) for v in values)
    except struct.error as e:
        raise ValueError(f"{name}: {e}") from e


def _unpack(data, dtype, size):
    if dtype == "Bool":
        return [b != 0 for b in data]
    fmt, width = _FMT[dtype]
    need = size * width
    if len(data) != need:
        raise ValueError(f"expected {need} bytes for {size} values, got {len(data)}")
    return list(struct.unpack("<" + fmt * size, data))


def _sha(obj):
    import hashlib

    payload = json.dumps(obj, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _write_receipt(inputs, outputs):
    path = os.environ.get("JOTNAR_RECEIPTS")
    if not path:
        return
    import time

    record = {
        "schema": "jotnar.call",
        "feature": INTERFACE["name"],
        "slug": INTERFACE["slug"],
        "version": INTERFACE["version"],
        "artifact_sha256": INTERFACE["artifact_sha256"],
        "inputs_sha256": {
            k: ({"constant": v.sha256} if isinstance(v, Constant) else _sha(v))
            for k, v in inputs.items()
        },
        "outputs_sha256": {k: _sha(v) for k, v in outputs.items()},
        "ts": time.time(),
    }
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, sort_keys=True) + "\n")


def _spec(name, specs):
    for spec in specs:
        if spec["name"] == name:
            return spec
    raise KeyError(f"unknown stream {name!r}")


def _pack_stream(spec, value):
    """Return [(suffix, bytes)] for one stream."""
    name = spec["name"]
    if spec["dtype"] == "T2":
        parts = []
        for plane in spec["planes"]:
            comp = plane["name"]
            if comp not in value:
                raise TypeError(
                    f"{name}: T2 stream needs planes "
                    + str([p["name"] for p in spec["planes"]])
                )
            parts.append(
                (comp, _pack(value[comp], plane["dtype"], f"{name}.{comp}"))
            )
        return parts

    size = _size(spec["shape"])
    values = list(value)
    if len(values) != size:
        raise ValueError(f"{name}: expected {size} values, got {len(values)}")
    return [("", _pack(values, spec["dtype"], name))]


def _write_input(td, tag, spec, value):
    name = spec["name"]
    paths = []
    for suffix, data in _pack_stream(spec, value):
        ext = f".{suffix}" if suffix else ""
        path = os.path.join(td, f"{tag}.in.{name}{ext}.bin")
        with open(path, "wb") as f:
            f.write(data)
        paths.append(path)
    return paths


def constant(name, value):
    """Marshal an input once and cache it. Pass the handle to call()."""
    spec = _spec(name, INTERFACE["inputs"])
    parts = _pack_stream(spec, value)
    h = hashlib.sha256()
    h.update(spec["dtype"].encode())
    h.update(json.dumps(spec["shape"]).encode())
    for suffix, data in parts:
        h.update(suffix.encode())
        h.update(data)
    digest = h.hexdigest()

    os.makedirs(_CACHE_ROOT, exist_ok=True)
    paths = []
    for suffix, data in parts:
        ext = f".{suffix}" if suffix else ""
        path = os.path.join(_CACHE_ROOT, f"{name}-{digest}{ext}.bin")
        if not os.path.exists(path):
            tmp = path + f".tmp.{os.getpid()}"
            with open(tmp, "wb") as f:
                f.write(data)
            os.replace(tmp, path)
        paths.append(path)
    return Constant(name, paths, digest)


_WIDTH = {k: v[1] for k, v in _FMT.items()}


def constant_file(name, path):
    """Cache a raw wire-format file as a constant input."""
    spec = _spec(name, INTERFACE["inputs"])
    if spec["dtype"] == "T2":
        raise TypeError("constant_file does not support T2; pass planes to constant()")
    with open(path, "rb") as f:
        data = f.read()
    size = _size(spec["shape"])
    expected = size * _WIDTH[spec["dtype"]]
    if len(data) != expected:
        raise ValueError(f"{name}: {path} is {len(data)} bytes, expected {expected}")
    h = hashlib.sha256()
    h.update(spec["dtype"].encode())
    h.update(json.dumps(spec["shape"]).encode())
    h.update(data)
    digest = h.hexdigest()
    os.makedirs(_CACHE_ROOT, exist_ok=True)
    dst = os.path.join(_CACHE_ROOT, f"{name}-{digest}.bin")
    if not os.path.exists(dst):
        tmp = dst + f".tmp.{os.getpid()}"
        with open(tmp, "wb") as f:
            f.write(data)
        os.replace(tmp, dst)
    return Constant(name, [dst], digest)


def constants_from_dir(directory, skip=(), suffix=".f32"):
    """Cache every declared input file found in `directory`."""
    out = {}
    for spec in INTERFACE["inputs"]:
        name = spec["name"]
        if name in skip:
            continue
        path = os.path.join(directory, name + suffix)
        if os.path.exists(path):
            out[name] = constant_file(name, path)
    return out


def read_f32(path):
    """Read a raw f32 file into a list (for agreement checks)."""
    with open(path, "rb") as f:
        data = f.read()
    return list(struct.unpack("<" + "f" * (len(data) // 4), data))


def _output_paths(td, tag, spec):
    name = spec["name"]
    if spec["dtype"] == "T2":
        return [
            os.path.join(td, f"{tag}.out.{name}.{p['name']}.bin")
            for p in spec["planes"]
        ]
    return [os.path.join(td, f"{tag}.out.{name}.bin")]


def _read_output(paths, spec):
    size = _size(spec["shape"])
    if spec["dtype"] == "T2":
        result = {}
        for plane, path in zip(spec["planes"], paths):
            with open(path, "rb") as f:
                result[plane["name"]] = _unpack(f.read(), plane["dtype"], size)
        return result
    with open(paths[0], "rb") as f:
        return _unpack(f.read(), spec["dtype"], size)


def call(**inputs):
    """Run the published artifact and return a dict of output streams.

    Non-T2 streams are lists. T2 streams are dicts of planes
    `{"s": [...], "e": [...], "m": [...], "z": [...]}`.
    """
    ins = INTERFACE["inputs"]
    outs = INTERFACE["outputs"]
    missing = [s["name"] for s in ins if s["name"] not in inputs]
    if missing:
        raise TypeError("missing inputs: " + ", ".join(missing))

    with tempfile.TemporaryDirectory(prefix="jotnar-") as td:
        run = INTERFACE.get("run") or {}
        mode = run.get("mode", "argv")
        argv = [_ARTIFACT]
        serve_bytes = None
        serve_name = run.get("input") if mode == "serve" else None
        if mode == "serve":
            argv.append("--serve")

        for spec in ins:
            value = inputs[spec["name"]]
            if isinstance(value, Constant):
                if value.name != spec["name"]:
                    raise TypeError(
                        f"constant {value.name!r} passed as {spec['name']!r}"
                    )
                paths = value.paths
            else:
                paths = _write_input(td, "in", spec, value)
            argv.extend(paths)
            if serve_name is not None and spec["name"] == serve_name:
                if spec["dtype"] == "T2":
                    raise TypeError("serve input must be a single-plane stream")
                with open(paths[0], "rb") as f:
                    serve_bytes = f.read()

        if mode == "serve":
            if serve_bytes is None:
                raise RuntimeError(f"serve input {serve_name!r} was not supplied")
            proc = subprocess.run(argv, input=serve_bytes, capture_output=True)
            if proc.returncode != 0:
                raise RuntimeError(
                    f"jotnar artifact exited {proc.returncode}: "
                    + proc.stderr.decode("utf-8", "replace")
                )
            out_name = run.get("output") or outs[0]["name"]
            out_spec = _spec(out_name, outs)
            result = {
                out_name: _unpack(
                    proc.stdout, out_spec["dtype"], _size(out_spec["shape"])
                )
            }
            _write_receipt(inputs, result)
            return result

        out_bindings = []
        for spec in outs:
            paths = _output_paths(td, "out", spec)
            out_bindings.append((spec, paths))
            argv.extend(paths)

        proc = subprocess.run(argv, capture_output=True)
        if proc.returncode != 0:
            raise RuntimeError(
                f"jotnar artifact exited {proc.returncode}: "
                + proc.stderr.decode("utf-8", "replace")
            )

        result = {}
        for spec, paths in out_bindings:
            result[spec["name"]] = _read_output(paths, spec)
        _write_receipt(inputs, result)
        return result
"#;

    template
        .replace("__NAME__", name)
        .replace("__SLUG__", slug)
        .replace("__VERSION__", &version.to_string())
        .replace("__CERT__", cert_sha)
}
