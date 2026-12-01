//! Certify a pre-built artifact against an independent reference.
//!
//! Some graphs are too large or too expensive to re-run through the reference
//! interpreter. This path runs the already-built artifact, compares its output
//! to an independent reference, and gates the result.
//!
//! Mixed dtypes are supported per input (`f32`, `f64`, `i64`, `u8`, `bool`)
//! with an optional per-input suffix. The output is either float (agreement
//! gate) or exact (`i64`/`u8`/`bool`, byte equality).
//!
//! It writes the run layout `publish` expects: a target-named artifact and
//! manifest, shape-only `payload.json`/`outputs.json`, `agreement.json` for
//! float outputs, and a sealed certificate.

use std::collections::HashMap;
use std::io::{Read, Write};
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use serde_json::{json, Map, Value as Json};

use jotnar_lab::model as cert;

use crate::certify::{agreement_ok, parse_agreement, sha256_hex, stats, AgreementSpec};

fn read_json(path: &Path) -> Result<Json, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    serde_json::from_str(&text).map_err(|e| format!("{}: bad JSON: {e}", path.display()))
}

fn shape_of(v: &Json) -> Result<Vec<usize>, String> {
    let arr = v
        .as_array()
        .ok_or_else(|| "shape must be an array".to_string())?;
    arr.iter()
        .map(|d| {
            d.as_u64()
                .map(|x| x as usize)
                .ok_or_else(|| "shape dims must be non-negative integers".to_string())
        })
        .collect()
}

fn dtype_width(dtype: &str) -> Option<usize> {
    match dtype {
        "f32" => Some(4),
        "f64" | "i64" => Some(8),
        "u8" | "bool" => Some(1),
        _ => None,
    }
}

fn kind_name(dtype: &str) -> &'static str {
    match dtype {
        "f32" => "F32",
        "f64" => "F64",
        "i64" => "I64",
        "u8" => "U8",
        "bool" => "Bool",
        _ => "F32",
    }
}

fn is_float(dtype: &str) -> bool {
    matches!(dtype, "f32" | "f64")
}

/// Keep bench floats to microsecond precision. Raw `Instant` values can
/// serialize to a decimal that does not round-trip through `serde_json`,
/// which would make the sealed certificate fail its own hash check.
fn round_ms(x: f64) -> f64 {
    (x * 1000.0).round() / 1000.0
}

fn decode_f64(dtype: &str, bytes: &[u8]) -> Result<Vec<f64>, String> {
    match dtype {
        "f32" => Ok(bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()) as f64)
            .collect()),
        "f64" => Ok(bytes
            .chunks_exact(8)
            .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
            .collect()),
        other => Err(format!("dtype '{other}' is not a float")),
    }
}

fn perturb_bytes(bytes: &mut [u8], dtype: &str) -> Result<(), String> {
    match dtype {
        "f32" => {
            for c in bytes.chunks_exact_mut(4) {
                let v = f32::from_le_bytes(c.try_into().unwrap()) + 0.01;
                c.copy_from_slice(&v.to_le_bytes());
            }
        }
        "f64" => {
            for c in bytes.chunks_exact_mut(8) {
                let v = f64::from_le_bytes(c.try_into().unwrap()) + 0.01;
                c.copy_from_slice(&v.to_le_bytes());
            }
        }
        "i64" => {
            for c in bytes.chunks_exact_mut(8) {
                let v = i64::from_le_bytes(c.try_into().unwrap()).wrapping_add(1);
                c.copy_from_slice(&v.to_le_bytes());
            }
        }
        "u8" => {
            for b in bytes.iter_mut() {
                *b = b.wrapping_add(1);
            }
        }
        "bool" => {
            for b in bytes.iter_mut() {
                *b = if *b == 0 { 1 } else { 0 };
            }
        }
        other => return Err(format!("cannot perturb dtype '{other}'")),
    }
    Ok(())
}

fn copy_exec(src: &Path, dst: &Path) -> Result<(), String> {
    std::fs::copy(src, dst).map_err(|e| format!("copy {}: {e}", src.display()))?;
    let mut perms = std::fs::metadata(dst)
        .map_err(|e| e.to_string())?
        .permissions();
    perms.set_mode(0o755);
    std::fs::set_permissions(dst, perms).map_err(|e| e.to_string())
}

/// Run the artifact. In serve mode all inputs are argv, the serve input is
/// written to stdin, and exactly `expected_len` bytes are read from stdout.
fn run_artifact(
    artifact: &Path,
    inputs: &[(String, PathBuf)],
    serve: Option<&Json>,
    out_path: &Path,
    serve_override: Option<&Path>,
    expected_len: usize,
) -> Result<Vec<u8>, String> {
    let input_paths: Vec<PathBuf> = inputs.iter().map(|(_, p)| p.clone()).collect();

    if let Some(s) = serve {
        let serve_input = s
            .get("input")
            .and_then(|x| x.as_str())
            .ok_or_else(|| "manifest serve block has no input".to_string())?;
        let (_, serve_path) = inputs
            .iter()
            .find(|(n, _)| n == serve_input)
            .ok_or_else(|| format!("serve input '{serve_input}' is not in manifest inputs"))?;

        let mut child = Command::new(artifact)
            .arg("--serve")
            .args(&input_paths)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| format!("spawn {}: {e}", artifact.display()))?;

        let img_path = serve_override.unwrap_or(serve_path);
        let img = std::fs::read(img_path).map_err(|e| format!("{}: {e}", img_path.display()))?;
        {
            let stdin = child.stdin.as_mut().ok_or("artifact stdin unavailable")?;
            stdin
                .write_all(&img)
                .map_err(|e| format!("write serve input: {e}"))?;
        }
        drop(child.stdin.take());

        let mut out = vec![0u8; expected_len];
        {
            let stdout = child.stdout.as_mut().ok_or("artifact stdout unavailable")?;
            stdout
                .read_exact(&mut out)
                .map_err(|e| format!("read serve output: {e}"))?;
        }
        let status = child.wait().map_err(|e| e.to_string())?;
        if !status.success() {
            let mut err = String::new();
            if let Some(mut e) = child.stderr.take() {
                let _ = e.read_to_string(&mut err);
            }
            return Err(format!("artifact exited with {status}: {}", err.trim()));
        }
        Ok(out)
    } else {
        let status = Command::new(artifact)
            .args(&input_paths)
            .arg(out_path)
            .status()
            .map_err(|e| format!("run {}: {e}", artifact.display()))?;
        if !status.success() {
            return Err(format!("artifact exited with {status}"));
        }
        std::fs::read(out_path).map_err(|e| format!("{}: {e}", out_path.display()))
    }
}

pub fn certify_artifact(args: &Json) -> Result<Json, String> {
    let name = args
        .get("name")
        .and_then(|v| v.as_str())
        .ok_or_else(|| "missing 'name'".to_string())?;
    if !crate::certify::valid_name(name) {
        return Err("invalid 'name'".into());
    }
    let path_arg = |key: &str| -> Result<PathBuf, String> {
        args.get(key)
            .and_then(|v| v.as_str())
            .map(PathBuf::from)
            .ok_or_else(|| format!("missing '{key}'"))
    };
    let artifact = path_arg("artifact")?;
    let manifest_path = path_arg("manifest")?;
    let inputs_dir = path_arg("inputs_dir")?;
    let reference_path = path_arg("reference")?;
    let listing_path = args
        .get("listing")
        .and_then(|v| v.as_str())
        .map(PathBuf::from);
    let output = args
        .get("output")
        .and_then(|v| v.as_str())
        .ok_or_else(|| "missing 'output'".to_string())?;
    let target = args
        .get("target")
        .and_then(|v| v.as_str())
        .unwrap_or("cuda");
    let shape = shape_of(
        args.get("shape")
            .ok_or_else(|| "missing 'shape'".to_string())?,
    )?;
    let n: usize = shape.iter().product();

    let repeats = args.get("repeats").and_then(|v| v.as_u64()).unwrap_or(1) as usize;
    if !(1..=32).contains(&repeats) {
        return Err("'repeats' must be between 1 and 32".into());
    }

    let output_dtype = args
        .get("output_dtype")
        .and_then(|v| v.as_str())
        .unwrap_or("f32")
        .to_string();
    let out_width = dtype_width(&output_dtype)
        .ok_or_else(|| format!("unknown output_dtype '{output_dtype}'"))?;
    let expected_len = n
        .checked_mul(out_width)
        .ok_or_else(|| "output shape overflows".to_string())?;

    let reference_dtype = args
        .get("reference_dtype")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string())
        .unwrap_or_else(|| output_dtype.clone());
    let ref_width = dtype_width(&reference_dtype)
        .ok_or_else(|| format!("unknown reference_dtype '{reference_dtype}'"))?;
    if ref_width != out_width {
        return Err(format!(
            "reference_dtype '{reference_dtype}' and output_dtype '{output_dtype}' have different widths"
        ));
    }
    let exact = !is_float(&output_dtype);

    let spec: Option<AgreementSpec> = if exact {
        None
    } else {
        let raw = args
            .get("agreement")
            .ok_or_else(|| "float output requires an 'agreement' block".to_string())?;
        let specs = parse_agreement(raw)?;
        Some(
            specs
                .into_iter()
                .find(|s| s.output == output)
                .ok_or_else(|| format!("agreement has no entry for output '{output}'"))?,
        )
    };

    let input_dtypes: HashMap<String, String> = args
        .get("input_dtypes")
        .and_then(|v| v.as_object())
        .map(|m| {
            m.iter()
                .map(|(k, v)| (k.clone(), v.as_str().unwrap_or("f32").to_string()))
                .collect()
        })
        .unwrap_or_default();
    let input_suffixes: HashMap<String, String> = args
        .get("input_suffixes")
        .and_then(|v| v.as_object())
        .map(|m| {
            m.iter()
                .map(|(k, v)| (k.clone(), v.as_str().unwrap_or("").to_string()))
                .collect()
        })
        .unwrap_or_default();

    let manifest = read_json(&manifest_path)?;
    let inputs: Vec<String> = manifest
        .get("inputs")
        .and_then(|v| v.as_array())
        .map(|a| {
            a.iter()
                .filter_map(|x| x.as_str().map(|s| s.to_string()))
                .collect()
        })
        .ok_or_else(|| "manifest has no inputs".to_string())?;
    let serve = manifest.get("serve").filter(|v| !v.is_null()).cloned();

    let mut input_files: Vec<(String, PathBuf)> = Vec::new();
    for i in &inputs {
        let dtype = input_dtypes.get(i).map(|s| s.as_str()).unwrap_or("f32");
        dtype_width(dtype).ok_or_else(|| format!("input '{i}': unknown dtype '{dtype}'"))?;
        let suffix = input_suffixes
            .get(i)
            .cloned()
            .unwrap_or_else(|| format!(".{dtype}"));
        let p = inputs_dir.join(format!("{i}{suffix}"));
        if !p.exists() {
            return Err(format!("missing input {}", p.display()));
        }
        input_files.push((i.clone(), p));
    }

    let dir = crate::ctx().out.join(name);
    std::fs::create_dir_all(&dir).map_err(|e| format!("create {}: {e}", dir.display()))?;
    let _lock = crate::runlock::acquire(&dir, "certify_artifact")?;

    let reference_bytes =
        std::fs::read(&reference_path).map_err(|e| format!("{}: {e}", reference_path.display()))?;
    if reference_bytes.len() != expected_len {
        return Err(format!(
            "reference is {} bytes, expected {expected_len} for shape {shape:?} and dtype {output_dtype}",
            reference_bytes.len()
        ));
    }

    let out_path = dir.join(format!("artifact_out.{output_dtype}"));
    let started = std::time::Instant::now();
    let out_bytes = run_artifact(
        &artifact,
        &input_files,
        serve.as_ref(),
        &out_path,
        None,
        expected_len,
    )?;
    let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
    if out_bytes.len() != expected_len {
        return Err(format!(
            "artifact returned {} bytes, expected {expected_len}",
            out_bytes.len()
        ));
    }
    let mut timings = vec![elapsed_ms];

    let (corr, max_abs, mean_abs, reference_pass) = if exact {
        (0.0, 0.0, 0.0, reference_bytes == out_bytes)
    } else {
        let ref_f64 = decode_f64(&reference_dtype, &reference_bytes)?;
        let got_f64 = decode_f64(&output_dtype, &out_bytes)?;
        let (c, m, a) = stats(&got_f64, &ref_f64)
            .ok_or_else(|| "agreement: output and reference lengths differ".to_string())?;
        let p = agreement_ok(spec.as_ref().expect("float spec"), c, m, a);
        (c, m, a, p)
    };

    // Optional run-to-run control. A single execution cannot distinguish a
    // deterministic artifact from one that occasionally drops a tile.
    let base_f64 = if exact {
        None
    } else {
        Some(decode_f64(&output_dtype, &out_bytes)?)
    };
    let mut repeat_corr = 1.0_f64;
    let mut repeat_max = 0.0_f64;
    let mut repeat_mean = 0.0_f64;
    let mut repeat_pass = true;
    let repeat_row = if repeats == 1 {
        cert::NullCheck {
            name: "repeat_run".into(),
            control: "not run (repeats=1)".into(),
            expected: "agree".into(),
            actual: "not_tested".into(),
            effect: "artifact executed once; run-to-run determinism not tested".into(),
            status: "not_tested".into(),
        }
    } else {
        let mut row = cert::NullCheck {
            name: "repeat_run".into(),
            control: format!("artifact run {repeats} times on the same staged input"),
            expected: "agree".into(),
            actual: "agree".into(),
            effect: format!("{repeats} runs agree"),
            status: "pass".into(),
        };
        for run in 2..=repeats {
            let t0 = std::time::Instant::now();
            let alt = match run_artifact(
                &artifact,
                &input_files,
                serve.as_ref(),
                &out_path,
                None,
                expected_len,
            ) {
                Ok(v) => v,
                Err(e) => {
                    repeat_pass = false;
                    row.actual = "error".into();
                    row.effect = format!("run {run}: {e}");
                    row.status = "fail".into();
                    break;
                }
            };
            timings.push(t0.elapsed().as_secs_f64() * 1000.0);
            if alt.len() != expected_len {
                repeat_pass = false;
                row.actual = "length mismatch".into();
                row.effect = format!("run {run}: {} bytes, expected {expected_len}", alt.len());
                row.status = "fail".into();
                break;
            }
            if exact {
                if alt != out_bytes {
                    repeat_pass = false;
                    row.actual = "diverged".into();
                    row.effect = format!("run {run}: output bytes differ from run 1");
                    row.status = "fail".into();
                    break;
                }
            } else {
                let s = spec.as_ref().expect("float spec");
                let base = base_f64.as_ref().expect("float base");
                let got = decode_f64(&output_dtype, &alt)?;
                let Some((c, m, a)) = stats(&got, base) else {
                    repeat_pass = false;
                    row.actual = "diverged".into();
                    row.effect = format!("run {run}: output and run 1 have different lengths");
                    row.status = "fail".into();
                    break;
                };
                repeat_corr = repeat_corr.min(c);
                repeat_max = repeat_max.max(m);
                repeat_mean = repeat_mean.max(a);
                if !agreement_ok(s, c, m, a) {
                    repeat_pass = false;
                    row.actual = "diverged".into();
                    row.effect = format!("run {run}: corr={c:.6} max_abs={m:.3e} mean_abs={a:.3e}");
                    row.status = "fail".into();
                    break;
                }
                row.effect = format!(
                    "{repeats} runs agree (worst corr={repeat_corr:.6}, max_abs={repeat_max:.3e}, mean_abs={repeat_mean:.3e})"
                );
            }
        }
        if exact && repeat_pass {
            row.effect = format!("{repeats} runs byte-identical");
        }
        row
    };
    let pass = reference_pass && repeat_pass;
    let timings: Vec<f64> = timings.into_iter().map(round_ms).collect();

    let (f_caught, falsifier_corruption, falsifier_by) = if exact {
        let mut wrong = out_bytes.clone();
        if let Some(b) = wrong.first_mut() {
            *b ^= 1;
        }
        let caught = wrong != reference_bytes;
        (
            caught,
            "one output byte flipped".to_string(),
            "byte equality".to_string(),
        )
    } else {
        let s = spec.as_ref().expect("float spec");
        let delta = s.max_abs.unwrap_or(1.0) * 2.0 + 1.0;
        let ref_f64 = decode_f64(&reference_dtype, &reference_bytes)?;
        let got_f64 = decode_f64(&output_dtype, &out_bytes)?;
        let shifted: Vec<f64> = got_f64.iter().map(|x| x + delta).collect();
        let (c, m, a) = stats(&shifted, &ref_f64).unwrap_or((0.0, f64::INFINITY, f64::INFINITY));
        let caught = !agreement_ok(s, c, m, a);
        (
            caught,
            format!("output shifted by {delta:.3e}"),
            "agreement bounds".to_string(),
        )
    };

    // Null: perturb the serve input and confirm the output changes.
    let null_row = if let Some(s) = &serve {
        let serve_input = s.get("input").and_then(|x| x.as_str()).unwrap_or("");
        if let Some((_, src)) = input_files.iter().find(|(n, _)| n == serve_input) {
            let dtype = input_dtypes
                .get(serve_input)
                .map(|s| s.as_str())
                .unwrap_or("f32");
            let mut bytes = std::fs::read(src).map_err(|e| e.to_string())?;
            perturb_bytes(&mut bytes, dtype)?;
            let null_path = dir.join(format!("null_serve.{dtype}"));
            std::fs::write(&null_path, &bytes).map_err(|e| e.to_string())?;
            match run_artifact(
                &artifact,
                &input_files,
                Some(s),
                &dir.join(format!("null_out.{output_dtype}")),
                Some(&null_path),
                expected_len,
            ) {
                Ok(alt) => {
                    let changed = sha256_hex(&alt) != sha256_hex(&out_bytes);
                    cert::NullCheck {
                        name: "perturbed_serve_input".into(),
                        control: format!("{serve_input} + one step ({dtype})"),
                        expected: "reject".into(),
                        actual: if changed {
                            "reject".into()
                        } else {
                            "same output".into()
                        },
                        effect: if changed {
                            "output changed".into()
                        } else {
                            "output unchanged; control is not informative".into()
                        },
                        status: if changed {
                            "pass".into()
                        } else {
                            "not_tested".into()
                        },
                    }
                }
                Err(e) => cert::NullCheck {
                    name: "perturbed_serve_input".into(),
                    control: format!("{serve_input} + one step ({dtype})"),
                    expected: "reject".into(),
                    actual: "error".into(),
                    effect: e,
                    status: "not_tested".into(),
                },
            }
        } else {
            cert::NullCheck {
                name: "perturbed_serve_input".into(),
                control: "not run".into(),
                expected: "reject".into(),
                actual: "not_tested".into(),
                effect: "serve input not found".into(),
                status: "not_tested".into(),
            }
        }
    } else {
        let mut row = cert::NullCheck {
            name: "perturbed_input".into(),
            control: "not run".into(),
            expected: "reject".into(),
            actual: "not_tested".into(),
            effect: "no input perturbation changed the output".into(),
            status: "not_tested".into(),
        };
        for (i, (input_name, input_path)) in input_files.iter().enumerate() {
            let dtype = input_dtypes
                .get(input_name)
                .map(|s| s.as_str())
                .unwrap_or("f32");
            let Ok(mut bytes) = std::fs::read(input_path) else {
                continue;
            };
            if perturb_bytes(&mut bytes, dtype).is_err() {
                continue;
            }
            let null_path = dir.join(format!("null_{input_name}.{dtype}"));
            if std::fs::write(&null_path, &bytes).is_err() {
                continue;
            }
            let mut alt = input_files.clone();
            alt[i].1 = null_path;
            match run_artifact(
                &artifact,
                &alt,
                None,
                &dir.join(format!("null_out.{output_dtype}")),
                None,
                expected_len,
            ) {
                Ok(alt_out) => {
                    if sha256_hex(&alt_out) != sha256_hex(&out_bytes) {
                        row = cert::NullCheck {
                            name: "perturbed_input".into(),
                            control: format!("{input_name} + one step ({dtype})"),
                            expected: "reject".into(),
                            actual: "reject".into(),
                            effect: "output changed".into(),
                            status: "pass".into(),
                        };
                        break;
                    }
                }
                Err(e) => {
                    row = cert::NullCheck {
                        name: "perturbed_input".into(),
                        control: format!("{input_name} + one step ({dtype})"),
                        expected: "reject".into(),
                        actual: "error".into(),
                        effect: e,
                        status: "not_tested".into(),
                    };
                    break;
                }
            }
        }
        row
    };

    // Run layout for publish.
    copy_exec(&artifact, &dir.join(format!("{name}-{target}")))?;
    std::fs::copy(&manifest_path, dir.join("manifest.json"))
        .map_err(|e| format!("copy manifest: {e}"))?;
    std::fs::copy(
        &manifest_path,
        dir.join(format!("{name}-{target}.manifest.json")),
    )
    .map_err(|e| format!("copy target manifest: {e}"))?;
    std::fs::write(dir.join(format!("artifact_out.{output_dtype}")), &out_bytes)
        .map_err(|e| format!("write output: {e}"))?;
    let reference_file = format!("reference.{reference_dtype}");
    std::fs::copy(&reference_path, dir.join(&reference_file))
        .map_err(|e| format!("copy reference: {e}"))?;
    if let Some(l) = &listing_path {
        std::fs::copy(l, dir.join("listing.asm")).map_err(|e| format!("copy listing: {e}"))?;
    } else {
        std::fs::write(dir.join("listing.asm"), "# listing not supplied\n")
            .map_err(|e| e.to_string())?;
    }

    // Shape-only payload/outputs for the interface.
    let mut streams = Map::new();
    for i in &inputs {
        let sh = manifest
            .get("shapes")
            .and_then(|m| m.get(i))
            .ok_or_else(|| format!("manifest has no shape for input '{i}'"))?;
        let dtype = input_dtypes.get(i).map(|s| s.as_str()).unwrap_or("f32");
        streams.insert(
            i.clone(),
            json!({"kind": kind_name(dtype), "shape": shape_of(sh)?}),
        );
    }
    std::fs::write(
        dir.join("payload.json"),
        serde_json::to_string_pretty(&json!({"streams": streams})).unwrap_or_default(),
    )
    .map_err(|e| format!("write payload.json: {e}"))?;
    std::fs::write(
        dir.join("outputs.json"),
        serde_json::to_string_pretty(&json!({
            "streams": {output: {"kind": kind_name(&output_dtype), "shape": shape}}
        }))
        .unwrap_or_default(),
    )
    .map_err(|e| format!("write outputs.json: {e}"))?;

    if !exact {
        let s = spec.as_ref().expect("float spec");
        let agreement_json = json!({
            "outputs": {
                output: {
                    "label": s.label,
                    "corr_min": s.corr_min,
                    "max_abs": s.max_abs,
                    "mean_abs": s.mean_abs,
                    "measured": {"corr": corr, "max_abs": max_abs, "mean_abs": mean_abs},
                    "pass": reference_pass
                }
            }
        });
        std::fs::write(
            dir.join("agreement.json"),
            serde_json::to_string_pretty(&agreement_json).unwrap_or_default(),
        )
        .map_err(|e| format!("write agreement.json: {e}"))?;
    }

    let artifact_sha = sha256_hex(&std::fs::read(&artifact).map_err(|e| e.to_string())?);
    let manifest_sha = sha256_hex(&std::fs::read(&manifest_path).map_err(|e| e.to_string())?);
    let reference_sha = sha256_hex(&reference_bytes);
    let output_sha = sha256_hex(&out_bytes);

    let mut artifact_files: Vec<(&str, String)> = vec![
        ("artifact", format!("{name}-{target}")),
        ("manifest", "manifest.json".to_string()),
        ("listing", "listing.asm".to_string()),
        ("payload", "payload.json".to_string()),
        ("outputs", "outputs.json".to_string()),
        ("reference", reference_file.clone()),
        ("output", format!("artifact_out.{output_dtype}")),
    ];
    if !exact {
        artifact_files.push(("agreement", "agreement.json".to_string()));
    }
    let mut artifacts = Vec::new();
    for (role, file) in artifact_files {
        let p = dir.join(&file);
        let bytes = std::fs::read(&p).map_err(|e| format!("{}: {e}", p.display()))?;
        artifacts.push(cert::Artifact {
            role: role.to_string(),
            path: file,
            sha256: sha256_hex(&bytes),
            bytes: bytes.len() as u64,
        });
    }

    let gate_name = if exact {
        "artifact_exact_bytes"
    } else {
        "agreement:corr_max_mean"
    };
    let gate_level = if exact {
        "exact_bytes"
    } else {
        "agreement_class"
    };
    let reference_label = if exact {
        "byte equality with the reference file".to_string()
    } else {
        format!(
            "independent reference: {}",
            spec.as_ref().expect("float spec").label
        )
    };
    let gate_desc = if exact {
        format!("artifact {artifact_sha} dtype {output_dtype} exact bytes")
    } else {
        let s = spec.as_ref().expect("float spec");
        format!(
            "artifact {artifact_sha} bounds corr_min={:?} max_abs={:?} mean_abs={:?}",
            s.corr_min, s.max_abs, s.mean_abs
        )
    };
    let trace = if exact {
        format!(
            "{output}: byte-identical={reference_pass}; repeats={repeats} repeat_pass={repeat_pass}"
        )
    } else {
        format!(
            "{}: corr={corr:.6} max_abs={max_abs:.3e} mean_abs={mean_abs:.3e} reference_pass={reference_pass}; repeats={repeats} repeat_pass={repeat_pass}",
            output
        )
    };
    let mut proves = if exact {
        vec![
            format!(
                "the {target} artifact '{output}' is byte-identical to the reference on the staged inputs"
            ),
            "the artifact and manifest are content-addressed".to_string(),
        ]
    } else {
        let s = spec.as_ref().expect("float spec");
        vec![
            format!(
                "the {target} artifact '{output}' agrees with {} within the declared bounds (corr={corr:.6}, max_abs={max_abs:.3e}, mean_abs={mean_abs:.3e})",
                s.label
            ),
            "the artifact and manifest are content-addressed".to_string(),
        ]
    };
    if repeats > 1 && repeat_pass {
        if exact {
            proves.push(format!(
                "the artifact produced byte-identical output on {repeats} repeated runs of the staged inputs"
            ));
        } else {
            proves.push(format!(
                "the artifact's repeated runs on the staged inputs agree within the declared bounds (worst corr={repeat_corr:.6}, max_abs={repeat_max:.3e}, mean_abs={repeat_mean:.3e})"
            ));
        }
    }
    let mut does_not_prove = if exact {
        vec![
            "the correctness of the reference itself".to_string(),
            "any input outside the staged frame".to_string(),
            "interpreter parity for this graph".to_string(),
            "other targets or backends".to_string(),
        ]
    } else {
        vec![
            "bit equality between the artifact and the reference".to_string(),
            "any input outside the staged frame".to_string(),
            "interpreter parity for this graph".to_string(),
            "other targets or backends".to_string(),
        ]
    };
    if repeats == 1 {
        does_not_prove.push(
            "run-to-run determinism on the same staged input (the artifact was executed once)"
                .to_string(),
        );
    } else if repeat_pass {
        does_not_prove
            .push("run-to-run determinism on inputs other than the staged sample".to_string());
    } else {
        does_not_prove.push(
            "run-to-run determinism on the staged input (the repeat control diverged)".to_string(),
        );
    }
    let contract = if exact {
        format!("'{output}' is byte-identical to the reference on the staged inputs")
    } else {
        let s = spec.as_ref().expect("float spec");
        format!(
            "'{output}' agrees with {} within corr_min={:?}, max_abs={:?}, mean_abs={:?} on the staged inputs",
            s.label, s.corr_min, s.max_abs, s.mean_abs
        )
    };

    let mut c = cert::Certificate {
        schema: "jotnar.certificate".into(),
        schema_version: 2,
        id: format!("artifact/{name}"),
        status: cert::Status::Current,
        outcome: cert::Outcome::Solved,
        verdict: if pass {
            cert::Verdict::Pass
        } else {
            cert::Verdict::Fail
        },
        space: cert::Space {
            label: format!("{name} artifact"),
            map: "listing.asm".into(),
            family: if exact {
                "artifact-exact".into()
            } else {
                "artifact-agreement".into()
            },
            primitive: "prebuilt-artifact".into(),
            sample: cert::Sample {
                seed: 0,
                size: format!("{} staged input(s)", inputs.len()),
                domain: "pre-built artifact".into(),
                forced_corners: vec![output.to_string()],
            },
            reference: reference_label.clone(),
            bounds: vec![
                "one staged sample; no property sweep".into(),
                "no interpreter parity for this graph".into(),
                if repeats > 1 {
                    format!("run-to-run agreement tested with {repeats} runs on the staged sample")
                } else {
                    "run-to-run determinism not tested (single execution)".to_string()
                },
            ],
            hashes: {
                let mut h = std::collections::BTreeMap::new();
                h.insert("artifact".to_string(), artifact_sha.clone());
                h.insert("manifest".to_string(), manifest_sha.clone());
                h.insert("reference".to_string(), reference_sha.clone());
                h.insert("output".to_string(), output_sha.clone());
                h
            },
        },
        proposal: cert::Proposal {
            kind: "prebuilt-artifact".into(),
            candidate: format!("artifact sha256 {artifact_sha}"),
            provenance: {
                let mut p = std::collections::BTreeMap::new();
                p.insert("proposer".to_string(), "jotnar-mcp".to_string());
                p.insert("name".to_string(), name.to_string());
                p
            },
        },
        gate: cert::Gate {
            name: gate_name.into(),
            level: gate_level.into(),
            reference: reference_label,
            frozen_at: "pre-registered".into(),
            gate_sha256: sha256_hex(gate_desc.as_bytes()),
            can_say_no: true,
        },
        witness: cert::Witness {
            map: "listing.asm".into(),
            input: "manifest.json".into(),
            output: format!("artifact_out.{output_dtype}"),
            trace,
        },
        proof: cert::Proof {
            gate: gate_name.into(),
            contract,
        },
        derivation: cert::Derivation {
            trace: if repeats > 1 {
                format!(
                    "run artifact {repeats} times -> compare with the reference -> repeat control -> gate"
                )
            } else if exact {
                "run artifact -> compare bytes with the reference -> exact gate".into()
            } else {
                "run artifact -> compare with the reference -> agreement gate".into()
            },
        },
        lane: Some(cert::LaneRecord {
            lane: if exact { "exact" } else { "acceptance" }.to_string(),
            width: if exact {
                "integer_exact".to_string()
            } else if output_dtype == "f32" {
                "F32".to_string()
            } else {
                "F64".to_string()
            },
            target: target.to_string(),
            m_bits: None,
            residuals: if exact {
                vec!["integer_exact".to_string(), "shape_limits".to_string()]
            } else if output_dtype == "f32" {
                vec![
                    "f32_rounding".to_string(),
                    "fma_contraction".to_string(),
                    "shape_limits".to_string(),
                ]
            } else {
                vec![
                    "f64_rounding".to_string(),
                    "fma_contraction".to_string(),
                    "shape_limits".to_string(),
                ]
            },
            bridge_op_count: 0,
            note: "derived from the certified artifact output dtype and target".to_string(),
        }),
        assumptions: vec![
            "the artifact is the one described by the manifest".into(),
            if exact {
                "the reference is an independent exact output on the same staged inputs".into()
            } else {
                "the reference is an independent run on the same staged inputs".into()
            },
            "the staged input is the sample the claim covers".into(),
        ],
        unknowns: vec![
            "inputs outside the staged sample".into(),
            "interpreter parity for this graph (not run)".into(),
            "other targets".into(),
            if repeats > 1 {
                "run-to-run determinism on inputs outside the staged sample".into()
            } else {
                "run-to-run determinism on the same staged input (single execution)".into()
            },
        ],
        proves,
        does_not_prove,
        falsifiers: vec![cert::Falsifier {
            corruption: falsifier_corruption,
            expected: "fail".into(),
            actual: if f_caught {
                "fail".into()
            } else {
                "pass".into()
            },
            caught_by: falsifier_by,
            not_caught: !f_caught,
        }],
        nulls: vec![repeat_row.clone(), null_row.clone()],
        bench: cert::Bench {
            clock: "monotonic".into(),
            scope: if repeats == 1 {
                "one staged sample".into()
            } else {
                format!("{repeats} runs of one staged sample")
            },
            kind: "wall".into(),
            runs: repeats as u32,
            p50_ms: {
                let mut sorted = timings.clone();
                sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                let mid = sorted.len() / 2;
                if sorted.len() % 2 == 0 {
                    Some(round_ms((sorted[mid - 1] + sorted[mid]) / 2.0))
                } else {
                    Some(sorted[mid])
                }
            },
            p99_ms: None,
            max_ms: Some(timings.iter().cloned().fold(0.0_f64, f64::max)),
            units: "ms".into(),
            note: if repeats == 1 {
                "single sample; not a performance claim".into()
            } else {
                format!("{repeats} runs of one sample; not a performance claim")
            },
        },
        refusal: None,
        provenance: cert::Provenance {
            command: format!("jotnar-mcp certify_artifact {name}"),
            cwd: dir.display().to_string(),
            commit: format!("artifact:{}", &artifact_sha[..12]),
            host: cert::hostname(),
            environment: {
                let mut env = std::collections::BTreeMap::new();
                env.insert("target".to_string(), target.to_string());
                env.insert("output_dtype".to_string(), output_dtype.clone());
                env.insert("reference_dtype".to_string(), reference_dtype.clone());
                env.insert("repeats".to_string(), repeats.to_string());
                env
            },
        },
        artifacts,
        supersedes: None,
        superseded_by: None,
        certificate_sha256: None,
    };
    c.seal();
    let errs = c.validate();
    if !errs.is_empty() {
        return Err(format!("certificate invalid: {}", errs.join("; ")));
    }
    let cert_path = dir.join("certificate.json");
    c.write(&cert_path)
        .map_err(|e| format!("write certificate: {e}"))?;
    let verify = jotnar_lab::doom::verify(&cert_path, true).map_err(|e| e.to_string())?;

    let agreement = if exact {
        Json::Null
    } else {
        let s = spec.as_ref().expect("float spec");
        json!({
            "stream": output,
            "label": s.label,
            "corr": corr,
            "max_abs": max_abs,
            "mean_abs": mean_abs,
            "pass": reference_pass
        })
    };

    Ok(json!({
        "ok": verify.starts_with("PASS"),
        "name": name,
        "certificate": cert_path.display().to_string(),
        "certificate_sha256": c.certificate_sha256.clone().unwrap_or_default(),
        "verify": verify,
        "verdict": if pass { "pass" } else { "fail" },
        "reference_pass": reference_pass,
        "repeats": repeats,
        "repeat": repeat_row.status,
        "repeat_pass": repeat_pass,
        "output_dtype": output_dtype,
        "exact": exact,
        "agreement": agreement,
        "falsifier": if f_caught { "caught" } else { "not_caught" },
        "null": null_row.status,
        "bench_ms": elapsed_ms,
        "dir": dir.display().to_string(),
    }))
}
