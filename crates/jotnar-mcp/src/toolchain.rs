//! Toolchain identity: the semantics a certificate was produced under.
//!
//! A certificate already binds its listing, payload, outputs, and artifacts.
//! That is not enough across a *semantic* change: if `ADD` changes and the
//! mnemonic set does not, every listing and hash can stay the same while its
//! meaning changes. This module records the identity that produced the run —
//! upstream commit, mnemonic-registry hash, and the applied-ops ledger — so a
//! re-run after a numeric change is distinguishable from a re-certification
//! of the same semantics.

use std::path::Path;

use serde_json::{json, Value as Json};

use crate::certify::sha256_hex;

/// Current toolchain identity, derived from the running binary and checkout.
/// No literal versions: every field is computed from the thing it names.
pub fn identity() -> Json {
    let reg = jotnar::ops::registry();
    let names = reg.names();
    let registry_sha256 = sha256_hex(names.join("\n").as_bytes());

    // An optional applied-ops ledger in the checkout's git dir records which
    // semantic patches were applied, so a new numeric patch changes this hash
    // even when HEAD does not. A fresh clone without the ledger records "none".
    let ledger = crate::ctx().root.join(".git/jotnar-ops-applied");
    let (ops_ledger_sha256, ops_ledger_entries) = match std::fs::read(&ledger) {
        Ok(bytes) => (
            sha256_hex(&bytes),
            String::from_utf8_lossy(&bytes)
                .lines()
                .filter(|l| !l.trim().is_empty())
                .count(),
        ),
        Err(_) => ("none".to_string(), 0),
    };

    json!({
        "jotnar_commit": jotnar::BUILD_GIT_HASH,
        "mcp_version": env!("CARGO_PKG_VERSION"),
        "registry_sha256": registry_sha256,
        "registry_count": reg.len(),
        "ops_ledger_sha256": ops_ledger_sha256,
        "ops_ledger_entries": ops_ledger_entries,
    })
}

/// Re-read a certificate's toolchain identity and compare it to the current
/// binary. A mismatch means the certificate was produced by different numeric
/// semantics; it is still a sealed historical claim, but it is not a claim
/// about this toolchain.
pub fn verify_at(cert_path: &Path) -> Result<Json, String> {
    let text =
        std::fs::read_to_string(cert_path).map_err(|e| format!("{}: {e}", cert_path.display()))?;
    let cert: Json = serde_json::from_str(&text).map_err(|e| e.to_string())?;
    let recorded = cert.get("toolchain").ok_or_else(|| {
        "certificate has no toolchain identity (produced before toolchain recording)".to_string()
    })?;
    let dir = cert_path.parent().unwrap_or(Path::new("."));
    let doc_path = dir.join("toolchain.json");
    let doc: Json = serde_json::from_str(
        &std::fs::read_to_string(&doc_path).map_err(|e| format!("{}: {e}", doc_path.display()))?,
    )
    .map_err(|e| e.to_string())?;
    if &doc != recorded {
        return Err("certificate toolchain does not match toolchain.json".into());
    }

    let current = identity();
    let keys = [
        "jotnar_commit",
        "mcp_version",
        "registry_sha256",
        "registry_count",
        "ops_ledger_sha256",
        "ops_ledger_entries",
    ];
    let mut mismatches = Vec::new();
    for k in keys {
        if recorded.get(k) != current.get(k) {
            mismatches.push(format!(
                "{k}: recorded={} current={}",
                recorded.get(k).cloned().unwrap_or(Json::Null),
                current.get(k).cloned().unwrap_or(Json::Null)
            ));
        }
    }
    let lane_check = verify_lane(&cert, dir);
    if !lane_check["ok"].as_bool().unwrap_or(false) {
        if let Some(rows) = lane_check["mismatches"].as_array() {
            for r in rows {
                if let Some(s) = r.as_str() {
                    mismatches.push(s.to_string());
                }
            }
        }
    }
    Ok(json!({
        "ok": mismatches.is_empty(),
        "certificate": cert_path.display().to_string(),
        "recorded": recorded,
        "current": current,
        "mismatches": mismatches,
        "lane": lane_check,
        "note": if mismatches.is_empty() {
            "certificate was produced by this toolchain"
        } else {
            "semantic identity differs; the sealed certificate is historical, not a claim about this toolchain"
        },
    }))
}

/// Check the recorded lane/width/target against the emitted manifests.
///
/// A certificate without a `lane` block predates lane recording: it is
/// reported as `not_recorded`, never silently accepted as current.
pub fn verify_lane(cert: &Json, dir: &Path) -> Json {
    let not_recorded = |why: &str| {
        json!({
            "ok": false,
            "status": "not_recorded",
            "mismatches": [why],
            "recorded": cert.get("lane").cloned().unwrap_or(Json::Null),
        })
    };
    let Some(lane) = cert.get("lane").filter(|v| v.is_object()) else {
        return not_recorded(
            "certificate has no lane object (produced before lane recording, or lane:null); it is historical, not current",
        );
    };
    let recorded_lane = lane.get("lane").and_then(|v| v.as_str()).unwrap_or("");
    let recorded_target = lane.get("target").and_then(|v| v.as_str()).unwrap_or("");
    let recorded_width = lane.get("width").and_then(|v| v.as_str()).unwrap_or("");
    if !matches!(recorded_lane, "exact" | "acceptance") {
        return not_recorded("certificate lane.lane is missing or not exact/acceptance");
    }
    if recorded_target.is_empty() || recorded_width.is_empty() {
        return not_recorded("certificate lane.target/width is empty");
    }

    let mut manifests = Vec::new();
    if let Some(arts) = cert.get("artifacts").and_then(|v| v.as_array()) {
        for a in arts {
            let role = a.get("role").and_then(|v| v.as_str()).unwrap_or("");
            if role.starts_with("manifest:") {
                if let Some(p) = a.get("path").and_then(|v| v.as_str()) {
                    manifests.push((role.to_string(), p.to_string()));
                }
            }
        }
    }
    if manifests.is_empty() {
        let fallback = dir.join("manifest.json");
        if fallback.exists() {
            manifests.push(("manifest".into(), fallback.display().to_string()));
        }
    }
    if manifests.is_empty() {
        return json!({
            "ok": false,
            "status": "mismatch",
            "recorded": lane,
            "manifests": [],
            "mismatches": ["no emitted manifest is cited, so the recorded lane cannot be checked against an artifact"],
        });
    }

    let mut mismatches = Vec::new();
    let mut seen = Vec::new();
    let mut matched_target = false;
    for (role, path) in manifests {
        let raw = Path::new(&path);
        let path = if raw.is_absolute() {
            raw.to_path_buf()
        } else {
            dir.join(raw)
        };
        let Ok(text) = std::fs::read_to_string(&path) else {
            mismatches.push(format!("{role}: cannot read manifest {}", path.display()));
            continue;
        };
        let Ok(m) = serde_json::from_str::<Json>(&text) else {
            mismatches.push(format!("{role}: manifest {} is not JSON", path.display()));
            continue;
        };
        let mtarget = m.get("target").and_then(|v| v.as_str()).unwrap_or("");
        let dtype = m.get("dtype").and_then(|v| v.as_str()).unwrap_or("");
        let is_executed = mtarget == recorded_target;
        if is_executed {
            matched_target = true;
            let expected: Option<&str> = if recorded_width.starts_with("T2") {
                Some("t2")
            } else if recorded_width == "F32" {
                Some("f32")
            } else if recorded_width == "F64" {
                Some("f64")
            } else if recorded_width == "integer_exact" {
                if matches!(dtype, "f32" | "f64") {
                    mismatches.push(format!(
                        "{role}: recorded lane is integer_exact but the manifest dtype is '{dtype}' (a float run)"
                    ));
                }
                None
            } else {
                mismatches.push(format!(
                    "{role}: recorded lane width '{recorded_width}' is not a known representation"
                ));
                None
            };
            if let Some(want) = expected {
                if dtype != want {
                    mismatches.push(format!(
                        "{role}: manifest dtype '{dtype}' does not match recorded lane width '{recorded_width}' (expected '{want}')"
                    ));
                }
            }
        }
        seen.push(json!({
            "role": role,
            "target": mtarget,
            "dtype": dtype,
            "executed": is_executed,
        }));
    }
    if !matched_target {
        mismatches.push(format!(
            "no manifest belongs to the recorded executed target '{recorded_target}'"
        ));
    }
    json!({
        "ok": mismatches.is_empty(),
        "status": if mismatches.is_empty() { "checked" } else { "mismatch" },
        "recorded": lane,
        "manifests": seen,
        "mismatches": mismatches,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sandbox(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "jotnar-lane-{}-{tag}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn lane_record_is_checked_against_its_own_manifest() {
        let dir = sandbox("match");
        let rust = dir.join("run-rust.manifest.json");
        let nonfpu = dir.join("run-nonfpu.manifest.json");
        std::fs::write(&rust, r#"{"target":"rust","dtype":"f64"}"#).unwrap();
        std::fs::write(&nonfpu, r#"{"target":"nonfpu","dtype":"u64"}"#).unwrap();
        // A default multi-target certificate cites both manifests. Only the
        // executed target is compared; the other must not produce a false
        // mismatch.
        let cert = json!({
            "lane": {"lane":"acceptance","width":"F64","target":"rust","residuals":["f64_rounding"]},
            "artifacts": [
                {"role":"manifest:rust","path":"run-rust.manifest.json"},
                {"role":"manifest:nonfpu","path":"run-nonfpu.manifest.json"}
            ]
        });
        let r = verify_lane(&cert, &dir);
        assert_eq!(r["ok"], true, "{r}");
        assert_eq!(r["manifests"].as_array().unwrap().len(), 2);

        // A recorded F32 lane over an f64 manifest is a mismatch.
        let cert = json!({
            "lane": {"lane":"acceptance","width":"F32","target":"rust","residuals":["f32_rounding"]},
            "artifacts": [{"role":"manifest:rust","path":"run-rust.manifest.json"}]
        });
        let r = verify_lane(&cert, &dir);
        assert_eq!(r["ok"], false, "{r}");
        assert!(r["mismatches"][0].as_str().unwrap().contains("dtype"));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn integer_exact_over_a_float_manifest_is_a_mismatch() {
        let dir = sandbox("integer");
        std::fs::write(dir.join("m.json"), r#"{"target":"rust","dtype":"f64"}"#).unwrap();
        let cert = json!({
            "lane": {"lane":"exact","width":"integer_exact","target":"rust","residuals":["integer_exact"]},
            "artifacts": [{"role":"manifest:rust","path":"m.json"}]
        });
        let r = verify_lane(&cert, &dir);
        assert_eq!(r["ok"], false, "{r}");
        assert!(r["mismatches"][0]
            .as_str()
            .unwrap()
            .contains("integer_exact"));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn empty_or_absent_lane_is_not_checked() {
        let dir = sandbox("missing");
        for cert in [json!({}), json!({"lane": null}), json!({"lane": {}})] {
            let r = verify_lane(&cert, &dir);
            assert_eq!(r["ok"], false, "{r}");
            assert_eq!(r["status"], "not_recorded", "{r}");
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn no_manifest_is_a_mismatch_not_checked() {
        let dir = sandbox("nomanifest");
        let cert = json!({
            "lane": {"lane":"acceptance","width":"F64","target":"rust","residuals":["f64_rounding"]},
            "artifacts": []
        });
        let r = verify_lane(&cert, &dir);
        assert_eq!(r["ok"], false, "{r}");
        assert_eq!(r["status"], "mismatch", "{r}");
        std::fs::remove_dir_all(&dir).ok();
    }
}
