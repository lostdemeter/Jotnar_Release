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
    Ok(json!({
        "ok": mismatches.is_empty(),
        "certificate": cert_path.display().to_string(),
        "recorded": recorded,
        "current": current,
        "mismatches": mismatches,
        "note": if mismatches.is_empty() {
            "certificate was produced by this toolchain"
        } else {
            "semantic identity differs; the sealed certificate is historical, not a claim about this toolchain"
        },
    }))
}
