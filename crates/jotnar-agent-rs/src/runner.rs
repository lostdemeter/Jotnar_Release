//! `workspace_run`: execute a Jotnar listing with a JSON payload.
//!
//! There is no Python execution path. Arbitrary scripting is intentionally
//! replaced by the geometric listing runtime; templates cover CSV/text tasks.

use std::path::PathBuf;
use std::process::Command;

use serde_json::{json, Value};

use crate::tools;

fn jotnar_bin() -> Option<PathBuf> {
    for key in ["JOTNAR_JOTNAR_BIN", "JOTNAR_RUNNER"] {
        if let Ok(p) = std::env::var(key) {
            if !p.is_empty() {
                let p = PathBuf::from(p);
                if p.is_file() { return Some(p); }
            }
        }
    }
    for p in [
        tools::state_home().join("bin/jotnar"),
        PathBuf::from(std::env::var("HOME").unwrap_or_default())
            .join(".local/bin/jotnar"),
    ] {
        if p.is_file() { return Some(p); }
    }
    crate::doctor::which("jotnar")
}

pub fn workspace_run(args: &Value) -> Value {
    let ws = tools::workspace_root();
    let run_dir = ws.join(".runner");
    if let Err(e) = std::fs::create_dir_all(&run_dir) {
        return json!({"ok": false, "error": e.to_string()});
    }

    let listing_path = if let Some(text) = args.get("listing")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
    {
        let p = run_dir.join("listing.asm");
        if let Err(e) = std::fs::write(&p, text) {
            return json!({"ok": false, "error": e.to_string()});
        }
        p
    } else {
        let file = match args.get("file").and_then(Value::as_str) {
            Some(f) if !f.is_empty() => f,
            _ => return json!({"ok": false,
                "error": "provide file (a Jotnar listing) or listing text"}),
        };
        if file.ends_with(".py") {
            return json!({"ok": false, "sandbox": "jotnar",
                "error": "Python execution is not supported",
                "hint": "write a Jotnar listing (.asm) or use template_run"});
        }
        match tools::resolve_read(file, &[ws.clone()]) {
            Ok(p) => p,
            Err(e) => return json!({"ok": false, "error": e}),
        }
    };

    let payload = args.get("payload").cloned()
        .unwrap_or_else(|| json!({"streams": {}}));
    let payload = if payload.get("streams").is_some() {
        payload
    } else {
        json!({"streams": payload})
    };
    let payload_path = run_dir.join("payload.json");
    if let Err(e) = std::fs::write(&payload_path,
        serde_json::to_string(&payload).unwrap_or_default()) {
        return json!({"ok": false, "error": e.to_string()});
    }

    let out_path = run_dir.join("out.json");
    let _ = std::fs::remove_file(&out_path);
    let outputs: Vec<String> = args.get("outputs").and_then(Value::as_array)
        .map(|a| a.iter().filter_map(Value::as_str).map(str::to_string)
            .collect())
        .unwrap_or_else(|| vec!["OUT".to_string()]);

    let bin = match jotnar_bin() {
        Some(b) => b,
        None => return json!({"ok": false, "sandbox": "jotnar",
            "error": "jotnar binary not found",
            "hint": "set JOTNAR_JOTNAR_BIN or install/bundle the jotnar binary"}),
    };
    let mut cmd = Command::new(&bin);
    cmd.arg("run").arg(&listing_path)
        .arg("--payload").arg(&payload_path)
        .arg("--out").arg(&out_path)
        .arg("--outputs").arg(outputs.join(","));
    let output = match cmd.output() {
        Ok(o) => o,
        Err(e) => return json!({"ok": false, "sandbox": "jotnar",
            "error": format!("run {}: {e}", bin.display())}),
    };
    let stdout = String::from_utf8_lossy(&output.stdout).to_string();
    let stderr = String::from_utf8_lossy(&output.stderr).to_string();
    if !output.status.success() {
        return json!({"ok": false, "sandbox": "jotnar",
            "exit": output.status.code(),
            "stdout": stdout, "stderr": stderr,
            "detail": stderr.lines().last().unwrap_or("jotnar run failed")});
    }
    let streams: Value = std::fs::read_to_string(&out_path)
        .ok()
        .and_then(|t| serde_json::from_str(&t).ok())
        .unwrap_or(Value::Null);
    let files: Vec<String> = ["listing.asm", "payload.json", "out.json"]
        .iter().map(|n| run_dir.join(n).to_string_lossy().to_string())
        .collect();
    json!({"ok": true, "sandbox": "jotnar", "runner": bin.to_string_lossy(),
           "file": listing_path.to_string_lossy(), "outputs": streams,
           "stdout": stdout, "stderr": stderr, "files": files})
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_python() {
        let r = workspace_run(&json!({"file": "x.py"}));
        assert_eq!(r["ok"], json!(false));
        assert!(r["error"].as_str().unwrap().contains("Python"));
    }
}
