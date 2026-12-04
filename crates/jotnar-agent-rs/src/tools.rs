//! Rust implementations of the easy agent tools.
//!
//! Covers calc, now, echo, plot, image, workspace list/read/write, verify
//! (file/text/json/value/image), CSV statistics, native templates,
//! remember/recall, and audio tools. There is no Python execution sandbox.

use std::env;
use std::fs::{self, OpenOptions};
use std::sync::Mutex;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use regex::Regex;
use serde_json::{json, Value};

use crate::calc;

pub const TOOL_NAMES: &[&str] = &[
    "calc", "now", "echo", "plot", "image", "workspace_list",
    "workspace_read", "workspace_write", "workspace_run", "verify", "csv_stats",
    "template_list", "template_run", "remember", "recall", "transcribe",
    "say", "audio_devices",
];

static LAST_ARTIFACT: Mutex<Option<String>> = Mutex::new(None);

pub fn set_last_artifact(path: &str) {
    if let Ok(mut g) = LAST_ARTIFACT.lock() {
        *g = Some(path.to_string());
    }
}

pub fn last_artifact() -> Option<String> {
    LAST_ARTIFACT.lock().ok().and_then(|g| g.clone())
}

pub fn plot_root() -> PathBuf {
    let p = env::var_os("JOTNAR_PLOT_DIR")
        .or_else(|| env::var_os("QWEN_PLOT_DIR"))
        .map(PathBuf::from)
        .unwrap_or_else(|| workspace_root().join("plots"));
    fs::create_dir_all(&p).ok();
    fs::canonicalize(&p).unwrap_or(p)
}

fn home() -> PathBuf {
    env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."))
}

pub fn state_home() -> PathBuf {
    env::var_os("JOTNAR_HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| home().join(".local/share/jotnar-agent"))
}

pub fn workspace_root() -> PathBuf {
    let p = env::var_os("JOTNAR_WORKSPACE")
        .or_else(|| env::var_os("QWEN_WORKSPACE"))
        .map(PathBuf::from)
        .unwrap_or_else(|| state_home().join("workspace"));
    fs::create_dir_all(&p).ok();
    fs::canonicalize(&p).unwrap_or(p)
}

pub fn resolve_read(path: &str, roots: &[PathBuf])
    -> Result<PathBuf, String> {
    if path.is_empty() {
        return Err("missing path".into());
    }
    let bases: Vec<PathBuf> = if Path::new(path).is_absolute() {
        vec![PathBuf::from(path)]
    } else {
        roots.iter().map(|r| r.join(path)).collect()
    };
    for base in bases {
        if let Ok(c) = fs::canonicalize(&base) {
            if roots.iter().any(|r| c == *r || c.starts_with(r)) {
                return Ok(c);
            }
        }
    }
    Err(format!("{}: not found under the allowed roots", path))
}

fn resolve_existing(path: &str) -> Result<PathBuf, String> {
    if path.is_empty() {
        return Err("missing path".into());
    }
    let root = workspace_root();
    let p = if Path::new(path).is_absolute() {
        PathBuf::from(path)
    } else {
        root.join(path)
    };
    let c = fs::canonicalize(&p)
        .map_err(|e| format!("{}: {e}", p.display()))?;
    if c == root || c.starts_with(&root) {
        Ok(c)
    } else {
        Err("path is outside the workspace".into())
    }
}

pub fn resolve_write(path: &str) -> Result<PathBuf, String> {
    if path.is_empty() {
        return Err("missing path".into());
    }
    let root = workspace_root();
    let p = if Path::new(path).is_absolute() {
        PathBuf::from(path)
    } else {
        root.join(path)
    };
    let parent = p.parent().map(PathBuf::from).unwrap_or_else(|| root.clone());
    fs::create_dir_all(&parent)
        .map_err(|e| format!("{}: {e}", parent.display()))?;
    let pc = fs::canonicalize(&parent)
        .map_err(|e| format!("{}: {e}", parent.display()))?;
    if !(pc == root || pc.starts_with(&root)) {
        return Err("write path is outside the workspace".into());
    }
    let name = p.file_name().ok_or("missing file name")?;
    Ok(pc.join(name))
}

fn num(v: f64) -> Value {
    if v.fract() == 0.0 && v.abs() < 9.0e15 {
        json!(v as i64)
    } else {
        json!(v)
    }
}

pub fn specs() -> Value {
    json!([
        {"name":"calc","description":"Evaluate a safe arithmetic expression (numbers, + - * / // % **, parentheses).","input_schema":{"type":"object","properties":{"expression":{"type":"string"}},"required":["expression"]}},
        {"name":"now","description":"Return the current UTC time.","input_schema":{"type":"object","properties":{}}},
        {"name":"echo","description":"Echo back a string.","input_schema":{"type":"object","properties":{"text":{"type":"string"}},"required":["text"]}},
        {"name":"plot","description":"Render a line/bar/scatter plot to PNG. Use expr with x_min/x_max/steps (e.g. expr \"x**2\", x_min 0, x_max 10, steps 11), or x/y arrays. Do not compute x with calc.","input_schema":{"type":"object","properties":{"kind":{"type":"string"},"expr":{"type":"string"},"x":{"type":"array"},"y":{"type":"array"},"x_min":{"type":"number"},"x_max":{"type":"number"},"steps":{"type":"integer"},"name":{"type":"string"},"title":{"type":"string"}}}},
        {"name":"image","description":"Inspect or transform the last plot image. Omit input_path or use \"last\". Ops: info, grayscale, edges, blur, resize, crop, rotate, threshold.","input_schema":{"type":"object","properties":{"op":{"type":"string"},"input_path":{"type":"string"},"name":{"type":"string"},"radius":{"type":"number"},"width":{"type":"integer"},"height":{"type":"integer"},"box":{"type":"array"},"degrees":{"type":"number"},"threshold":{"type":"integer"}}}},
        {"name":"workspace_list","description":"List files in the workspace.","input_schema":{"type":"object","properties":{"path":{"type":"string"},"recursive":{"type":"boolean"},"limit":{"type":"integer"}}}},
        {"name":"workspace_read","description":"Read a workspace text file.","input_schema":{"type":"object","properties":{"path":{"type":"string"},"max_chars":{"type":"integer"}},"required":["path"]}},
        {"name":"workspace_run","description":"Run a Jotnar listing (.asm) with a JSON payload. Python is not supported.","input_schema":{"type":"object","properties":{"file":{"type":"string"},"listing":{"type":"string"},"payload":{"type":"object"},"outputs":{"type":"array","items":{"type":"string"}},"timeout_s":{"type":"integer"}}}},
        {"name":"workspace_write","description":"Write or append a workspace file.","input_schema":{"type":"object","properties":{"path":{"type":"string"},"text":{"type":"string"},"lines":{"type":"array","items":{"type":"string"}},"append":{"type":"boolean"},"trailing_newline":{"type":"boolean"}},"required":["path"]}},
        {"name":"csv_stats","description":"Statistics for a numeric CSV column.","input_schema":{"type":"object","properties":{"path":{"type":"string"},"column":{"type":"string"},"group_by":{"type":"string"},"out":{"type":"string"}},"required":["path","column"]}},
        {"name":"template_list","description":"List native templates.","input_schema":{"type":"object","properties":{}}},
        {"name":"template_run","description":"Run a native template. Names: csv_mean, csv_group_mean, csv_plot, csv_filter, json_summary, text_upper, sum_numbers, text_wordcount.","input_schema":{"type":"object","properties":{"name":{"type":"string"},"args":{"type":"object"}},"required":["name"]}},
        {"name":"verify","description":"Verify a file/text/json/value/image artifact.","input_schema":{"type":"object","properties":{"check":{"type":"string"},"path":{"type":"string"},"contains":{"type":"string"},"regex":{"type":"string"},"keys":{"type":"array","items":{"type":"string"}},"value":{},"expected":{},"tol":{"type":"number"},"min_bytes":{"type":"integer"},"checks":{"type":"array"}}}},
        {"name":"remember","description":"Append a durable note to the Rust shell memory.","input_schema":{"type":"object","properties":{"text":{"type":"string"},"tags":{"type":"array","items":{"type":"string"}}},"required":["text"]}},
        {"name":"recall","description":"Search the Rust shell memory.","input_schema":{"type":"object","properties":{"query":{"type":"string"},"limit":{"type":"integer"}}}},
        {"name":"transcribe","description":"Transcribe a WAV file to text with whisper.cpp.","input_schema":{"type":"object","properties":{"path":{"type":"string"},"model":{"type":"string"},"language":{"type":"string"}},"required":["path"]}},
        {"name":"say","description":"Synthesize speech to a WAV file with Piper; optionally play it.","input_schema":{"type":"object","properties":{"text":{"type":"string"},"voice":{"type":"string"},"config":{"type":"string"},"output":{"type":"string"},"play":{"type":"boolean"},"speaker_id":{"type":"integer"},"length_scale":{"type":"number"}},"required":["text"]}},
        {"name":"audio_devices","description":"List audio sinks/sources and defaults.","input_schema":{"type":"object","properties":{}}}
    ])
}

pub fn call(name: &str, args: &Value) -> Value {
    match name {
        "calc" => {
            let expr = args.get("expression").and_then(Value::as_str)
                .unwrap_or("").trim();
            if expr.is_empty() {
                return json!({"error": "missing expression"});
            }
            match calc::eval(expr) {
                Ok(v) => json!({"expression": expr, "result": num(v)}),
                Err(e) => json!({"error": e}),
            }
        }
        "now" => json!({"utc": now_utc()}),
        "echo" => json!({"text": args.get("text").and_then(Value::as_str)
            .unwrap_or("")}),
        "plot" => crate::media::plot(args),
        "image" => crate::media::image(args),
        "workspace_list" => workspace_list(args),
        "workspace_read" => workspace_read(args),
        "workspace_write" => workspace_write(args),
        "workspace_run" => crate::runner::workspace_run(args),
        "verify" => verify(args),
        "csv_stats" => crate::data::csv_stats(args),
        "template_list" => crate::data::template_list(args),
        "template_run" => crate::data::template_run(args),
        "remember" => remember(args),
        "recall" => recall(args),
        "transcribe" => crate::audio::transcribe(args),
        "say" => crate::audio::say(args),
        "audio_devices" => crate::audio::devices(args),
        other => json!({"error": format!("unknown tool {other:?}")}),
    }
}

pub fn now_utc() -> String {
    let secs = SystemTime::now().duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400);
    let (y, m, d) = civil_from_days(days);
    format!("{:04}-{:02}-{:02}T{:02}:{:02}:{:02}Z",
            y, m, d, rem / 3600, (rem % 3600) / 60, rem % 60)
}

fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = (if mp < 10 { mp + 3 } else { mp - 9 }) as u32;
    (if m <= 2 { y + 1 } else { y }, m, d)
}

fn workspace_list(args: &Value) -> Value {
    let root = workspace_root();
    let base = match resolve_existing(
        args.get("path").and_then(Value::as_str).unwrap_or(".")) {
        Ok(p) => p,
        Err(e) => return json!({"error": e}),
    };
    if !base.is_dir() {
        return json!({"error": "not a directory"});
    }
    let recursive = args.get("recursive").and_then(Value::as_bool)
        .unwrap_or(false);
    let mut entries: Vec<(String, Option<u64>)> = Vec::new();
    let walk = |dir: &Path, entries: &mut Vec<(String, Option<u64>)>| {
        if let Ok(rd) = fs::read_dir(dir) {
            for e in rd.flatten() {
                let p = e.path();
                let rel = p.strip_prefix(&root).unwrap_or(&p)
                    .to_string_lossy().to_string();
                if p.is_dir() {
                    entries.push((rel, None));
                } else if p.is_file() {
                    entries.push((rel, p.metadata().ok().map(|m| m.len())));
                }
            }
        }
    };
    if recursive {
        fn rec(dir: &Path, root: &Path, out: &mut Vec<(String, Option<u64>)>) {
            if let Ok(rd) = fs::read_dir(dir) {
                for e in rd.flatten() {
                    let p = e.path();
                    if p.is_dir() {
                        rec(&p, root, out);
                    } else if p.is_file() {
                        let rel = p.strip_prefix(root).unwrap_or(&p)
                            .to_string_lossy().to_string();
                        out.push((rel, p.metadata().ok().map(|m| m.len())));
                    }
                }
            }
        }
        rec(&base, &root, &mut entries);
    } else {
        walk(&base, &mut entries);
    }
    entries.sort_by(|a, b| a.0.cmp(&b.0));
    let count = entries.len();
    let limit = args.get("limit").and_then(Value::as_u64).unwrap_or(200) as usize;
    let rows: Vec<Value> = entries.into_iter().take(limit).map(|(p, b)| {
        json!({"path": p, "bytes": b})
    }).collect();
    json!({"root": root.to_string_lossy(), "entries": rows, "count": count})
}

fn workspace_read(args: &Value) -> Value {
    let p = match resolve_existing(
        args.get("path").and_then(Value::as_str).unwrap_or("")) {
        Ok(p) => p,
        Err(e) => return json!({"error": e}),
    };
    let raw = match fs::read(&p) {
        Ok(b) => b,
        Err(e) => return json!({"error": format!("{}: {e}", p.display())}),
    };
    let text = String::from_utf8_lossy(&raw);
    let max_chars = args.get("max_chars").and_then(Value::as_u64)
        .unwrap_or(20_000) as usize;
    let chars = text.chars().count();
    let out: String = text.chars().take(max_chars).collect();
    json!({"path": p.to_string_lossy(), "bytes": raw.len(), "chars": chars,
           "text": out, "truncated": chars > max_chars})
}

fn workspace_write(args: &Value) -> Value {
    let p = match resolve_write(
        args.get("path").and_then(Value::as_str).unwrap_or("")) {
        Ok(p) => p,
        Err(e) => return json!({"error": e}),
    };
    let text = if let Some(lines) = args.get("lines").and_then(Value::as_array) {
        let mut t = lines.iter()
            .map(|x| x.as_str().map(str::to_string)
                .unwrap_or_else(|| x.to_string()))
            .collect::<Vec<_>>().join("\n");
        if args.get("trailing_newline").and_then(Value::as_bool)
            .unwrap_or(true) {
            t.push('\n');
        }
        t
    } else {
        args.get("text").and_then(Value::as_str).unwrap_or("").to_string()
    };
    let append = args.get("append").and_then(Value::as_bool).unwrap_or(false);
    let mut opts = OpenOptions::new();
    opts.create(true).write(true);
    if append { opts.append(true); } else { opts.truncate(true); }
    let mut f = match opts.open(&p) {
        Ok(f) => f,
        Err(e) => return json!({"error": format!("{}: {e}", p.display())}),
    };
    if let Err(e) = f.write_all(text.as_bytes()) {
        return json!({"error": e.to_string()});
    }
    json!({"ok": true, "path": p.to_string_lossy(),
           "bytes": text.len(), "append": append})
}

fn verify(args: &Value) -> Value {
    let kind = args.get("check").or_else(|| args.get("kind"))
        .and_then(Value::as_str).unwrap_or("");
    if kind == "all" {
        let checks = match args.get("checks").and_then(Value::as_array) {
            Some(c) if !c.is_empty() => c,
            _ => return json!({"error": "all needs a non-empty checks list"}),
        };
        let results: Vec<Value> = checks.iter().map(verify).collect();
        let failed = results.iter().filter(|r| {
            !r.get("ok").and_then(Value::as_bool).unwrap_or(false)
        }).count();
        return json!({"ok": failed == 0, "check": "all", "results": results,
                      "detail": format!("{failed} of {} checks failed",
                                        results.len())});
    }
    if kind == "file" {
        let p = match resolve_existing(
            args.get("path").and_then(Value::as_str).unwrap_or("")) {
            Ok(p) => p,
            Err(e) => return json!({"ok": false, "check": "file",
                                    "exists": false, "detail": e}),
        };
        if !p.is_file() {
            return json!({"ok": false, "check": "file",
                          "path": p.to_string_lossy(), "exists": false,
                          "detail": "missing", "hint": "create the file"});
        }
        let size = p.metadata().map(|m| m.len()).unwrap_or(0);
        let minb = args.get("min_bytes").and_then(Value::as_u64).unwrap_or(0);
        let ok = size >= minb;
        return json!({"ok": ok, "check": "file", "path": p.to_string_lossy(),
                      "exists": true, "bytes": size, "min_bytes": minb,
                      "detail": format!("{size} bytes (min {minb})"),
                      "hint": if ok { "".to_string() } else {
                          format!("file is {size} bytes, need at least {minb}")
                      }});
    }
    if kind == "text" {
        let p = match resolve_existing(
            args.get("path").and_then(Value::as_str).unwrap_or("")) {
            Ok(p) => p,
            Err(e) => return json!({"ok": false, "check": "text",
                                    "detail": e}),
        };
        let text = match fs::read_to_string(&p) {
            Ok(t) => t,
            Err(e) => return json!({"ok": false, "check": "text",
                                    "path": p.to_string_lossy(),
                                    "detail": format!("cannot read file: {e}"),
                                    "hint": "create the file"}),
        };
        let mut ok = true;
        let mut details = Vec::new();
        if let Some(c) = args.get("contains").and_then(Value::as_str) {
            if !text.contains(c) {
                ok = false;
                details.push(format!("contains {c:?} not found"));
            }
        }
        if let Some(r) = args.get("regex").and_then(Value::as_str) {
            match Regex::new(r) {
                Ok(re) => if !re.is_match(&text) {
                    ok = false;
                    details.push(format!("regex {r:?} did not match"));
                },
                Err(e) => {
                    ok = false;
                    details.push(format!("bad regex {r:?}: {e}"));
                }
            }
        }
        let sample: String = text.chars().take(200).collect();
        let mut detail = if details.is_empty() {
            "ok".to_string()
        } else { details.join("; ") };
        if !ok {
            detail.push_str(&format!("; file starts with: {sample:?}"));
        }
        return json!({"ok": ok, "check": "text",
                      "path": p.to_string_lossy(), "chars": text.chars().count(),
                      "sample": sample, "detail": detail,
                      "hint": if ok { "".to_string() } else {
                          "check the file contents/format".to_string()
                      }});
    }
    if kind == "json" {
        let p = match resolve_existing(
            args.get("path").and_then(Value::as_str).unwrap_or("")) {
            Ok(p) => p,
            Err(e) => return json!({"ok": false, "check": "json",
                                    "detail": e}),
        };
        let data: Value = match fs::read_to_string(&p)
            .ok().and_then(|t| serde_json::from_str(&t).ok()) {
            Some(v) => v,
            None => return json!({"ok": false, "check": "json",
                                  "path": p.to_string_lossy(),
                                  "detail": "invalid JSON",
                                  "hint": "write valid JSON"}),
        };
        let keys: Vec<String> = args.get("keys").and_then(Value::as_array)
            .map(|a| a.iter().filter_map(|v| v.as_str()
                .map(str::to_string)).collect())
            .unwrap_or_default();
        let missing: Vec<String> = keys.iter().filter(|k| {
            data.get(k.as_str()).is_none()
        }).cloned().collect();
        let actual_keys: Option<Vec<String>> = data.as_object()
            .map(|o| o.keys().cloned().collect());
        return json!({"ok": missing.is_empty(), "check": "json",
                      "path": p.to_string_lossy(), "keys": actual_keys,
                      "missing": missing,
                      "detail": if missing.is_empty() { "ok".to_string() }
                      else { format!("missing keys: {missing:?}") }});
    }
    if kind == "value" {
        let val = args.get("value").cloned().unwrap_or(Value::Null);
        let exp = args.get("expected").cloned().unwrap_or(Value::Null);
        let tol = args.get("tol").and_then(Value::as_f64).unwrap_or(0.0);
        let (ok, delta) = match (val.as_f64(), exp.as_f64()) {
            (Some(a), Some(b)) => {
                let d = (a - b).abs();
                (d <= tol, Some(d))
            }
            _ => (val == exp, None),
        };
        return json!({"ok": ok, "check": "value", "value": val,
                      "expected": exp, "tol": tol, "delta": delta,
                      "detail": format!("value {val} vs expected {exp}")});
    }
    if kind == "image" {
        let p = match resolve_read(
            args.get("path").and_then(Value::as_str).unwrap_or(""),
            &[workspace_root(), plot_root()]) {
            Ok(p) => p,
            Err(e) => return json!({"ok": false, "check": "image",
                                    "detail": e}),
        };
        let (w, h) = match image::image_dimensions(&p) {
            Ok(d) => d,
            Err(e) => return json!({"ok": false, "check": "image",
                "path": p.to_string_lossy(),
                "detail": format!("cannot read image: {e}")}),
        };
        let ew = args.get("width").and_then(Value::as_u64).unwrap_or(0);
        let eh = args.get("height").and_then(Value::as_u64).unwrap_or(0);
        let ok = (ew == 0 || w == ew as u32) && (eh == 0 || h == eh as u32);
        return json!({"ok": ok, "check": "image",
                      "path": p.to_string_lossy(), "width": w, "height": h,
                      "expected_width": ew, "expected_height": eh,
                      "detail": format!("{w}x{h}"),
                      "hint": if ok { "".to_string() } else {
                          format!("image is {w}x{h}") }});
    }
    json!({"ok": false, "check": kind,
           "error": format!("verify check {kind:?} is not implemented in Rust yet")})
}

fn memory_path() -> PathBuf {
    let p = state_home().join("memory").join("rust.jsonl");
    if let Some(parent) = p.parent() {
        fs::create_dir_all(parent).ok();
    }
    p
}

fn remember(args: &Value) -> Value {
    let text = args.get("text").and_then(Value::as_str).unwrap_or("");
    if text.is_empty() {
        return json!({"error": "missing text"});
    }
    let tags: Vec<String> = args.get("tags").and_then(Value::as_array)
        .map(|a| a.iter().filter_map(|v| v.as_str()
            .map(str::to_string)).collect())
        .unwrap_or_default();
    let ts = now_utc();
    let rec = json!({"ts": ts, "text": text, "tags": tags});
    let p = memory_path();
    let mut f = match OpenOptions::new().create(true).append(true).open(&p) {
        Ok(f) => f,
        Err(e) => return json!({"error": e.to_string()}),
    };
    if let Err(e) = writeln!(f, "{}", rec) {
        return json!({"error": e.to_string()});
    }
    json!({"ok": true, "path": p.to_string_lossy(), "ts": ts})
}

fn recall(args: &Value) -> Value {
    let query = args.get("query").and_then(Value::as_str)
        .unwrap_or("").to_lowercase();
    let limit = args.get("limit").and_then(Value::as_u64).unwrap_or(5) as usize;
    let p = memory_path();
    let text = fs::read_to_string(&p).unwrap_or_default();
    let mut hits: Vec<Value> = Vec::new();
    for line in text.lines().rev() {
        let v: Value = match serde_json::from_str(line) {
            Ok(v) => v,
            Err(_) => continue,
        };
        let blob = format!("{} {}", v.get("text").and_then(Value::as_str)
            .unwrap_or(""), v.get("tags").map(|t| t.to_string())
            .unwrap_or_default()).to_lowercase();
        if query.is_empty() || blob.contains(&query) {
            hits.push(v);
            if hits.len() >= limit { break; }
        }
    }
    json!({"memories": hits})
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn utc_epoch_is_1970() {
        assert_eq!(civil_from_days(0), (1970, 1, 1));
    }

    #[test]
    fn calc_tool_matches_shape() {
        let r = call("calc", &json!({"expression": "(17*3+5)**2"}));
        assert_eq!(r["result"], json!(3136));
    }

    #[test]
    fn verify_value_tolerance() {
        let r = call("verify", &json!({"check": "value", "value": 6,
                                       "expected": 6, "tol": 0}));
        assert_eq!(r["ok"], json!(true));
    }
}
