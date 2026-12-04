//! CSV statistics and the native template tools.
//!
//! These replace the v10 Python templates with the same outcomes: CSV means,
//! grouped means, CSV plots, filtering, JSON summaries, text transforms, and
//! number sums. No code execution is involved.

use std::collections::BTreeMap;
use std::path::PathBuf;

use serde_json::{json, Value};

use crate::media;
use crate::tools;

struct Table {
    headers: Vec<String>,
    rows: Vec<Vec<String>>,
}

fn read_table(path: &std::path::Path) -> Result<Table, String> {
    let mut rdr = csv::ReaderBuilder::new().flexible(true)
        .from_path(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let headers: Vec<String> = rdr.headers()
        .map_err(|e| e.to_string())?
        .iter().map(str::to_string).collect();
    let mut rows = Vec::new();
    for rec in rdr.records() {
        let rec = rec.map_err(|e| e.to_string())?;
        rows.push(rec.iter().map(str::to_string).collect());
    }
    Ok(Table { headers, rows })
}

fn col_idx(headers: &[String], name: &str) -> Option<usize> {
    headers.iter().position(|h| h == name)
}

fn numeric_column(t: &Table, idx: usize) -> Vec<f64> {
    t.rows.iter().filter_map(|r| {
        r.get(idx).map(|s| s.trim()).filter(|s| !s.is_empty())
            .and_then(|s| s.parse::<f64>().ok())
    }).collect()
}

fn fmt_g6(v: f64) -> String {
    if v == 0.0 { return "0".into(); }
    if v.is_nan() { return "nan".into(); }
    if v.is_infinite() { return if v > 0.0 { "inf".into() }
        else { "-inf".into() }; }
    let abs = v.abs();
    if abs < 1e-4 || abs >= 1e6 {
        format!("{:.5e}", v)
    } else {
        let s = format!("{:.6}", v);
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    }
}

fn stats(vals: &[f64]) -> Value {
    let n = vals.len();
    let sum: f64 = vals.iter().sum();
    let mean = sum / n as f64;
    let var = vals.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>()
        / n as f64;
    json!({"count": n, "sum": sum, "mean": mean,
           "min": vals.iter().cloned().fold(f64::INFINITY, f64::min),
           "max": vals.iter().cloned().fold(f64::NEG_INFINITY, f64::max),
           "stdev": var.sqrt()})
}

fn resolve_ws(path: &str) -> Result<PathBuf, String> {
    tools::resolve_read(path, &[tools::workspace_root()])
}

fn resolve_out(path: &str) -> Result<PathBuf, String> {
    tools::resolve_write(path)
}

fn write_parent(path: &std::path::Path) -> Result<(), String> {
    if let Some(p) = path.parent() {
        std::fs::create_dir_all(p).map_err(|e| e.to_string())?;
    }
    Ok(())
}

pub fn csv_stats(args: &Value) -> Value {
    let path = args.get("path").and_then(Value::as_str).unwrap_or("");
    let col = args.get("column").and_then(Value::as_str)
        .unwrap_or("").trim();
    if col.is_empty() {
        return json!({"ok": false, "error": "missing column"});
    }
    let p = match resolve_ws(path) {
        Ok(p) => p,
        Err(e) => return json!({"ok": false, "error": e}),
    };
    let t = match read_table(&p) {
        Ok(t) => t,
        Err(e) => return json!({"ok": false, "error": e}),
    };
    if t.rows.is_empty() {
        return json!({"ok": false, "error": "empty CSV"});
    }
    let idx = match col_idx(&t.headers, col) {
        Some(i) => i,
        None => return json!({"ok": false,
            "error": format!("column {col:?} not found")}),
    };
    let vals = numeric_column(&t, idx);
    if vals.is_empty() {
        return json!({"ok": false, "error": "no numeric values"});
    }
    let mut out = stats(&vals);
    out["ok"] = json!(true);
    out["path"] = json!(p.to_string_lossy());
    out["column"] = json!(col);

    let group_by = args.get("group_by").and_then(Value::as_str)
        .unwrap_or("").trim();
    if !group_by.is_empty() {
        let gidx = match col_idx(&t.headers, group_by) {
            Some(i) => i,
            None => return json!({"ok": false,
                "error": format!("column {group_by:?} not found")}),
        };
        let mut acc: BTreeMap<String, Vec<f64>> = BTreeMap::new();
        for r in &t.rows {
            let v = match r.get(idx) {
                Some(s) if !s.trim().is_empty() => s.trim().parse::<f64>().ok(),
                _ => None,
            };
            if let Some(v) = v {
                let g = r.get(gidx).cloned().unwrap_or_default();
                acc.entry(g).or_default().push(v);
            }
        }
        let groups: BTreeMap<String, Value> = acc.into_iter()
            .map(|(g, vs)| {
                let s: f64 = vs.iter().sum();
                (g, json!({"count": vs.len(), "mean": s / vs.len() as f64}))
            }).collect();
        out["groups"] = json!(groups);
    } else {
        out["groups"] = Value::Null;
    }

    if let Some(outp) = args.get("out").and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    {
        let op = match resolve_out(outp) {
            Ok(p) => p,
            Err(e) => return json!({"ok": false, "error": e}),
        };
        let _ = write_parent(&op);
        let mut text = String::new();
        if let Some(groups) = out.get("groups").and_then(Value::as_object) {
            for (g, v) in groups {
                let m = v.get("mean").and_then(Value::as_f64).unwrap_or(0.0);
                text.push_str(&format!("{g}: mean: {}\n", fmt_g6(m)));
            }
        } else {
            text.push_str(&format!("mean: {}\n",
                fmt_g6(out["mean"].as_f64().unwrap_or(0.0))));
        }
        if let Err(e) = std::fs::write(&op, text) {
            return json!({"ok": false, "error": e.to_string()});
        }
        out["out"] = json!(op.to_string_lossy());
    } else {
        out["out"] = Value::Null;
    }
    out
}

// ------------------------------------------------------------------ templates

const TEMPLATES: &[(&str, &str)] = &[
    ("csv_mean", "Mean of a numeric CSV column; optional summary file."),
    ("csv_group_mean", "Grouped mean of a numeric CSV column."),
    ("csv_plot", "Plot two numeric CSV columns to a PNG."),
    ("text_wordcount", "Count lines, words, and characters in a text file."),
    ("csv_filter", "Filter CSV rows by a column predicate and write a CSV."),
    ("json_summary", "Summarize a JSON value: type, count/length, keys."),
    ("text_upper", "Uppercase a text file and write the result."),
    ("sum_numbers", "Sum integers from a text file (whitespace separated)."),
];

pub fn template_list(_args: &Value) -> Value {
    let list: Vec<Value> = TEMPLATES.iter().map(|(n, d)| json!({
        "name": n, "description": d
    })).collect();
    json!({"templates": list})
}

fn tpl_args<'a>(args: &'a Value) -> Result<&'a serde_json::Map<String, Value>,
    String> {
    args.get("args").and_then(Value::as_object)
        .ok_or_else(|| "args must be an object".to_string())
}

fn tpl_path(a: &serde_json::Map<String, Value>, key: &str)
    -> Result<PathBuf, String> {
    let p = a.get(key).and_then(Value::as_str)
        .ok_or_else(|| format!("missing {key}"))?;
    resolve_ws(p)
}

fn tpl_out(a: &serde_json::Map<String, Value>, key: &str,
           default: &str) -> Result<PathBuf, String> {
    let p = a.get(key).and_then(Value::as_str).unwrap_or(default);
    resolve_out(p)
}

fn csv_mean(a: &serde_json::Map<String, Value>) -> Result<Value, String> {
    let path = tpl_path(a, "path")?;
    let col = a.get("column").and_then(Value::as_str)
        .ok_or("missing column")?;
    let t = read_table(&path)?;
    let idx = col_idx(&t.headers, col)
        .ok_or_else(|| format!("column {col:?} not found"))?;
    let vals = numeric_column(&t, idx);
    if vals.is_empty() { return Err("no numeric values".into()); }
    let mean = vals.iter().sum::<f64>() / vals.len() as f64;
    let out = tpl_out(a, "out", "")?;
    if a.get("out").is_some() {
        write_parent(&out)?;
        std::fs::write(&out, format!("mean: {}\n", fmt_g6(mean)))
            .map_err(|e| e.to_string())?;
    }
    Ok(json!({"ok": true, "count": vals.len(), "mean": mean,
              "out": if a.get("out").is_some() {
                  json!(out.to_string_lossy()) } else { Value::Null }}))
}

fn csv_group_mean(a: &serde_json::Map<String, Value>)
    -> Result<Value, String> {
    let path = tpl_path(a, "path")?;
    let group_by = a.get("group_by").and_then(Value::as_str)
        .ok_or("missing group_by")?;
    let col = a.get("column").and_then(Value::as_str)
        .ok_or("missing column")?;
    let t = read_table(&path)?;
    let gidx = col_idx(&t.headers, group_by)
        .ok_or_else(|| format!("column {group_by:?} not found"))?;
    let cidx = col_idx(&t.headers, col)
        .ok_or_else(|| format!("column {col:?} not found"))?;
    let mut acc: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    for r in &t.rows {
        let v = match r.get(cidx) {
            Some(s) if !s.trim().is_empty() => s.trim().parse::<f64>().ok(),
            _ => None,
        };
        if let Some(v) = v {
            acc.entry(r.get(gidx).cloned().unwrap_or_default())
                .or_default().push(v);
        }
    }
    let mut res = serde_json::Map::new();
    for (g, vs) in &acc {
        res.insert(g.clone(), json!(vs.iter().sum::<f64>() / vs.len() as f64));
    }
    if a.get("out").is_some() {
        let out = tpl_out(a, "out", "")?;
        write_parent(&out)?;
        let mut text = String::new();
        for (g, vs) in &acc {
            text.push_str(&format!("{g}: mean: {}\n",
                fmt_g6(vs.iter().sum::<f64>() / vs.len() as f64)));
        }
        std::fs::write(&out, text).map_err(|e| e.to_string())?;
    }
    Ok(json!({"ok": true, "groups": res}))
}

fn csv_plot(a: &serde_json::Map<String, Value>) -> Result<Value, String> {
    let path = tpl_path(a, "path")?;
    let xcol = a.get("x").and_then(Value::as_str).ok_or("missing x")?;
    let ycol = a.get("y").and_then(Value::as_str).ok_or("missing y")?;
    let t = read_table(&path)?;
    let xi = col_idx(&t.headers, xcol)
        .ok_or_else(|| format!("column {xcol:?} not found"))?;
    let yi = col_idx(&t.headers, ycol)
        .ok_or_else(|| format!("column {ycol:?} not found"))?;
    let xs = numeric_column(&t, xi);
    let ys = numeric_column(&t, yi);
    if xs.is_empty() || xs.len() != ys.len() {
        return Err("no equal-length numeric columns".into());
    }
    let kind = a.get("kind").and_then(Value::as_str).unwrap_or("line");
    let out = tpl_out(a, "out", "plot.png")?;
    write_parent(&out)?;
    media::render_plot(&out, &xs, &ys, kind)?;
    tools::set_last_artifact(&out.to_string_lossy());
    Ok(json!({"ok": true, "points": xs.len(),
              "out": out.to_string_lossy()}))
}

fn text_wordcount(a: &serde_json::Map<String, Value>) -> Result<Value, String> {
    let path = tpl_path(a, "path")?;
    let text = std::fs::read_to_string(&path).map_err(|e| e.to_string())?;
    let res = json!({
        "ok": true,
        "lines": text.lines().count(),
        "words": text.split_whitespace().count(),
        "chars": text.chars().count(),
    });
    if a.get("out").is_some() {
        let out = tpl_out(a, "out", "")?;
        write_parent(&out)?;
        std::fs::write(&out, format!(
            "lines: {}\nwords: {}\n",
            text.lines().count(), text.split_whitespace().count()))
            .map_err(|e| e.to_string())?;
    }
    Ok(res)
}

fn csv_filter(a: &serde_json::Map<String, Value>) -> Result<Value, String> {
    let path = tpl_path(a, "path")?;
    let col = a.get("column").and_then(Value::as_str).ok_or("missing column")?;
    let op = a.get("op").and_then(Value::as_str).ok_or("missing op")?;
    let val = a.get("value").cloned().unwrap_or(Value::Null);
    let t = read_table(&path)?;
    let idx = col_idx(&t.headers, col)
        .ok_or_else(|| format!("column {col:?} not found"))?;
    let num = val.as_f64().or_else(|| val.as_str()
        .and_then(|s| s.parse::<f64>().ok()));
    let sval = match &val {
        Value::String(s) => s.clone(),
        other => other.to_string(),
    };
    let keep = |cell: &str| -> bool {
        let trimmed = cell.trim();
        match op {
            ">" | ">=" | "<" | "<=" => {
                match (trimmed.parse::<f64>(), num) {
                    (Ok(v), Some(n)) => match op {
                        ">" => v > n, ">=" => v >= n,
                        "<" => v < n, _ => v <= n,
                    },
                    _ => false,
                }
            }
            "==" => trimmed == sval,
            "!=" => trimmed != sval,
            "contains" => trimmed.contains(&sval),
            _ => false,
        }
    };
    let kept: Vec<&Vec<String>> = t.rows.iter()
        .filter(|r| r.get(idx).map(|c| keep(c)).unwrap_or(false))
        .collect();
    let out = tpl_out(a, "out", "filtered.csv")?;
    write_parent(&out)?;
    let mut w = csv::Writer::from_path(&out)
        .map_err(|e| e.to_string())?;
    w.write_record(&t.headers).map_err(|e| e.to_string())?;
    for r in &kept {
        w.write_record(r.iter().map(|s| s.as_bytes()))
            .map_err(|e| e.to_string())?;
    }
    w.flush().map_err(|e| e.to_string())?;
    Ok(json!({"ok": true, "count": kept.len(),
              "out": out.to_string_lossy()}))
}

fn json_summary(a: &serde_json::Map<String, Value>) -> Result<Value, String> {
    let path = tpl_path(a, "path")?;
    let text = std::fs::read_to_string(&path).map_err(|e| e.to_string())?;
    let data: Value = serde_json::from_str(&text)
        .map_err(|e| format!("invalid JSON: {e}"))?;
    let ty = match &data {
        Value::Array(_) => "list",
        Value::Object(_) => "dict",
        Value::String(_) => "str",
        Value::Bool(_) => "bool",
        Value::Null => "NoneType",
        Value::Number(n) => if n.is_i64() || n.is_u64() { "int" } else { "float" },
    };
    let mut res = json!({"ok": true, "type": ty});
    if let Some(n) = match &data {
        Value::Array(a) => Some(a.len()),
        Value::Object(o) => Some(o.len()),
        _ => None,
    } {
        res["count"] = json!(n);
    }
    if let Value::Object(o) = &data {
        res["keys"] = json!(o.keys().cloned().collect::<Vec<_>>());
    }
    if a.get("out").is_some() {
        let out = tpl_out(a, "out", "")?;
        write_parent(&out)?;
        std::fs::write(&out, format!("count: {}\n",
            res.get("count").and_then(Value::as_u64).unwrap_or(0)))
            .map_err(|e| e.to_string())?;
    }
    Ok(res)
}

fn text_upper(a: &serde_json::Map<String, Value>) -> Result<Value, String> {
    let path = tpl_path(a, "path")?;
    let text = std::fs::read_to_string(&path).map_err(|e| e.to_string())?;
    let out = tpl_out(a, "out", "output.txt")?;
    write_parent(&out)?;
    std::fs::write(&out, text.to_uppercase()).map_err(|e| e.to_string())?;
    Ok(json!({"ok": true, "out": out.to_string_lossy(),
              "chars": text.chars().count()}))
}

fn sum_numbers(a: &serde_json::Map<String, Value>) -> Result<Value, String> {
    let path = tpl_path(a, "path")?;
    let text = std::fs::read_to_string(&path).map_err(|e| e.to_string())?;
    let mut count = 0u64;
    let mut total = 0i64;
    for tok in text.split_whitespace() {
        if let Ok(v) = tok.parse::<i64>() {
            count += 1;
            total += v;
        }
    }
    let out = tpl_out(a, "out", "sum.txt")?;
    write_parent(&out)?;
    std::fs::write(&out, format!("sum: {total}\n"))
        .map_err(|e| e.to_string())?;
    Ok(json!({"ok": true, "count": count, "sum": total,
              "out": out.to_string_lossy()}))
}

pub fn template_run(args: &Value) -> Value {
    let name = args.get("name").and_then(Value::as_str).unwrap_or("");
    let a = match tpl_args(args) {
        Ok(a) => a,
        Err(e) => return json!({"ok": false, "error": e}),
    };
    let res = match name {
        "csv_mean" => csv_mean(a),
        "csv_group_mean" => csv_group_mean(a),
        "csv_plot" => csv_plot(a),
        "text_wordcount" => text_wordcount(a),
        "csv_filter" => csv_filter(a),
        "json_summary" => json_summary(a),
        "text_upper" => text_upper(a),
        "sum_numbers" => sum_numbers(a),
        other => return json!({"ok": false,
            "error": format!("unknown template {other:?}")}),
    };
    match res {
        Ok(mut v) => { v["template"] = json!(name); v }
        Err(e) => json!({"ok": false, "error": e, "template": name}),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn g6_trim() {
        assert_eq!(fmt_g6(6.0), "6");
        assert_eq!(fmt_g6(6.4), "6.4");
    }
}
