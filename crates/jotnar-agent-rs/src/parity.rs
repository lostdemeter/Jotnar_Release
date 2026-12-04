//! Deterministic 16-task parity check.
//!
//! Mirrors the v9/v10 acceptance tasks at the tool level, with the two Python
//! code tasks replaced by Jotnar/template equivalents. This validates the Rust
//! tool surface without an LLM; the v9 suite remains the planning oracle.

use serde_json::{json, Value};

use crate::tools;

struct Report {
    passed: usize,
    total: usize,
    rows: Vec<Value>,
}

impl Report {
    fn check(&mut self, name: &str, ok: bool, detail: String) {
        self.total += 1;
        if ok { self.passed += 1; }
        self.rows.push(json!({"task": name, "ok": ok, "detail": detail}));
    }
}

fn ok(v: &Value) -> bool {
    v.get("ok").and_then(Value::as_bool) == Some(true)
}

fn text_of(v: &Value) -> String {
    v.get("text").and_then(Value::as_str).unwrap_or("").to_string()
}

pub fn run() -> i32 {
    let stamp = tools::now_utc().replace(':', "-");
    let root = tools::state_home().join("parity").join(stamp);
    let plots = root.join("plots");
    if let Err(e) = std::fs::create_dir_all(&plots) {
        eprintln!("cannot create {}: {e}", root.display());
        return 2;
    }
    std::env::set_var("JOTNAR_WORKSPACE", &root);
    std::env::set_var("QWEN_WORKSPACE", &root);
    std::env::set_var("JOTNAR_PLOT_DIR", &plots);
    std::env::set_var("QWEN_PLOT_DIR", &plots);

    let call = |name: &str, args: Value| tools::call(name, &args);
    let mut r = Report { passed: 0, total: 0, rows: Vec::new() };

    // 1. plot + explain (image exists at 840x540)
    let p = call("plot", json!({"expr": "x**2", "x_min": 0, "x_max": 10,
                                "steps": 11, "name": "sq"}));
    r.check("plot_explain", ok(&p), p["path"].to_string());

    // 2. plot + edges
    let e = call("image", json!({"op": "edges", "name": "edges"}));
    r.check("plot_edges", ok(&e) && e["mode"] == json!("L"),
            e["path"].to_string());

    // 3. plot + grayscale + dimensions
    let p2 = call("plot", json!({"expr": "sin(x)", "x_min": 0,
                                 "x_max": 6.28, "steps": 100,
                                 "name": "sin"}));
    let g = call("image", json!({"op": "grayscale", "name": "gray"}));
    r.check("plot_gray_info",
            ok(&p2) && ok(&g) && g["width"] == json!(840)
                && g["height"] == json!(540),
            g["mean"].to_string());

    // 4. plot + verify image dimensions
    let p3 = call("plot", json!({"expr": "x**2", "x_min": 0, "x_max": 10,
                                 "steps": 11, "name": "verify"}));
    let v = call("verify", json!({"check": "image",
        "path": p3["path"].as_str().unwrap_or(""),
        "width": 840, "height": 540}));
    r.check("plot_verify", ok(&p3) && ok(&v), v["detail"].to_string());

    // 5. calc
    let c = call("calc", json!({"expression": "(17*3+5)**2"}));
    r.check("calc_explain", c["result"] == json!(3136),
            c["result"].to_string());

    // 6. remember / recall
    let rem = call("remember", json!({"text": "parity fact",
                                      "tags": ["parity"]}));
    let rec = call("recall", json!({"query": "parity"}));
    let found = rec.get("memories").and_then(Value::as_array)
        .map(|a| !a.is_empty()).unwrap_or(false);
    r.check("remember_recall", ok(&rem) && found, rec.to_string());

    // 7. workspace notes
    let w = call("workspace_write", json!({"path": "notes.txt",
        "lines": ["alpha", "beta", "gamma"]}));
    let rd = call("workspace_read", json!({"path": "notes.txt"}));
    let vt = call("verify", json!({"check": "text", "path": "notes.txt",
                                   "contains": "beta"}));
    r.check("workspace_notes",
            ok(&w) && text_of(&rd).contains("beta") && ok(&vt),
            text_of(&rd));

    // 8. Jotnar listing (replaces the Python hello.py task)
    let jr = call("workspace_run", json!({
        "listing": "IN A\nIN B\nOUT = IADD(A, B)\n",
        "payload": {
            "A": {"kind": "I64", "shape": [1], "data": [2]},
            "B": {"kind": "I64", "shape": [1], "data": [2]}
        },
        "outputs": ["OUT"]
    }));
    let out4 = jr["outputs"]["streams"]["OUT"]["data"][0].as_str()
        .map(|s| s == "4")
        .or_else(|| jr["outputs"]["streams"]["OUT"]["data"][0]
            .as_i64().map(|n| n == 4))
        .unwrap_or(false);
    r.check("jotnar_add", ok(&jr) && out4, jr.to_string());

    // 9. script -> native csv_mean (replaces the Python script.py task)
    let _ = call("workspace_write", json!({"path": "data.csv",
        "lines": ["x,y", "0,0", "1,1", "2,4", "3,9", "4,16"]}));
    let cm = call("template_run", json!({"name": "csv_mean",
        "args": {"path": "data.csv", "column": "y", "out": "summary.txt"}}));
    let sv = call("verify", json!({"check": "text", "path": "summary.txt",
                                   "contains": "mean: 6"}));
    r.check("workspace_script", ok(&cm) && ok(&sv), cm.to_string());

    // 10. csv_stats
    let cs = call("csv_stats", json!({"path": "data.csv", "column": "y",
                                      "out": "stats.txt"}));
    r.check("csv_stats", ok(&cs) && cs["mean"] == json!(6.0),
            cs["mean"].to_string());

    // 11. template csv_mean
    let tm = call("template_run", json!({"name": "csv_mean",
        "args": {"path": "data.csv", "column": "y", "out": "mean2.txt"}}));
    r.check("template_csv_mean", ok(&tm) && tm["mean"] == json!(6.0),
            tm.to_string());

    // 12. template csv_plot
    let tp = call("template_run", json!({"name": "csv_plot",
        "args": {"path": "data.csv", "x": "x", "y": "y",
                 "out": "plots/csv_plot.png", "title": "y vs x"}}));
    let pv = call("verify", json!({"check": "image",
        "path": "plots/csv_plot.png", "width": 840, "height": 540}));
    r.check("template_csv_plot", ok(&tp) && ok(&pv), pv["detail"].to_string());

    // 13. template csv_filter
    let tf = call("template_run", json!({"name": "csv_filter",
        "args": {"path": "data.csv", "column": "x", "op": ">", "value": 2,
                 "out": "filtered.csv"}}));
    r.check("template_csv_filter", ok(&tf) && tf["count"] == json!(2),
            tf["count"].to_string());

    // 14. template json_summary
    let _ = call("workspace_write", json!({"path": "data.json",
        "lines": ["[10, 20, 30]"]}));
    let js = call("template_run", json!({"name": "json_summary",
        "args": {"path": "data.json", "out": "json.txt"}}));
    r.check("template_json_count", ok(&js) && js["count"] == json!(3),
            js.to_string());

    // 15. template text_upper
    let _ = call("workspace_write", json!({"path": "words.txt",
        "lines": ["hello world"]}));
    let tu = call("template_run", json!({"name": "text_upper",
        "args": {"path": "words.txt", "out": "upper.txt"}}));
    let up = std::fs::read_to_string(root.join("upper.txt"))
        .unwrap_or_default();
    r.check("template_text_upper",
            ok(&tu) && up.contains("HELLO WORLD"), up);

    // 16. template sum_numbers
    let _ = call("workspace_write", json!({"path": "nums.txt",
        "lines": ["1 2 3 4 5"]}));
    let sn = call("template_run", json!({"name": "sum_numbers",
        "args": {"path": "nums.txt", "out": "sum.txt"}}));
    r.check("template_sum_numbers", ok(&sn) && sn["sum"] == json!(15),
            sn["sum"].to_string());

    println!("parity workspace: {}", root.display());
    for row in &r.rows {
        println!("{:<22} {}  {}", row["task"].as_str().unwrap_or("?"),
                 if row["ok"].as_bool() == Some(true) { "PASS" } else { "FAIL" },
                 row["detail"].as_str().unwrap_or(""));
    }
    println!("\n{}/{} parity tasks passed", r.passed, r.total);
    if r.passed == r.total { 0 } else { 1 }
}
