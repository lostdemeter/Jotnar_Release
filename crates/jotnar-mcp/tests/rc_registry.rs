//! The v2 server exposes the release-candidate (experimental) techniques via `rc`.

use std::io::{BufRead, BufReader, Write};
use std::process::{Command, Stdio};

fn rpc_call(bin: &str, out: &str, root: &str, arguments: serde_json::Value) -> serde_json::Value {
    let mut child = Command::new(bin)
        .env("JOTNAR_ROOT", root)
        .env("JOTNAR_OUT", out)
        .env("JOTNAR_TARGETS", "rust")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn jotnar-mcp-v2");
    {
        let stdin = child.stdin.as_mut().unwrap();
        let init = serde_json::json!({
            "jsonrpc": "2.0", "id": 1, "method": "initialize",
            "params": {"protocolVersion": "2024-11-05"}
        });
        writeln!(stdin, "{init}").unwrap();
        let call = serde_json::json!({
            "jsonrpc": "2.0", "id": 2, "method": "tools/call",
            "params": {"name": "rc", "arguments": arguments}
        });
        writeln!(stdin, "{call}").unwrap();
    }
    let mut lines = BufReader::new(child.stdout.take().unwrap()).lines();
    let mut result = None;
    while let Some(Ok(line)) = lines.next() {
        if line.trim().is_empty() {
            continue;
        }
        let v: serde_json::Value = serde_json::from_str(&line).expect("json-rpc line");
        if v.get("id") == Some(&serde_json::json!(2)) {
            result = Some(v);
            break;
        }
    }
    let _ = child.wait();
    result.expect("rc response")
}

fn tool_json(resp: &serde_json::Value) -> serde_json::Value {
    assert_eq!(resp["result"]["isError"], false, "{resp}");
    let text = resp["result"]["content"][0]["text"].as_str().unwrap_or("");
    serde_json::from_str(text).unwrap_or_else(|_| panic!("rc did not return JSON: {text}"))
}

fn setup() -> (String, String) {
    let root = env!("CARGO_MANIFEST_DIR").to_string();
    let out = std::env::temp_dir()
        .join(format!(
            "jotnar-rc-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ))
        .display()
        .to_string();
    (root, out)
}

fn nonempty(v: &serde_json::Value, key: &str) {
    assert!(
        v[key].as_str().map(|s| !s.trim().is_empty()).unwrap_or(false),
        "field '{key}' missing/empty: {v}"
    );
}

#[test]
fn rc_lists_experimental_techniques() {
    let (root, out) = setup();
    let resp = rpc_call(env!("CARGO_BIN_EXE_jotnar-mcp-v2"), &out, &root, serde_json::json!({}));
    let body = tool_json(&resp);
    assert_eq!(body["ok"], true, "{body}");
    assert_eq!(body["status"], "experimental", "{body}");
    assert_eq!(body["certified"], false, "{body}");
    assert!(
        body["notice"].as_str().map(|s| s.contains("not certified")).unwrap_or(false),
        "{body}"
    );
    assert!(body["contract"].is_object(), "{body}");
    let items = body["items"].as_array().expect("items array");
    assert!(items.len() >= 5, "{body}");
    for it in items {
        assert_eq!(it["experimental"], true, "{it}");
        assert_eq!(it["certified"], false, "{it}");
        assert!(it["example"].is_array(), "example must be an array: {it}");
        for key in ["contribute", "lane", "summary", "title"] {
            nonempty(it, key);
        }
    }
    let ids: Vec<&str> = items.iter().filter_map(|i| i["id"].as_str()).collect();
    for want in [
        "t2_t_downcast",
        "phi_block_roundtrip",
        "phi_scale_moment",
        "gaussian_amplitude",
        "seedless_projection",
        "operator_vs_frame",
    ] {
        assert!(ids.contains(&want), "missing {want} in {ids:?}");
    }
    let _ = std::fs::remove_dir_all(&out);
}

#[test]
fn rc_filters_by_id_and_rejects_bad_ids() {
    let (root, out) = setup();
    let bin = env!("CARGO_BIN_EXE_jotnar-mcp-v2");

    let one = tool_json(&rpc_call(bin, &out, &root, serde_json::json!({"id": "seedless_projection"})));
    let items = one["items"].as_array().expect("items");
    assert_eq!(items.len(), 1, "{one}");
    assert_eq!(items[0]["id"], "seedless_projection", "{one}");
    assert_eq!(one["status"], "experimental", "{one}");
    assert!(one["contract"].is_object(), "filtered response keeps the contract: {one}");

    for bad in [serde_json::json!({"id": "does_not_exist"}), serde_json::json!({"id": 123})] {
        let resp = rpc_call(bin, &out, &root, bad.clone());
        assert_eq!(resp["result"]["isError"], true, "should error for {bad}: {resp}");
        let text = resp["result"]["content"][0]["text"].as_str().unwrap_or("");
        assert!(
            text.contains("rc") || text.contains("unknown rc id") || text.contains("must be a string"),
            "unexpected error text for {bad}: {text}"
        );
    }
    let _ = std::fs::remove_dir_all(&out);
}
