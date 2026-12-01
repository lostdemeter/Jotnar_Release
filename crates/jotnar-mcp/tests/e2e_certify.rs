//! End-to-end lane recording through the built MCP binary.
//!
//! The adversarial case: a listing with implicit inputs (`IN A`, no `AS`) and
//! an F64 payload is float to the emitter even though no declared layout says
//! so. The certificate must record `acceptance`/`F64`, not `exact`.

use std::io::{BufRead, BufReader, Write};
use std::process::{Command, Stdio};

fn rpc(bin: &str, out: &str, root: &str, arguments: serde_json::Value) -> serde_json::Value {
    let mut child = Command::new(bin)
        .env("JOTNAR_ROOT", root)
        .env("JOTNAR_OUT", out)
        .env("JOTNAR_TARGETS", "rust")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn mcp");
    {
        let stdin = child.stdin.as_mut().unwrap();
        let req = serde_json::json!({
            "jsonrpc": "2.0", "id": 1, "method": "initialize",
            "params": {"protocolVersion": "2024-11-05"}
        });
        writeln!(stdin, "{req}").unwrap();
        let req = serde_json::json!({
            "jsonrpc": "2.0", "id": 2, "method": "tools/call",
            "params": {"name": "certify", "arguments": arguments}
        });
        writeln!(stdin, "{req}").unwrap();
    }
    let mut lines = BufReader::new(child.stdout.take().unwrap()).lines();
    let mut result = None;
    while let Some(Ok(line)) = lines.next() {
        if line.trim().is_empty() {
            continue;
        }
        let v: serde_json::Value = serde_json::from_str(&line).expect("json-rpc line");
        if v.get("id") == Some(&serde_json::json!(2)) {
            let text = v["result"]["content"][0]["text"].as_str().unwrap_or("");
            result = Some(
                serde_json::from_str::<serde_json::Value>(text)
                    .unwrap_or_else(|_| panic!("certify did not return JSON: {text}")),
            );
            break;
        }
    }
    let _ = child.wait();
    result.expect("certify response")
}

fn setup(tag: &str) -> (String, String) {
    let root = env!("CARGO_MANIFEST_DIR").to_string();
    let out = std::env::temp_dir()
        .join(format!(
            "jotnar-e2e-{}-{tag}-{}",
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

fn payload() -> serde_json::Value {
    serde_json::json!({"streams":{
        "A":{"kind":"F","shape":[2,3],"data":[1,2,3,4,5,6]},
        "B":{"kind":"F","shape":[2,3],"data":[6,5,4,3,2,1]}
    }})
}
fn reference() -> serde_json::Value {
    serde_json::json!({"streams":{"O":{"kind":"F","shape":[2,3],"data":[7,7,7,7,7,7]}}})
}
fn agreement() -> serde_json::Value {
    serde_json::json!({"O":{"corr_min":0.999,"max_abs":1e-6,"mean_abs":1e-6}})
}

#[test]
fn implicit_f64_payload_is_recorded_as_acceptance_not_exact() {
    let (root, out) = setup("implicit");
    let resp = rpc(
        env!("CARGO_BIN_EXE_jotnar-mcp"),
        &out,
        &root,
        serde_json::json!({
            "name": "implicit_f64",
            "listing": "IN A\nIN B\nO = ADD(A, B)\n",
            "payload": payload(),
            "reference": reference(),
            "agreement": agreement(),
            "outputs": ["O"],
            "targets": ["rust"]
        }),
    );
    assert_eq!(resp["ok"], true, "{resp}");
    let cert: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(format!("{out}/implicit_f64/certificate.json")).unwrap(),
    )
    .unwrap();
    let lane = &cert["lane"];
    assert_eq!(lane["lane"], "acceptance", "{lane}");
    assert_eq!(lane["width"], "F64", "{lane}");
    assert_ne!(lane["lane"], "exact", "an F64 run must never seal exact");
    let _ = std::fs::remove_dir_all(&out);
}

#[test]
fn f32_lane_is_recorded_and_verified_against_the_manifest() {
    let (root, out) = setup("f32");
    let resp = rpc(
        env!("CARGO_BIN_EXE_jotnar-mcp"),
        &out,
        &root,
        serde_json::json!({
            "name": "f32_run",
            "listing": "CONFIG lane acceptance\nCONFIG f_width 32\nIN A\nIN B\nO = ADD(A, B)\n",
            "payload": payload(),
            "reference": reference(),
            "agreement": agreement(),
            "outputs": ["O"],
            "targets": ["rust"]
        }),
    );
    assert_eq!(resp["ok"], true, "{resp}");
    let cert: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(format!("{out}/f32_run/certificate.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(cert["lane"]["lane"], "acceptance");
    assert_eq!(cert["lane"]["width"], "F32");
    assert!(cert["does_not_prove"]
        .as_array()
        .unwrap()
        .iter()
        .any(|l| l.as_str().unwrap().contains("F32 lane rounds")));
    let _ = std::fs::remove_dir_all(&out);
}
