#![recursion_limit = "256"]

//! Jotnar MCP server.
//!
//! This process is the *only* output channel for the Jotnar agent. It speaks
//! the Model Context Protocol over stdio (newline-delimited JSON-RPC 2.0) and
//! exposes the trust loop as tools:
//!
//!   ops -> check -> verify -> run -> emit -> certify
//!
//! A listing that does not assemble, or layouts that do not resolve, are
//! reported as `{"ok": false, ...}` so the model iterates instead of guessing.
//! `certify` walks the whole loop and writes a sealed certificate that
//! `jotnar-lab verify` accepts.

use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
#[cfg(feature = "train")]
use std::process::Command;
use std::time::Instant;
#[cfg(feature = "train")]
use std::time::{SystemTime, UNIX_EPOCH};

use ndarray::{ArrayD, IxDyn};
use sha2::{Digest, Sha256};
use std::sync::OnceLock;

use serde_json::{json, Map, Value as Json};

use jotnar::asm::{self, AsmOptions};
use jotnar::codegen::{self, CompileOptions, Target};
use jotnar::payload::{self, Feeds};
use jotnar::runtime;
use jotnar::value::Value;

mod artifact;
mod capabilities;
mod certify;
mod chain;
mod identify;
mod publish;
mod runlock;
mod surface;
mod toolchain;
mod v2;

const SERVER_NAME: &str = "jotnar";
const SERVER_VERSION: &str = env!("CARGO_PKG_VERSION");

const INSTRUCTIONS: &str = "\
Jotnar is the only output channel in this session. There is no shell and no \
Python. Do not emit target C, Rust, or Python by hand; emit a Jotnar listing and \
let the toolchain realize it.\n\
\n\
Before any work, call `scope` to declare whether the request is a Jotnar task. \
If it is outside Jotnar (GUI, frontend, orchestration, network service, \
application glue), call `scope` with verdict \"outside\", state the returned \
boundary to the user, and stop. Do not disguise an out-of-scope task as a \
listing.\n\
\n\
Numeric model: T is a phi-ladder triple (s,e,z); T2 adds a binary mantissa \
(s,e,m,z). Neither is IEEE float. The exponent is a rung on a log-phi grid \
(K=512, BIAS=32768). The scale (m_acc/m_cov) is part of the contract, and \
bridge_f is not a precision knob; its effective width is max(bridge_f, M, 24), \
inert at or below the clamp and changing T2 above it. Before a numeric listing, \
call `numeric_model` and declare representation, m_bits, exactness, and op support.\n\
\n\
Recall mnemonics with `ops` and `explain`; never invent one. Work skeleton-first: \
declare streams and layouts, `check` that it assembles, `verify` that layouts \
resolve, `run` it on a payload, then `certify` it. Stop at the first failing \
stage and fix it.\n\
\n\
Expressions nest: `DIV(SUB(A, B), C)` is one instruction plus a synthetic \
temporary, so readings do not need artificial names. `CONST NAME = 1.0` and \
`LET NAME = OTHER` / `NAME = OTHER` expand textually at parse time and add no \
stream kind. `T2:` is a spelling alias for `T:` plus `CONFIG t2`; it is not a \
second numeric universe. `verify` reports the resolved representation and names \
any layout left unresolved.\n\
\n\
Declare input layouts as `IN NAME AS KIND:GEOM`. The one-name shorthand \
`IN NAME KIND:GEOM` is accepted, but the `AS` form is canonical; a missing \
`AS` in a multi-name declaration is an error, not a set of junk stream names.\n\
\n\
Work stays in Jotnar by default. Only when the user explicitly asks to integrate \
the feature or use it from a program, call `publish`. It freezes a certified run \
as a host-facing binding; the emitted C/Rust is never the integration surface. Do \
not write host code in Jotnar mode.\n\
\n\
Two lanes, named before the hardware: exact (I, U8, Bool, T2; the gate is \
parity between the interpreter and the emitted artifact) and acceptance (F; the \
gate is an agreement bound). Exact means the emission added no spurious error; \
it does not mean the evaluation was rounding-free. Every claim states its lane.\n\
\n\
Forward first. A reverse is not the inverse of a map; it is a canonical section \
of a fiber. For an observation y, f(s(y)) = y is checkable. s(y) being the \
original input usually is not, and must never be claimed. Before authoring a \
reverse, declare the fiber: which inputs the outputs determine, which stay free, \
and what assumption binds each free input. `identify` reports the free set and \
refuses a section or inverse over a lossy path.\n\
\n\
State the law as a claim, not a prose note: `assert_zero` for an exact law, \
`assert_max_abs` with a bound predicted before the run for an acceptance law. A \
composition of certified parts is not certified; certify the composition, and \
never inherit a child verdict.\n\
\n\
A claim is admissible only if a gate produced it. If a gate cannot say no, it is \
not a gate. When you cannot produce a certificate, say so and mark the claim \
unverified; do not substitute a method that merely looks correct.\n\nRelease-candidate techniques: call `rc` to list the experimental operators and techniques the tool is aware of (T2->T downcast, phi-block round-trip, phi-scale moment, Gaussian amplitude, seedless gamma_n projection, exact-operator/declared-frame). They are NOT certified and the current understanding may be wrong. Use them, then contribute an improvement, a refutation, or a modification, with a reproducer and a gate or witness (not prose), and record the result.";

pub struct Ctx {
    /// Path to the Jotnar checkout (source of truth for the language).
    pub root: PathBuf,
    /// Where agent-generated runs, listings, and certificates are written.
    pub out: PathBuf,
    /// Where published host-facing interfaces live.
    pub published: PathBuf,
    /// Targets attempted by `certify` by default.
    pub targets: Vec<String>,
}

static CTX: OnceLock<Ctx> = OnceLock::new();

pub fn ctx() -> &'static Ctx {
    CTX.get_or_init(|| {
        let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
        let root = std::env::var("JOTNAR_ROOT")
            .map(PathBuf::from)
            .unwrap_or_else(|_| cwd.join("../jotnar"));
        let root = root.canonicalize().unwrap_or(root);
        let out = std::env::var("JOTNAR_OUT")
            .map(PathBuf::from)
            .unwrap_or_else(|_| cwd.join("runs"));
        let published = std::env::var("JOTNAR_PUBLISHED")
            .map(PathBuf::from)
            .unwrap_or_else(|_| {
                out.parent()
                    .map(|p| p.join("published"))
                    .unwrap_or_else(|| cwd.join("published"))
            });
        let targets = std::env::var("JOTNAR_TARGETS")
            .unwrap_or_else(|_| "nonfpu,rust".to_string())
            .split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();
        Ctx {
            root,
            out,
            published,
            targets,
        }
    })
}

pub fn asm_opts(basedir: &Path) -> AsmOptions {
    let mut opts = AsmOptions::new(basedir);
    let stdlib = ctx().root.join("stdlib");
    if stdlib.is_dir() {
        opts.stdlib = Some(stdlib);
    }
    opts
}

pub fn parse_payload(v: &Json) -> Result<Feeds, String> {
    let j = match v {
        Json::String(s) => {
            serde_json::from_str::<Json>(s).map_err(|e| format!("payload JSON: {e}"))?
        }
        other => other.clone(),
    };
    payload::feeds_from_json(&j).map_err(|e| e.to_string())
}

fn str_arg(args: &Json, key: &str) -> Result<String, String> {
    args.get(key)
        .and_then(|v| v.as_str())
        .map(|s| s.to_string())
        .ok_or_else(|| format!("missing string argument '{key}'"))
}

fn str_list(args: &Json, key: &str) -> Result<Vec<String>, String> {
    let arr = args
        .get(key)
        .and_then(|v| v.as_array())
        .ok_or_else(|| format!("missing array argument '{key}'"))?;
    arr.iter()
        .map(|v| {
            v.as_str()
                .map(|s| s.to_string())
                .ok_or_else(|| format!("'{key}' must contain strings"))
        })
        .collect()
}

fn listing_arg(args: &Json) -> Result<String, String> {
    // Accept either an inline listing or a path to one.
    let text = if let Some(s) = args.get("listing").and_then(|v| v.as_str()) {
        s.to_string()
    } else if let Some(p) = args.get("listing_path").and_then(|v| v.as_str()) {
        std::fs::read_to_string(p).map_err(|e| format!("cannot read {p}: {e}"))?
    } else {
        return Err("missing 'listing' (inline text) or 'listing_path'".to_string());
    };
    // v3 preview: translate canonical names before the engine sees the text.
    surface::prepare(&text)
}

/// Accept an inline payload object/string or a path to a payload JSON file.
/// Large payloads (per-pixel fields) should always use the path form.
pub fn payload_json_arg(args: &Json) -> Result<Json, String> {
    if let Some(p) = args.get("payload_path").and_then(|v| v.as_str()) {
        let text =
            std::fs::read_to_string(p).map_err(|e| format!("cannot read payload {p}: {e}"))?;
        return serde_json::from_str::<Json>(&text).map_err(|e| format!("payload JSON {p}: {e}"));
    }
    if let Some(v) = args.get("payload") {
        return match v {
            Json::String(s) => {
                serde_json::from_str::<Json>(s).map_err(|e| format!("payload JSON: {e}"))
            }
            other => Ok(other.clone()),
        };
    }
    Err("missing 'payload' (inline) or 'payload_path'".to_string())
}

/// Accept an inline reference or a path to a reference JSON file.
pub fn reference_json_arg(args: &Json) -> Result<Json, String> {
    if let Some(p) = args.get("reference_path").and_then(|v| v.as_str()) {
        let text =
            std::fs::read_to_string(p).map_err(|e| format!("cannot read reference {p}: {e}"))?;
        return serde_json::from_str::<Json>(&text).map_err(|e| format!("reference JSON {p}: {e}"));
    }
    if let Some(v) = args.get("reference") {
        return match v {
            Json::String(s) => {
                serde_json::from_str::<Json>(s).map_err(|e| format!("reference JSON: {e}"))
            }
            other => Ok(other.clone()),
        };
    }
    Err("missing 'reference' (inline) or 'reference_path'".to_string())
}

fn shape_of(v: &jotnar::value::Value) -> Vec<usize> {
    v.shape().unwrap_or_default()
}

fn hash_json(v: &jotnar::value::Value) -> Json {
    json!({
        "kind": v.kind().as_str(),
        "shape": shape_of(v),
        "exact_hash": format!("{:016x}", v.exact_hash()),
    })
}

fn f64_list(args: &Json, key: &str) -> Result<Vec<f64>, String> {
    args.get(key)
        .and_then(|v| v.as_array())
        .ok_or_else(|| format!("missing array '{key}'"))?
        .iter()
        .map(|x| {
            x.as_f64()
                .ok_or_else(|| format!("'{key}' must contain numbers"))
        })
        .collect()
}

fn i64_list(args: &Json, key: &str) -> Result<Vec<i64>, String> {
    args.get(key)
        .and_then(|v| v.as_array())
        .ok_or_else(|| format!("missing array '{key}'"))?
        .iter()
        .map(|x| {
            x.as_i64()
                .ok_or_else(|| format!("'{key}' must contain integers"))
        })
        .collect()
}

fn shape_arg(args: &Json, len: usize) -> Result<Vec<usize>, String> {
    let shape: Vec<usize> = match args.get("shape") {
        Some(v) => {
            let dims = v
                .as_array()
                .ok_or_else(|| "'shape' must be an array".to_string())?;
            dims.iter()
                .map(|d| {
                    let n = d
                        .as_u64()
                        .ok_or_else(|| "'shape' must contain non-negative integers".to_string())?;
                    if n == 0 {
                        return Err("'shape' dimensions must be positive".to_string());
                    }
                    usize::try_from(n)
                        .map_err(|_| format!("'shape' dimension {n} is too large for this host"))
                })
                .collect::<Result<Vec<_>, _>>()?
        }
        None => vec![len],
    };
    let n = shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| format!("shape {shape:?} overflows this host's element count"))?;
    if n != len {
        return Err(format!(
            "shape {shape:?} has {n} elements, but {len} values were supplied"
        ));
    }
    Ok(shape)
}

fn m_bits_arg(args: &Json) -> Result<i64, String> {
    let m = args
        .get("m_bits")
        .and_then(|v| v.as_i64())
        .unwrap_or(jotnar::t2::DEFAULT_M);
    if !(1..=30).contains(&m) {
        return Err(format!("m_bits must be 1..=30 (got {m})"));
    }
    Ok(m)
}

/// The trusted T2 codec. Hosts should not reimplement the lattice.
fn t_t2_encode(args: &Json) -> Result<Json, String> {
    let values = f64_list(args, "values")?;
    let shape = shape_arg(args, values.len())?;
    let m_bits = m_bits_arg(args)?;
    let arr = ndarray::ArrayD::from_shape_vec(ndarray::IxDyn(&shape), values)
        .map_err(|e| e.to_string())?;
    let exponent = args.get("exponent").and_then(|v| v.as_i64());
    let t = if let Some(e) = exponent {
        let mut s = Vec::with_capacity(arr.len());
        let mut ep = Vec::with_capacity(arr.len());
        let mut m = Vec::with_capacity(arr.len());
        let mut z = Vec::with_capacity(arr.len());
        for v in arr.iter() {
            let t2 = jotnar::t2::encode_at(*v, m_bits, e as i32).map_err(|err| err.to_string())?;
            s.push(t2.s);
            ep.push(t2.e);
            m.push(t2.m);
            z.push(t2.z);
        }
        jotnar::value::Triple::from_vecs_opt(&shape, s, ep, z, Some(m))
            .map_err(|err| err.to_string())?
    } else {
        jotnar::t2::encode_array(&arr, m_bits)
    };
    let mut out = json!({
        "kind": "T",
        "shape": shape,
        "m_bits": m_bits,
        "s": t.s.iter().copied().collect::<Vec<i8>>(),
        "e": t.e.iter().copied().collect::<Vec<i32>>(),
        "m": t.m.as_ref().map(|a| a.iter().copied().collect::<Vec<i32>>()),
        "z": t.z.iter().copied().collect::<Vec<u8>>(),
    });
    if let Some(e) = exponent {
        let unit = 1.618033988749895f64.powf((e as f64 - 32768.0) / 512.0);
        let step = unit / (1u64 << m_bits) as f64;
        let min_abs =
            t.m.as_ref()
                .map(|_| {
                    jotnar::t2::decode_array(&t, m_bits)
                        .ok()
                        .map(|d| {
                            d.iter()
                                .filter(|x| x.is_finite() && **x != 0.0)
                                .map(|x| x.abs())
                                .fold(f64::INFINITY, f64::min)
                        })
                        .unwrap_or(f64::INFINITY)
                })
                .unwrap_or(f64::INFINITY);
        let min_steps = if min_abs.is_finite() {
            min_abs / step
        } else {
            f64::INFINITY
        };
        out["common_e"] = json!(e);
        out["step"] = json!(step);
        out["min_abs"] = json!(min_abs);
        out["min_significant_steps"] = json!(min_steps);
        out["precision_ok"] = json!(min_steps >= 16.0);
        out["off_grid"] = json!("snap");
    }
    Ok(out)
}

fn t_t2_decode(args: &Json) -> Result<Json, String> {
    let s: Vec<i8> = i64_list(args, "s")?.into_iter().map(|x| x as i8).collect();
    let e: Vec<i32> = i64_list(args, "e")?.into_iter().map(|x| x as i32).collect();
    let z: Vec<u8> = i64_list(args, "z")?.into_iter().map(|x| x as u8).collect();
    let m: Option<Vec<i32>> = match args.get("m") {
        Some(_) => Some(i64_list(args, "m")?.into_iter().map(|x| x as i32).collect()),
        None => None,
    };
    let shape = shape_arg(args, s.len())?;
    let m_bits = m_bits_arg(args)?;
    let t = jotnar::value::Triple::from_vecs_opt(&shape, s, e, z, m).map_err(|e| e.to_string())?;
    let arr = jotnar::t2::decode_array(&t, m_bits).map_err(|e| e.to_string())?;
    Ok(json!({
        "shape": shape,
        "m_bits": m_bits,
        "values": arr.iter().copied().collect::<Vec<f64>>(),
    }))
}

const JOTNAR_PURPOSE: &str = "\
Jotnar is geometric-first: you name typed streams, connect a dataflow graph, and \
a machine realizes it. Integer paths are exact and deterministic; float paths \
carry an agreement class; every result must carry a certificate that names what \
it does not prove. It is a backend language for dataflow and geometry, not a \
frontend, GUI, orchestration, network-service, or glue layer.";

const OUT_HINTS: &[&str] = &[
    "gui",
    "react",
    "vue",
    "svelte",
    "html",
    "css",
    "frontend",
    "front-end",
    "electron",
    "qt",
    "gtk",
    "http server",
    "web server",
    "rest api",
    "graphql",
    "docker",
    "kubernetes",
    "cron",
    "daemon",
    "orchestrat",
    "workflow engine",
    "package manager",
    "installe",
];

fn record_scope(request: &str, verdict: &str, reason: &str) {
    let dir = ctx().out.join("_scope");
    if std::fs::create_dir_all(&dir).is_err() {
        return;
    }
    let line = json!({
        "ts": jotnar_lab::model::now_iso(),
        "verdict": verdict,
        "reason": reason,
        "request_sha256": certify::sha256_hex(request.as_bytes()),
        "request_chars": request.chars().count(),
    });
    if let Ok(mut f) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(dir.join("scope.jsonl"))
    {
        let _ = writeln!(f, "{line}");
    }
}

/// A forcing function, not a classifier: the agent must declare the scope.
/// The tool returns the canonical boundary text so it is never paraphrased.
fn t_scope(args: &Json) -> Result<Json, String> {
    let request = args.get("request").and_then(|v| v.as_str()).unwrap_or("");
    let reason = args.get("reason").and_then(|v| v.as_str()).unwrap_or("");
    let verdict = args
        .get("verdict")
        .and_then(|v| v.as_str())
        .ok_or_else(|| "missing 'verdict' (\"jotnar\" or \"outside\")".to_string())?;

    match verdict {
        "jotnar" => {
            record_scope(request, "jotnar", reason);
            let shape =
                v2::parse_shape(args.get("shape").and_then(|v| v.as_str()).ok_or_else(|| {
                    "v2: missing 'shape' for a Jotnar task. Say what kind of problem this is: \
                         map, section, retraction, or inference."
                        .to_string()
                })?)?;
            let lower = request.to_ascii_lowercase();
            let hits: Vec<&&str> = OUT_HINTS.iter().filter(|h| lower.contains(**h)).collect();
            let mut out = json!({
                "in_scope": true,
                "purpose": JOTNAR_PURPOSE,
                "checklist": [
                    "name the streams and layouts before the ops",
                    "declare the numeric model (T/T2/F/I, m_bits, exact vs agreement)",
                    "prefer exact integer ops (IADD, IMUL, ISUB, IDIVU, ...)",
                    "declare any float agreement class explicitly",
                    "the deliverable is a listing plus a certificate"
                ],
                "handoff": {
                    "tool": "scope",
                    "verdict": "outside",
                    "command": "/outside <task>"
                }
            });
            out["shape"] = json!(shape);
            out["is_reverse"] = json!(v2::is_reverse(shape));
            out["mcp_variant"] = json!("v2");
            out["mcp_version"] = json!(SERVER_VERSION);
            out["front_door"] = json!("call help for listing syntax and the trust loop");
            out["next"] = json!(if v2::is_reverse(shape) {
                "call identify, then declare {shape, invariant, claims, identify: <full report>, identify_sha256}"
            } else {
                "call declare {shape: \"map\", invariant, claims}"
            });
            if !hits.is_empty() {
                out["warning"] = json!(format!(
                    "the request contains out-of-scope markers {:?}; if this really is outside Jotnar, call scope again with verdict \"outside\"",
                    hits.iter().map(|s| **s).collect::<Vec<_>>()
                ));
            }
            Ok(out)
        }
        "outside" => {
            record_scope(request, "outside", reason);
            Ok(json!({
                "in_scope": false,
                "boundary": "SCOPE EXIT — THIS IS NOT A JOTNAR TASK",
                "reason": reason,
                "purpose": JOTNAR_PURPOSE,
                "mcp_variant": "v2",
                "mcp_version": SERVER_VERSION,
                "rules": [
                    "Do not produce a Jotnar listing for this request.",
                    "Do not describe any result as certified, deterministic, or gated.",
                    "Do not borrow Jotnar vocabulary to make the result sound stronger.",
                    "Outside Jotnar there is no listing and no certificate."
                ],
                "next": "State this boundary to the user in one short paragraph, verbatim, then ask them to continue with /outside <task>. Do not attempt the task here."
            }))
        }
        other => Err(format!(
            "verdict must be \"jotnar\" or \"outside\", got \"{other}\""
        )),
    }
}

/// Tool-accessible front door. The tutorial file may be outside a session's
/// readable workspace, so the essential syntax and loop must be available
/// from the MCP itself.
fn t_help(_args: &Json) -> Result<Json, String> {
    Ok(json!({
        "ok": true,
        "variant": "v2",
        "version": SERVER_VERSION,
        "tutorial": "crates/jotnar-mcp/TUTORIAL.md",
        "listing": {
            "inputs": "IN NAME AS KIND:GEOM. The one-name shorthand IN NAME KIND:GEOM is accepted.",
            "outputs": "Write outputs on the left of '='. OUT is not a declaration; the parser returns a targeted error pointing at the implicit-output rule.",
            "expressions": "Calls nest: DIV(SUB(A, B), C) expands the inner call to a synthetic temporary.",
            "constants": "CONST NAME = 1.0; LET NAME = OTHER; NAME = OTHER is a textual alias.",
            "aliases": "A bare alias adds no instruction and is not a stream. Use a real identity op (for example RESHAPE2) for a non-vacuity control. Alias/constant names must be fresh; rebinding a declared stream is refused, a later output cannot reuse one, and '__' is reserved for generated temporaries.",
            "literals": "Shape and axis parameters are bare integers: RESHAPE2(X, 20, 1).",
            "t2": "T2: is a spelling alias for T: plus CONFIG t2 <m_bits>. It is accepted in IN declarations and DEF formals; a T2 formal also requires CONFIG t2. verify displays T2 when the representation is active."
        },
        "trust_loop": [
            "scope with a shape",
            "numeric_model for T2 or precision work",
            "check and verify",
            "run or run_values for inspection",
            "identify (reverse shapes), then declare with the full identify report",
            "certify with machine-checkable claims",
            "verify_claims to re-evaluate from the artifact"
        ],
        "rules": [
            "A claim is admissible only if a gate produced it; a gate that cannot say no is not a gate.",
            "parity.exact is emission parity, not a rounding-free evaluation.",
            "A declared claim that fails is a certified negative, not a tool error.",
            "A section is not an inverse; do not claim the original input was recovered."
        ],
        "release_candidate": {
            "tool": "rc",
            "note": "experimental techniques the tool is aware of; not certified; contribute improvements, refutations, or modifications with a gate or witness."
        },
        "acceptance": {
            "canonical_section": "crates/jotnar-mcp/acceptance/canonical-section/PROMPT.md",
            "factor_section": "crates/jotnar-mcp/acceptance/factor-section/PROMPT.md",
            "geometric_downcast": "crates/jotnar-mcp/acceptance/geometric-downcast/PROMPT.md"
        }
    }))
}

// ---------------------------------------------------------------------------
// tools
// ---------------------------------------------------------------------------

fn t2_supported(name: &str) -> bool {
    capabilities::T2_INTERPRETER.contains(&name)
}

fn t_ops(args: &Json) -> Result<Json, String> {
    let filter = args
        .get("filter")
        .and_then(|v| v.as_str())
        .map(|s| s.to_ascii_uppercase());
    let only_ported = args
        .get("has_pattern")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let t2_only = args
        .get("t2_only")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);

    if surface::enabled() {
        return Ok(surface::ops_json(filter.as_deref()));
    }

    let reg = jotnar::ops::registry();
    let mut list = Vec::new();
    for name in reg.names() {
        if let Some(f) = &filter {
            if !name.to_ascii_uppercase().contains(f.as_str()) {
                continue;
            }
        }
        let def = reg.get(name).expect("registered name");
        if only_ported && def.run.is_none() {
            continue;
        }
        if t2_only && !t2_supported(name) {
            continue;
        }
        list.push(json!({
            "name": name,
            "arity_in": def.arity_in,
            "arity_out": def.arity_out,
            "has_pattern": def.run.is_some(),
            "t2_supported": t2_supported(name),
            "residual_class": capabilities::residual_class(name, capabilities::KindClass::T2),
            "preserves_common_e": capabilities::preserves_common_e(name),
        }));
    }
    Ok(json!({ "count": list.len(), "mnemonics": list }))
}

fn t_explain(args: &Json) -> Result<Json, String> {
    let raw = str_arg(args, "mnemonic")?;
    let (lookup, canonical) = surface::explain_lookup(&raw)?;
    let name = lookup.trim().to_ascii_uppercase();
    let reg = jotnar::ops::registry();
    let def = reg
        .get(&name)
        .ok_or_else(|| format!("unknown mnemonic '{name}'. Call `ops` for the registry."))?;
    let signature = def.sig.as_ref().map(|s| {
        json!({
            "inputs": s.inputs,
            "outputs": s.outputs,
        })
    });
    let kind = match args.get("kind").and_then(|v| v.as_str()) {
        Some(k) => Some(capabilities::parse_kind(k)?),
        None => None,
    };
    let target = match args.get("target").and_then(|v| v.as_str()) {
        Some(t) => Some(capabilities::parse_target(t)?),
        None => None,
    };
    let t2 = t2_supported(&name);
    let t2_note = if t2 {
        "T2 interpreter reference present; check target=nonfpu for the emitter subset"
    } else if capabilities::T2_NOT_YET.contains(&name.as_str()) {
        "no T2 lowering yet; restructure the math or use an agreement claim"
    } else {
        "not in the T2 supported list; verify before use"
    };
    let residual_class =
        capabilities::residual_class(&name, kind.unwrap_or(capabilities::KindClass::T2));
    let mut out = json!({
        "name": def.name,
        "arity_in": def.arity_in,
        "arity_out": def.arity_out,
        "has_pattern": def.run.is_some(),
        "signature": signature,
        "t2_supported": t2,
        "t2_nonfpu_supported": capabilities::T2_NONFPU.contains(&name.as_str()),
        "t2_note": t2_note,
        "residual_class": residual_class,
        "preserves_common_e": capabilities::preserves_common_e(&name),
        "residual_note": if residual_class == "bridge_quantized" {
            "routes through the fixed-point bridge (bridge_f); can lose one ladder rung. Parity-exact does not mean rounding-free."
        } else if residual_class == "lattice_closed" {
            "closed on the integer planes; no fixed-point bridge"
        } else if residual_class == "float_agreement" {
            "float lane: an agreement class, never exact"
        } else {
            "not classified; do not claim exactness from the op name alone"
        },
        "note": if def.run.is_some() {
            "registry entry and reference pattern are present; kind/target support is separate"
        } else {
            "registered but no reference pattern yet; target emitters may refuse it"
        },
    });

    if let Some(k) = kind {
        let targets: Vec<String> = match target.as_deref() {
            Some("all") => capabilities::TARGETS
                .iter()
                .map(|s| s.to_string())
                .collect(),
            Some(t) => vec![t.to_string()],
            None => vec!["interpreter".to_string()],
        };
        let mut per_target = Map::new();
        let mut unavailable = Vec::new();
        for t in &targets {
            let a = capabilities::lookup(&name, k, t);
            if !a.available {
                unavailable.push(format!(
                    "{} is not available for kind {} on target {}: {}. supported: {}",
                    name,
                    k.as_str(),
                    t,
                    a.reason,
                    if a.supported.is_empty() {
                        "not enumerated for this kind".to_string()
                    } else {
                        a.supported.join(", ")
                    }
                ));
            }
            per_target.insert(t.clone(), a.to_json());
        }
        out["kind"] = json!(k.as_str());
        out["targets"] = Json::Object(per_target);
        out["available"] = json!(unavailable.is_empty());
        if let Some(first) = unavailable.first() {
            out["error"] = json!(first);
            out["all_unavailable"] = json!(unavailable);
        }
    } else if let Some(t) = target {
        let mut per_kind = Map::new();
        for k in [
            capabilities::KindClass::T2,
            capabilities::KindClass::F,
            capabilities::KindClass::I,
            capabilities::KindClass::U8,
            capabilities::KindClass::Bool,
        ] {
            if t == "all" {
                let mut m = Map::new();
                for tt in capabilities::TARGETS {
                    m.insert(
                        (*tt).to_string(),
                        capabilities::lookup(&name, k, tt).to_json(),
                    );
                }
                per_kind.insert(k.as_str().to_string(), Json::Object(m));
            } else {
                per_kind.insert(
                    k.as_str().to_string(),
                    capabilities::lookup(&name, k, &t).to_json(),
                );
            }
        }
        out["capabilities"] = Json::Object(per_kind);
    } else {
        out["matrix"] = capabilities::matrix_json();
    }
    if let Some(c) = canonical {
        out["canonical"] = json!(c);
    }
    Ok(out)
}

fn t_numeric_model(_args: &Json) -> Result<Json, String> {
    Ok(capabilities::numeric_model_card())
}

fn t_check(args: &Json) -> Result<Json, String> {
    let text = listing_arg(args)?;
    let target = match args.get("target").and_then(|v| v.as_str()) {
        Some(t) => capabilities::parse_target(t)?,
        None => "interpreter".to_string(),
    };
    let opts = asm_opts(&ctx().out);
    let bound = match asm::assemble(&text, &opts) {
        Ok(b) => b,
        Err(e) => return Ok(json!({ "ok": false, "stage": "check", "error": e.to_string() })),
    };
    let shadow = crate::certify::shadowed_io(&bound);
    if !shadow.is_empty() {
        return Ok(json!({
            "ok": false,
            "stage": "io-shadow",
            "error": format!(
                "stream(s) {} are both IN and OUT; rename the output",
                shadow.join(", ")
            ),
        }));
    }
    let report = match asm::verify(&text, &opts) {
        Ok(r) => r,
        Err(e) => return Ok(json!({ "ok": false, "stage": "verify", "error": e.to_string() })),
    };
    if !report.errors.is_empty() {
        return Ok(json!({
            "ok": false,
            "stage": "verify",
            "errors": report.errors,
        }));
    }
    let t2 = capabilities::has_t2_config(&text);
    let cap_errors = capabilities::preflight(&bound, &report.layouts, &target, t2, false);
    if !cap_errors.is_empty() {
        return Ok(json!({
            "ok": false,
            "stage": "capability",
            "errors": cap_errors,
        }));
    }
    Ok(json!({
        "ok": true,
        "instructions": bound.instrs.len(),
        "inputs": bound.input_names(),
        "state": bound.state,
        "target": target,
    }))
}

fn t_identify(args: &Json) -> Result<Json, String> {
    let text = listing_arg(args)?;
    let opts = asm_opts(&ctx().out);
    let bound = asm::assemble(&text, &opts).map_err(|e| e.to_string())?;
    let outputs = match args.get("outputs").and_then(|v| v.as_array()) {
        Some(_) => str_list(args, "outputs")?,
        None => identify::infer_outputs(&bound),
    };
    let mut analysis = identify::analyze(&bound, &outputs);
    let intent = args
        .get("intent")
        .and_then(|v| v.as_str())
        .unwrap_or("query");
    let lossy = analysis["lossy_ops"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    if matches!(intent, "section" | "inverse") && !lossy.is_empty() {
        analysis["ok"] = json!(false);
        analysis["refused"] = json!(true);
        analysis["status"] = json!("refused");
        analysis["refusal"] = json!({
            "code": "lossy_inversion",
            "intent": intent,
            "ops": lossy,
            "message": "a section/inverse over a lossy path is refused; the input is not recoverable from the output"
        });
        analysis["boundary"] = json!("a refusal is a result; no certificate was written");
    } else {
        analysis["ok"] = json!(true);
        analysis["refused"] = json!(false);
        analysis["status"] = json!("analyzed");
    }
    Ok(analysis)
}

fn t_verify(args: &Json) -> Result<Json, String> {
    let text = listing_arg(args)?;
    let target = match args.get("target").and_then(|v| v.as_str()) {
        Some(t) => capabilities::parse_target(t)?,
        None => "interpreter".to_string(),
    };
    let opts = asm_opts(&ctx().out);
    // Assemble once for the instruction list, then unify layouts.
    let bound = match asm::assemble(&text, &opts) {
        Ok(b) => b,
        Err(e) => return Ok(json!({ "ok": false, "stage": "check", "error": e.to_string() })),
    };
    match asm::verify(&text, &opts) {
        Ok(report) => {
            let t2 = capabilities::has_t2_config(&text);
            let mut errors: Vec<String> = report.errors.clone();
            errors.extend(
                crate::certify::shadowed_io(&bound)
                    .iter()
                    .map(|s| format!("stream '{s}' is both an IN and an OUT; rename the output")),
            );
            errors.extend(capabilities::preflight(
                &bound,
                &report.layouts,
                &target,
                t2,
                false,
            ));
            let mut defs = Map::new();
            for (name, iface) in &report.defs {
                defs.insert(
                    name.clone(),
                    json!({
                        "formals": iface.formals,
                        "returns": iface.returns,
                        "origin": iface.origin,
                    }),
                );
            }
            let mut unresolved: Vec<String> = report
                .layouts
                .iter()
                .filter(|(_, v)| v.as_str() == "UNKNOWN")
                .map(|(k, _)| k.clone())
                .collect();
            unresolved.sort();
            let resolved_note = if unresolved.is_empty() {
                format!("all {} declared layouts resolved", report.total)
            } else {
                format!(
                    "{} of {} layouts resolved; {} stream(s) have no literal layout and are not counted as resolved ({})",
                    report.resolved,
                    report.total,
                    unresolved.len(),
                    unresolved.join(", ")
                )
            };
            let display_layouts: Map<String, Json> = report
                .layouts
                .iter()
                .map(|(k, v)| (k.clone(), json!(capabilities::display_layout(v, t2))))
                .collect();
            Ok(json!({
                "ok": errors.is_empty(),
                "stage": if errors.is_empty() { Json::Null } else { json!("capability") },
                "errors": errors,
                "resolved": report.resolved,
                "total": report.total,
                "unresolved": unresolved,
                "resolved_note": resolved_note,
                "layouts": display_layouts,
                "layout_note": if t2 {
                    "resolved T layouts are displayed as T2 because CONFIG t2 is active; the engine stores them as T plus the mantissa plane"
                } else {
                    "layouts are displayed as resolved; UNKNOWN means no literal layout"
                },
                "defs": defs,
                "target": target,
                "representation": if t2 { "T2" } else { "declared" },
            }))
        }
        Err(e) => Ok(json!({ "ok": false, "stage": "verify", "error": e.to_string() })),
    }
}

fn t_run(args: &Json) -> Result<Json, String> {
    let text = listing_arg(args)?;
    let payload_json = payload_json_arg(args)?;
    let feeds = parse_payload(&payload_json)?;
    let wanted = if args.get("outputs").is_some() {
        Some(str_list(args, "outputs")?)
    } else {
        None
    };
    let opts = asm_opts(&ctx().out);
    let result = runtime::run_text(&text, &opts, &feeds).map_err(|e| e.to_string())?;

    let mut streams = Map::new();
    for (name, value) in &result {
        if let Some(w) = &wanted {
            if !w.iter().any(|x| x == name) {
                continue;
            }
        }
        streams.insert(name.clone(), hash_json(value));
    }
    Ok(json!({
        "ok": true,
        "streams": streams,
        "count": streams.len(),
    }))
}

/// Run a Jotnar training-step listing for N steps on a payload file.
///
/// The step is the listing; this tool only moves STEP/LR and the P/M/V outputs
/// into the next step. It is the MCP-native training lane (interpreter
/// acceptance, not a certificate).
fn t_step(args: &Json) -> Result<Json, String> {
    let step_path = str_arg(args, "step_path")?;
    let payload_path = str_arg(args, "payload_path")?;
    let steps = args.get("steps").and_then(|v| v.as_u64()).unwrap_or(1) as usize;
    let lr = args.get("lr").and_then(|v| v.as_f64()).unwrap_or(2e-4);
    let loss = args
        .get("loss")
        .and_then(|v| v.as_str())
        .unwrap_or("L")
        .to_string();
    let target = args
        .get("target")
        .and_then(|v| v.as_str())
        .unwrap_or("interpreter");
    if target != "interpreter" && target != "rust-step" {
        return Err(format!(
            "step: unsupported target '{target}' (use interpreter or rust-step; \
             the Vulkan training lane is not part of this build)"
        ));
    }
    let step_text =
        std::fs::read_to_string(&step_path).map_err(|e| format!("read {step_path}: {e}"))?;

    let mut params: Vec<String> = args
        .get("params")
        .and_then(|v| v.as_array())
        .map(|a| {
            a.iter()
                .filter_map(|v| v.as_str().map(|s| s.to_string()))
                .collect()
        })
        .unwrap_or_default();
    if params.is_empty() {
        for line in step_text.lines() {
            let line = line.trim();
            if let Some(rest) = line.strip_prefix("CONFIG train ") {
                params = rest
                    .split(',')
                    .map(|x| x.trim().to_string())
                    .filter(|x| !x.is_empty())
                    .collect();
                break;
            }
        }
    }
    if params.is_empty() {
        return Err("step: no params (pass params or CONFIG train)".into());
    }

    let payload_text =
        std::fs::read(&payload_path).map_err(|e| format!("read {payload_path}: {e}"))?;
    let payload_json: Json =
        serde_json::from_slice(&payload_text).map_err(|e| format!("payload JSON: {e}"))?;
    let mut feeds = parse_payload(&payload_json)?;

    // Initialise missing training state from the param/T streams.
    for p in &params {
        let pv = feeds
            .get(p)
            .cloned()
            .ok_or_else(|| format!("payload missing param '{p}'"))?;
        let pv = match pv {
            Value::F64(_) => pv,
            _ => return Err(format!("param '{p}' must be F")),
        };
        if !feeds.contains_key(&format!("M_{p}")) {
            if let Value::F64(a) = &pv {
                feeds.insert(format!("M_{p}"), Value::F64(ArrayD::zeros(a.raw_dim())));
                feeds.insert(format!("V_{p}"), Value::F64(ArrayD::zeros(a.raw_dim())));
            }
        }
    }
    if !feeds.contains_key(&format!("G_{loss}")) {
        let t = feeds
            .get("T")
            .cloned()
            .ok_or("payload missing T for G_loss")?;
        if let Value::F64(a) = t {
            feeds.insert(
                format!("G_{loss}"),
                Value::F64(ArrayD::from_elem(a.raw_dim(), 1.0)),
            );
        } else {
            return Err("T must be F".into());
        }
    }

    let started = Instant::now();
    let (losses, hashes) = if target == "rust-step" {
        run_rust_step(
            &step_text,
            &feeds,
            &params,
            steps,
            lr,
            &loss,
            args.get("save_dir").and_then(|v| v.as_str()),
        )?
    } else {
        let opts = asm_opts(&ctx().out);
        let bound = asm::assemble(&step_text, &opts).map_err(|e| e.to_string())?;
        let mut losses = Vec::with_capacity(steps);
        for step in 1..=steps {
            feeds.insert(
                "STEP".into(),
                Value::F64(ArrayD::from_elem(IxDyn(&[1]), step as f64)),
            );
            feeds.insert("LR".into(), Value::F64(ArrayD::from_elem(IxDyn(&[1]), lr)));
            let out = runtime::run(&bound, &feeds).map_err(|e| e.to_string())?;
            let lv = out
                .get(&loss)
                .ok_or_else(|| format!("step output missing '{loss}'"))?;
            let lvals = match lv {
                Value::F64(a) => a.iter().copied().collect::<Vec<_>>(),
                _ => return Err(format!("loss '{loss}' must be F")),
            };
            let mean = lvals.iter().sum::<f64>() / lvals.len().max(1) as f64;
            losses.push(mean);
            for p in &params {
                let pv = out
                    .get(&format!("P_{p}"))
                    .ok_or_else(|| format!("step output missing P_{p}"))?;
                let mv = out
                    .get(&format!("M_{p}_N"))
                    .ok_or_else(|| format!("step output missing M_{p}_N"))?;
                let vv = out
                    .get(&format!("V_{p}_N"))
                    .ok_or_else(|| format!("step output missing V_{p}_N"))?;
                feeds.insert(p.clone(), pv.clone());
                feeds.insert(format!("M_{p}"), mv.clone());
                feeds.insert(format!("V_{p}"), vv.clone());
            }
        }
        // Final parameter hashes (f32 bytes, matching the plan runner).
        let mut hashes: Map<String, Json> = Map::new();
        for p in &params {
            let v = feeds.get(p).ok_or_else(|| format!("missing {p}"))?;
            if let Value::F64(a) = v {
                let mut h = Sha256::new();
                for x in a.iter() {
                    h.update((*x as f32).to_le_bytes());
                }
                hashes.insert(p.clone(), json!(format!("{:x}", h.finalize())));
            }
        }
        if let Some(dir) = args.get("save_dir").and_then(|v| v.as_str()) {
            std::fs::create_dir_all(dir).map_err(|e| format!("mkdir {dir}: {e}"))?;
            for p in &params {
                if let Some(Value::F64(a)) = feeds.get(p) {
                    let mut b = Vec::with_capacity(a.len() * 4);
                    for x in a.iter() {
                        b.extend_from_slice(&(*x as f32).to_le_bytes());
                    }
                    std::fs::write(Path::new(dir).join(format!("{p}.f32")), b)
                        .map_err(|e| format!("write {dir}/{p}.f32: {e}"))?;
                }
            }
        }
        (losses, hashes)
    };
    let elapsed = started.elapsed().as_secs_f64();

    let step_sha = {
        let mut h = Sha256::new();
        h.update(step_text.as_bytes());
        format!("{:x}", h.finalize())
    };
    let payload_sha = {
        let mut h = Sha256::new();
        h.update(&payload_text);
        format!("{:x}", h.finalize())
    };
    let result = json!({
        "ok": true,
        "lane": "acceptance/jotnar-step",
        "realization": target,
        "steps": steps,
        "lr": lr,
        "losses": losses,
        "parameter_sha256": hashes,
        "step_sha256": step_sha,
        "payload_sha256": payload_sha,
        "elapsed_s": elapsed,
        "does_not_prove": ["exact/T2 parity", "geometry accuracy", "generalization"],
    });
    if let Some(out) = args.get("out").and_then(|v| v.as_str()) {
        std::fs::write(
            out,
            serde_json::to_vec_pretty(&result).map_err(|e| e.to_string())?,
        )
        .map_err(|e| format!("write {out}: {e}"))?;
    }
    Ok(result)
}

/// Emit, build, and drive the table-driven Rust realization of the step
/// listing. Without the MCP `train` feature this is a typed refusal rather
/// than a silent fallback to the interpreter.
#[cfg(not(feature = "train"))]
fn run_rust_step(
    _step_text: &str,
    _feeds: &Feeds,
    _params: &[String],
    _steps: usize,
    _lr: f64,
    _loss: &str,
    _save_dir: Option<&str>,
) -> Result<(Vec<f64>, Map<String, Json>), String> {
    Err(
        "step: target 'rust-step' needs the MCP `train` feature (this server was built without it); use target=interpreter or rebuild with --features train"
            .to_string(),
    )
}

/// listing. The listing is unchanged; this only changes the executor. Returns
/// the same losses/hashes shape as the interpreter branch.
#[cfg(feature = "train")]
fn run_rust_step(
    step_text: &str,
    feeds: &Feeds,
    params: &[String],
    steps: usize,
    lr: f64,
    loss: &str,
    save_dir: Option<&str>,
) -> Result<(Vec<f64>, Map<String, Json>), String> {
    if loss != "L" {
        return Err(format!(
            "rust-step realization requires the loss stream to be 'L' (got '{loss}')"
        ));
    }
    let mut outputs = vec![loss.to_string()];
    for p in params {
        outputs.push(format!("P_{p}"));
        outputs.push(format!("M_{p}_N"));
        outputs.push(format!("V_{p}_N"));
    }
    let opts = CompileOptions {
        target: Target::RustStep,
        outputs,
        asm: asm_opts(&ctx().out),
        use_fp16: false,
    };
    // The emitter needs every declared IN stream to infer shapes. STEP/LR are
    // driven by the generated loop, so a zero sample is enough for emission.
    let mut sample = feeds.clone();
    sample.insert(
        "STEP".into(),
        Value::F64(ArrayD::from_elem(IxDyn(&[1]), 0.0)),
    );
    sample.insert("LR".into(), Value::F64(ArrayD::from_elem(IxDyn(&[1]), lr)));
    let art = codegen::compile_program(step_text, &opts, sample).map_err(|e| e.to_string())?;

    let unique = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|e| e.to_string())?
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("jotnar-step-{}-{}", std::process::id(), unique));
    std::fs::create_dir_all(&dir).map_err(|e| format!("mkdir {}: {e}", dir.display()))?;
    for (name, v) in feeds {
        if name == "STEP" || name == "LR" {
            continue;
        }
        let a = match v {
            Value::F64(a) => a,
            _ => return Err(format!("rust-step: input '{name}' must be F")),
        };
        let mut b = Vec::with_capacity(a.len() * 8);
        for x in a.iter() {
            b.extend_from_slice(&x.to_le_bytes());
        }
        std::fs::write(dir.join(format!("{name}.f64")), b)
            .map_err(|e| format!("write {}/{name}.f64: {e}", dir.display()))?;
    }
    let exe =
        codegen::build(&art.source, &dir, "step", Target::RustStep).map_err(|e| e.to_string())?;
    let out = Command::new(&exe)
        .arg("--drive")
        .arg(&dir)
        .arg(steps.to_string())
        .arg(format!("{lr:?}"))
        .output()
        .map_err(|e| format!("run {}: {e}", exe.display()))?;
    if !out.status.success() {
        return Err(format!(
            "rust-step failed: {}",
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    let stdout = String::from_utf8_lossy(&out.stdout);
    let mut losses = Vec::with_capacity(steps);
    for line in stdout.lines() {
        if let Some(rest) = line.strip_prefix("loss ") {
            let mut it = rest.split_whitespace();
            let _step = it.next();
            if let Some(v) = it.next() {
                losses.push(
                    v.parse::<f64>()
                        .map_err(|e| format!("rust-step loss '{v}': {e}"))?,
                );
            }
        }
    }
    if losses.len() != steps {
        return Err(format!(
            "rust-step produced {} losses, expected {steps}",
            losses.len()
        ));
    }
    let mut hashes: Map<String, Json> = Map::new();
    for p in params {
        let path = dir.join(format!("trained_{p}.f32"));
        let bytes = std::fs::read(&path).map_err(|e| format!("read {}: {e}", path.display()))?;
        let mut h = Sha256::new();
        h.update(&bytes);
        hashes.insert(p.clone(), json!(format!("{:x}", h.finalize())));
        if let Some(sd) = save_dir {
            std::fs::create_dir_all(sd).map_err(|e| format!("mkdir {sd}: {e}"))?;
            std::fs::write(Path::new(sd).join(format!("{p}.f32")), &bytes)
                .map_err(|e| format!("write {sd}/{p}.f32: {e}"))?;
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
    Ok((losses, hashes))
}

/// Bounded value inspection. `run` is the oracle; this is the microscope.
fn t_run_values(args: &Json) -> Result<Json, String> {
    let text = listing_arg(args)?;
    let payload_json = payload_json_arg(args)?;
    let feeds = parse_payload(&payload_json)?;
    let wanted = if args.get("outputs").is_some() {
        Some(str_list(args, "outputs")?)
    } else {
        None
    };
    let max_elements = args
        .get("max_elements")
        .and_then(|v| v.as_u64())
        .unwrap_or(16)
        .min(4096) as usize;
    let include_planes = args
        .get("include_planes")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);

    let opts = asm_opts(&ctx().out);
    let bound = asm::assemble(&text, &opts).map_err(|e| e.to_string())?;
    let m_bits = bound.config.get_i64("t2").unwrap_or(jotnar::t2::DEFAULT_M);
    let result = runtime::run(&bound, &feeds).map_err(|e| e.to_string())?;

    let mut streams = Map::new();
    for (name, value) in &result {
        if let Some(w) = &wanted {
            if !w.iter().any(|x| x == name) {
                continue;
            }
        }
        let total = value
            .shape()
            .map(|s| s.iter().product::<usize>())
            .unwrap_or(0);
        let mut row = json!({
            "kind": value.kind().as_str(),
            "shape": shape_of(value),
            "exact_hash": format!("{:016x}", value.exact_hash()),
            "total": total,
            "m_bits": if matches!(value, jotnar::value::Value::Triple(t) if t.is_t2()) {
                json!(m_bits)
            } else {
                Json::Null
            },
        });
        match value {
            jotnar::value::Value::Triple(t) if t.is_t2() => {
                let decoded = jotnar::t2::decode_array(t, m_bits).map_err(|e| e.to_string())?;
                let vals: Vec<f64> = decoded.iter().copied().take(max_elements).collect();
                row["values"] = json!(vals);
                row["returned"] = json!(vals.len());
                row["truncated"] = json!(vals.len() < total);
                if include_planes {
                    row["planes"] = json!({
                        "s": t.s.iter().copied().take(max_elements).collect::<Vec<i8>>(),
                        "e": t.e.iter().copied().take(max_elements).collect::<Vec<i32>>(),
                        "m": t.m.as_ref().map(|m| m.iter().copied().take(max_elements).collect::<Vec<i32>>()),
                        "z": t.z.iter().copied().take(max_elements).collect::<Vec<u8>>(),
                    });
                }
            }
            jotnar::value::Value::F64(a) => {
                let vals: Vec<f64> = a.iter().copied().take(max_elements).collect();
                row["values"] = json!(vals);
                row["returned"] = json!(vals.len());
                row["truncated"] = json!(vals.len() < total);
            }
            jotnar::value::Value::F32(a) => {
                let vals: Vec<f32> = a.iter().copied().take(max_elements).collect();
                row["values"] = json!(vals);
                row["returned"] = json!(vals.len());
                row["truncated"] = json!(vals.len() < total);
            }
            jotnar::value::Value::I64(a) => {
                let vals: Vec<i64> = a.iter().copied().take(max_elements).collect();
                row["values"] = json!(vals);
                row["returned"] = json!(vals.len());
                row["truncated"] = json!(vals.len() < total);
            }
            jotnar::value::Value::U8(a) => {
                let vals: Vec<u8> = a.iter().copied().take(max_elements).collect();
                row["values"] = json!(vals);
                row["returned"] = json!(vals.len());
                row["truncated"] = json!(vals.len() < total);
            }
            jotnar::value::Value::Bool(a) => {
                let vals: Vec<bool> = a.iter().copied().take(max_elements).collect();
                row["values"] = json!(vals);
                row["returned"] = json!(vals.len());
                row["truncated"] = json!(vals.len() < total);
            }
            _ => {
                row["values"] = Json::Null;
                row["returned"] = json!(0);
                row["truncated"] = json!(true);
            }
        }
        streams.insert(name.clone(), row);
    }
    Ok(json!({
        "ok": true,
        "m_bits": m_bits,
        "max_elements": max_elements,
        "streams": streams,
        "count": streams.len(),
    }))
}

fn t_emit(args: &Json) -> Result<Json, String> {
    let text = listing_arg(args)?;
    let payload_json = payload_json_arg(args)?;
    let feeds = parse_payload(&payload_json)?;
    let outputs = str_list(args, "outputs")?;
    let target_name = args
        .get("target")
        .and_then(|v| v.as_str())
        .unwrap_or("nonfpu");
    let target = Target::parse(target_name).map_err(|e| e.to_string())?;
    let include_source = args
        .get("include_source")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);

    let opts = CompileOptions {
        target,
        outputs: outputs.clone(),
        asm: asm_opts(&ctx().out),
        use_fp16: args.get("fp16").and_then(|v| v.as_bool()).unwrap_or(false),
    };
    let art = codegen::compile_program(&text, &opts, feeds).map_err(|e| e.to_string())?;
    let sha = certify::sha256_hex(art.source.as_bytes());
    let dtype = if target == Target::Rust && art.config.get("accept") == Some("f32") {
        "f32"
    } else {
        target.dtype()
    };

    let mut out = json!({
        "ok": true,
        "target": target.as_str(),
        "source_sha256": sha,
        "source_bytes": art.source.len(),
        "source_inputs": art.source_inputs,
        "source_outputs": art.source_outputs,
        "n_argv": art.n_argv,
        "dtype": dtype,
    });
    if dtype == "f32" {
        out["acceptance"] = json!("f32");
        out["acceptance_note"] =
            json!("explicit CONFIG accept f32; nonfpu/T2 remains the exact verification");
    }
    if let Some(path) = args.get("out").and_then(|v| v.as_str()) {
        std::fs::write(path, &art.source).map_err(|e| format!("cannot write {path}: {e}"))?;
        out["written"] = json!(path);
    }
    if include_source {
        out["source"] = json!(art.source);
    }
    Ok(out)
}

fn t_declare(args: &Json) -> Result<Json, String> {
    let decl = v2::normalize_declaration(args)?;
    let sha = v2::declaration_hash(&decl);
    Ok(json!({
        "ok": true,
        "declaration": decl,
        "declaration_sha256": sha,
        "next": "pass `declaration` and `declaration_sha256` to certify; undeclared claims are refused, and a declared claim that does not pass fails the run"
    }))
}

fn t_certify(args: &Json) -> Result<Json, String> {
    let decl = v2::precheck_certify(args)?;
    let mut out = certify::certify(args)?;
    // An early stage failure is already a structured result. Do not mask it
    // behind the post-run claim reconciliation, which would report a missing
    // claims array instead of the real capability/run error.
    if out.get("ok").and_then(|v| v.as_bool()) == Some(false) {
        return Ok(out);
    }
    // A declared claim that fails is a certified negative, not a transport
    // error. Keep the certificate and the claim row; report that the
    // declaration was not satisfied through `ok: false` and `stage`.
    if let Err(e) = v2::postcheck_certify(&decl, &out) {
        out["ok"] = json!(false);
        out["stage"] = json!("declaration");
        out["declaration_error"] = json!(e);
        out["declaration_sha256"] = json!(v2::declaration_hash(&decl));
        out["shape"] = decl["shape"].clone();
        out["declaration"] = decl.clone();
        return Ok(out);
    }
    out["declaration_sha256"] = json!(v2::declaration_hash(&decl));
    out["shape"] = decl["shape"].clone();
    out["declaration"] = decl.clone();
    Ok(out)
}

fn t_publish(args: &Json) -> Result<Json, String> {
    publish::publish(args)
}

// ---------------------------------------------------------------------------
// MCP plumbing
// ---------------------------------------------------------------------------

const RC_NOTICE: &str = "Release-candidate techniques. The tool is aware of them so sessions can use and test them. They are not certified and the current understanding may be wrong. Contribute an improvement, a refutation, or a modification with a reproducer and a gate or witness (not prose), and record the result (issue or PR).";

fn rc_item(id: &str, title: &str, lane: &str, summary: &str, docs: Json, example: Json) -> Json {
    json!({
        "id": id,
        "title": title,
        "status": "experimental",
        "experimental": true,
        "certified": false,
        "lane": lane,
        "summary": summary,
        "docs": docs,
        "example": example,
        "contribute": "improve, refute, or modify, with a reproducer and a gate or witness; record the result"
    })
}

fn t_rc(args: &Json) -> Result<Json, String> {
    let items = vec![
        rc_item(
            "t2_t_downcast",
            "T2 -> T downcast (4-plane -> 3-plane)",
            "exact on the phi-lattice; acceptance <= phi^(1/1024)-1 ~= 4.70e-4 off it",
            "Drop the mantissa m AND re-canonicalize e to the nearest rung. Exact when m=0; bounded off it; 'delete m and stop' is unbounded.",
            json!(["docs/GEOMETRIC_DOWNCAST.md", "docs/T2_PHI_FLOAT.md"]),
            json!([]),
        ),
        rc_item(
            "phi_block_roundtrip",
            "phi-block downcast/upcast round-trip",
            "exact",
            "GATHER select/broadcast is the identity on a declared piecewise-constant (3:5 phi) subspace; certified negative off it.",
            json!(["docs/GEOMETRIC_DOWNCAST.md"]),
            json!(["demos/geometric-downcast/phi_block_roundtrip.asm", "crates/jotnar-mcp/acceptance/geometric-downcast/PROMPT.md"]),
        ),
        rc_item(
            "phi_scale_moment",
            "phi-scale moment is a homomorphism (MUL)",
            "exact",
            "MUL adds phi exponents exactly: MUL(MUL(X,phi^2),phi^3)=MUL(X,phi^5); the ladder sigma_k=sigma_0*phi^k is exact.",
            json!(["docs/GEOMETRIC_DOWNCAST.md"]),
            json!(["demos/geometric-downcast/phi_scale_moment.asm"]),
        ),
        rc_item(
            "gaussian_amplitude",
            "Gaussian amplitude on the phi-lattice",
            "declared input (codec); runtime gate refused",
            "G=phi^k(1+m/2^M): the skeleton phi^k is exact; the off-lattice part is input quantization (|m|/2^M <= half a rung), not a runtime rounding bound (B3 tightness).",
            json!(["docs/GEOMETRIC_DOWNCAST.md"]),
            json!([]),
        ),
        rc_item(
            "seedless_projection",
            "Seedless gamma_n JL/feature projection",
            "exact arithmetic; JL distortion measured",
            "phase_n(K)=gamma_n*K mod 2pi -> +-1/sqrt(r) replaces a random JL/feature map (no seed). An orthogonal variant (gamma_1 sign diagonal + subsampled Hadamard) removes the sign basis' 1/sqrt(d) floor and is exact at r = the padded power of two. Exact integer linearity; distortion measured.",
            json!(["docs/GEOMETRIC_DOWNCAST.md", "llm/docs/QWEN_PROTOCOL.md", "demos/geometric-downcast/qwen/README.md"]),
            json!(["demos/geometric-downcast/seedless_projection_linear.asm", "llm/tools/seedless_projection.py"]),
        ),
        rc_item(
            "operator_vs_frame",
            "Exact operator, declared frame",
            "exact operator; input-dependent frame; bounded transport",
            "The operator can be exact/seedless; the frame is selected by the input (weight-only 0.75 vs activation 0.93 top-1). Declare the frame and bound the transport.",
            json!(["docs/GEOMETRIC_DOWNCAST.md", "llm/docs/QWEN_PROTOCOL.md"]),
            json!([]),
        ),
    ];

    let contract = json!({
        "lane": "each entry names its lane (exact | acceptance | measurement)",
        "contribute": "an improvement, a refutation, or a modification must arrive with a reproducer and a gate or witness",
        "certified": false
    });

    let filtered = match args.get("id") {
        None | Some(Json::Null) => items,
        Some(Json::String(id)) => {
            let found: Vec<Json> = items
                .iter()
                .filter(|it| it.get("id").and_then(|v| v.as_str()) == Some(id.as_str()))
                .cloned()
                .collect();
            if found.is_empty() {
                return Err(format!("unknown rc id '{id}'"));
            }
            found
        }
        Some(_) => return Err("rc: 'id' must be a string".to_string()),
    };

    Ok(json!({
        "ok": true,
        "status": "experimental",
        "certified": false,
        "notice": RC_NOTICE,
        "contract": contract,
        "items": filtered
    }))
}

fn tool_defs() -> Json {
    json!([
        {
            "name": "scope",
            "description": "Declare whether a request is a Jotnar task before doing any work. verdict \"jotnar\" returns the purpose and a checklist; verdict \"outside\" returns the canonical scope-exit banner and what outside mode must not claim. Call this before authoring.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "request": {"type": "string", "description": "The user's request, as written."},
                    "verdict": {"type": "string", "enum": ["jotnar", "outside"]},
                    "reason": {"type": "string", "description": "One line: why this is or is not a Jotnar task."},
                    "shape": {"type": "string", "enum": ["map", "section", "retraction", "inference"], "description": "Required when verdict is 'jotnar'. map: forward only. section: claims f(s(y)) = y. retraction: claims r(f(x)) = x. inference: binds free inputs with declared priors. A reverse is not an inverse; say which one."}
                },
                "required": ["verdict"],
                "additionalProperties": false
            }
        },
        {
            "name": "help",
            "description": "Front door for v2: listing syntax (inputs, implicit outputs, nested calls, constants, literals, T2 spelling), the trust loop, and the acceptance tests. Use this when TUTORIAL.md is not readable from the session.",
            "inputSchema": {
                "type": "object",
                "properties": {},
                "additionalProperties": false
            }
        },
        {
            "name": "declare",
            "description": "v2: state the problem before authoring. Records the shape, the invariant that must survive the map, the claim ids that must pass, and (for a reverse) the full identify report and its hash. Returns a canonical declaration and its SHA-256; certify refuses a run without that hash and refuses a pass that does not match it.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "shape": {"type": "string", "enum": ["map", "section", "retraction", "inference"]},
                    "invariant": {"type": "string", "description": "The property that must survive the map, in one sentence."},
                    "claims": {"type": "array", "items": {"type": "string"}, "description": "Claim ids that must pass; certify may not add others."},
                    "identify": {"type": "object", "description": "The full report returned by `identify`. Required for section/retraction/inference; a hash alone is not a fiber declaration."},
                    "identify_sha256": {"type": "string", "description": "Required for section/retraction/inference: the hash returned by identify."},
                    "assumptions": {"type": "array", "items": {"type": "string"}, "description": "For inference: one assumption per free input, binding each free input to a prior."},
                    "bounds": {"type": "object", "description": "For assert_max_abs claims: {claim_id: {bound, source}}. The bound must be chosen before the run."}
                },
                "required": ["shape", "invariant"],
                "additionalProperties": false
            }
        },
        {
            "name": "numeric_model",
            "description": "Return the numeric model card: the phi-ladder, T2 planes, spoof identity, scale contract, bridge_f clamp caveat, preflight checklist, and T2-supported ops. Call before any T2 or precision task.",
            "inputSchema": {
                "type": "object",
                "properties": {},
                "additionalProperties": false
            }
        },
        {
            "name": "t2_encode",
            "description": "Encode floats into Jotnar T2 planes (s:i8, e:i32, m:i32, z:u8) using the trusted lattice codec. Use this instead of reimplementing phi-float encoding.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "values": {"type": "array", "items": {"type": "number"}},
                    "shape": {"type": "array", "items": {"type": "integer"}},
                    "m_bits": {"type": "integer"},
                    "exponent": {"type": "integer", "description": "Optional forced common exponent. Nonzero values must be finite and lie in (0,2) at that exponent; magnitudes at or below half a step encode as canonical zero, and out-of-range or non-finite values refuse. Used by CONFIG common_e exact ADD/SUB."}
                },
                "required": ["values"],
                "additionalProperties": false
            }
        },
        {
            "name": "t2_decode",
            "description": "Decode Jotnar T2 planes back to floats using the trusted lattice codec. Disclosure only; it does not change the artifact.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "s": {"type": "array", "items": {"type": "integer"}},
                    "e": {"type": "array", "items": {"type": "integer"}},
                    "m": {"type": "array", "items": {"type": "integer"}},
                    "z": {"type": "array", "items": {"type": "integer"}},
                    "shape": {"type": "array", "items": {"type": "integer"}},
                    "m_bits": {"type": "integer"}
                },
                "required": ["s", "e", "z"],
                "additionalProperties": false
            }
        },
        {
            "name": "ops",
            "description": "List the Jotnar mnemonic registry with arity. Query this instead of recalling mnemonics. The count is whatever the linked core provides. Optional `filter` substring, optional `has_pattern` to keep only ported ops.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "filter": {"type": "string"},
                    "has_pattern": {"type": "boolean"},
                    "t2_only": {"type": "boolean"}
                },
                "additionalProperties": false
            }
        },
        {
            "name": "explain",
            "description": "Explain one mnemonic: arity, layout signature, reference pattern, and (with kind/target) actual availability. `kind` accepts T2/T/F/F64/I/I64/U8/Bool; `target` accepts interpreter/nonfpu/c/rust/cuda/hip/vulkan/all. Without kind it returns the capability matrix.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "mnemonic": {"type": "string"},
                    "kind": {"type": "string"},
                    "target": {"type": "string"}
                },
                "required": ["mnemonic"],
                "additionalProperties": false
            }
        },
        {
            "name": "check",
            "description": "Assemble and bind a listing (parse + macro expansion + arity + use-before-def). Returns {ok, instructions, inputs, state} or {ok:false, error}. Always the first stage.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "listing": {"type": "string", "description": "Inline Jotnar listing text."},
                    "listing_path": {"type": "string", "description": "Alternatively, a path to a listing."},
                    "target": {"type": "string", "description": "Capability target for the preflight (default interpreter)."}
                },
                "additionalProperties": false
            }
        },
        {
            "name": "verify",
            "description": "Run layout unification and the op/kind/target capability preflight. Fails before `run` when an op has no reference for the listing's kind (for example F64 SUB/TRANSPOSE or T2 ARGMAX) or when an input is rebound to a different layout. `target` defaults to interpreter; use nonfpu or all for emission preflight.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "listing": {"type": "string"},
                    "listing_path": {"type": "string"},
                    "target": {"type": "string"}
                },
                "additionalProperties": false
            }
        },
        {
            "name": "run",
            "description": "Run the reference interpreter on a JSON payload. Returns per-stream kind, shape, and exact_hash. This is the reference oracle, not a target.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "listing": {"type": "string"},
                    "listing_path": {"type": "string"},
                    "payload": {"type": "object", "description": "{\"streams\": {name: {kind, shape, data}}}"},
                    "payload_path": {"type": "string", "description": "Path to a payload JSON file (preferred for large payloads)."},
                    "outputs": {"type": "array", "items": {"type": "string"}}
                },
                "additionalProperties": false
            }
        },
        {
            "name": "run_values",
            "description": "Bounded value inspection for interpreter outputs. T2 streams are decoded with the trusted codec; F32/F64/I64/U8/Bool are returned as numbers. Use this to debug a failing agreement or parity without a shell. Never a claim by itself.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "listing": {"type": "string"},
                    "listing_path": {"type": "string"},
                    "payload": {"type": "object"},
                    "payload_path": {"type": "string"},
                    "outputs": {"type": "array", "items": {"type": "string"}},
                    "max_elements": {"type": "integer", "description": "Per-stream cap (default 16, max 4096)."},
                    "include_planes": {"type": "boolean", "description": "Include the raw T2 s/e/m/z planes."}
                },
                "additionalProperties": false
            }
        },
        {
            "name": "emit",
            "description": "Lower a listing to one target (c, nonfpu, cuda, hip, rust, vulkan). Returns the artifact hash and stream declaration; set include_source for the source text. Do not hand-edit emitted source.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "listing": {"type": "string"},
                    "listing_path": {"type": "string"},
                    "payload": {"type": "object"},
                    "payload_path": {"type": "string"},
                    "outputs": {"type": "array", "items": {"type": "string"}},
                    "target": {"type": "string", "enum": ["c", "nonfpu", "cuda", "hip", "rust", "rust-step", "vulkan"], "description": "Lowering target. 'rust-step' emits the table-driven step realization."},
                    "out": {"type": "string"},
                    "include_source": {"type": "boolean"},
                    "fp16": {"type": "boolean"}
                },
                "required": ["outputs"],
                "additionalProperties": false
            }
        },
        {
            "name": "certify",
            "description": "Walk the trust loop for a listing: assemble, verify layouts, run the interpreter, emit and build targets, and gate the result. Exact kinds (I/U8/Bool/T2) get byte parity; float outputs need an 'agreement' block plus a 'reference' and are gated on declared corr/max/mean bounds. When 'targets' includes cuda, the emitted CUDA artifact is executed with f32-staged float inputs/outputs and gated against the reference. Writes a sealed certificate that jotnar-lab accepts. This is the deliverable.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "Stable program name; also the run directory."},
                    "declaration": {"type": "object", "description": "v2: the object returned by `declare`. Required."},
                    "declaration_sha256": {"type": "string", "description": "v2: the hash returned by `declare`. Required."},
                    "on_collision": {
                        "type": "string",
                        "enum": ["fail", "suffix"],
                        "description": "On an active run name: fail (default) or append a content hash and return the resolved name."
                    },
                    "listing": {"type": "string"},
                    "listing_path": {"type": "string"},
                    "payload": {"type": "object"},
                    "payload_path": {"type": "string"},
                    "outputs": {"type": "array", "items": {"type": "string"}},
                    "host_assets": {"type": "array", "items": {"type": "string"}, "description": "Paths to host-supplied tables/assets; each is hashed and cited as an artifact (W1)."},
                    "targets": {"type": "array", "items": {"type": "string"}},
                    "claims": {
                        "type": "array",
                        "description": "Machine-checkable claims. Predicates: assert_zero (exact) and assert_max_abs (acceptance, requires bound + bound_source). Each entry is {id?, stream, predicate, expected?, subject?, bound?, bound_source?, derivation?}. A claim's stream is emitted and parity-gated automatically; a failing or not_tested claim fails the certificate.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "id": {"type": "string"},
                                "stream": {"type": "string"},
                                "predicate": {"type": "string", "enum": ["assert_zero", "assert_max_abs"]},
                                "expected": {"description": "Documentation of the expected value; assert_zero expects 0."},
                                "subject": {"type": "string", "description": "Human note, not a claim."},
                                "bound": {"type": "number", "description": "assert_max_abs: the absolute bound, >= 0."},
                                "bound_source": {"type": "string", "description": "assert_max_abs: where the bound came from; a bound fitted to the measured residual is refused."},
                                "derivation": {"type": "object", "description": "Optional derivation, e.g. {bridge_ops: N, rung_rel: 0.000939, scale: S}. If bridge_ops is present it must match the listing's bridge-op count."}
                            },
                            "required": ["stream"],
                            "additionalProperties": false
                        }
                    },
                    "proves": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Refused: prose proves are no longer admitted. Declare claims[] instead; generated proves are derived from gates."
                    },
                    "does_not_prove": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Additional task-specific boundaries to append to the certificate's does_not_prove list (for example the host robust mode)."
                    },
                    "parity": {"type": "boolean", "description": "Run the nonfpu differential gate (default true). If false, an 'agreement' block and a 'reference' are required; otherwise certify refuses to seal an ungated certificate."},
                    "agreement": {
                        "type": "object",
                        "description": "Per float output: {corr_min?, max_abs?, mean_abs?, label?}. Supplying this replaces the exact gate with an agreement gate."
                    },
                    "reference": {
                        "type": "object",
                        "description": "Reference outputs for the agreement gate, in payload format."
                    },
                    "reference_path": {"type": "string", "description": "Path to a reference JSON file."}
                },
                "required": ["name", "outputs"],
                "additionalProperties": false
            }
        },
        {
            "name": "verify_claims",
            "description": "Re-evaluate a claim-bearing certificate's claims[] against the certified artifact outputs. Does not trust the stored status. A not_tested claim or a stored/measured disagreement is bottom, never a pass. Use --verify-claims on the CLI for the drift gate.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "certificate": {"type": "string", "description": "Path to runs/<name>/certificate.json."}
                },
                "required": ["certificate"],
                "additionalProperties": false
            }
        },
        {
            "name": "verify_toolchain",
            "description": "Compare a certificate's recorded toolchain identity (upstream commit, mnemonic-registry hash, applied-ops ledger) to the running binary. A mismatch means the certificate was produced by different numeric semantics: it is a sealed historical claim, not a claim about this toolchain.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "certificate": {"type": "string", "description": "Path to runs/<name>/certificate.json."}
                },
                "required": ["certificate"],
                "additionalProperties": false
            }
        },
        {
            "name": "certify_chain",
            "description": "Certify a composition of certified child listings. Re-runs each child's reference interpreter on the chained payload, injects seam outputs into the next link's inputs, and gates the final claims itself. Child certificate hashes are cited; child verdicts are never inherited. The chain cert states that the child emitted artifacts are not re-run in sequence.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "on_collision": {"type": "string", "enum": ["fail", "suffix"]},
                    "links": {
                        "type": "array",
                        "description": "At least two. Each {certificate, inputs?}; inputs maps an input name to a reference like link0.P.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "certificate": {"type": "string"},
                                "inputs": {"type": "object", "additionalProperties": {"type": "string"}}
                            },
                            "required": ["certificate"],
                            "additionalProperties": false
                        }
                    },
                    "claims": {
                        "type": "array",
                        "description": "Final claims. Each {id?, left, right, predicate?, bound?, bound_source?}; left/right are references like link1.U or link0.input.U.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "id": {"type": "string"},
                                "left": {"type": "string"},
                                "right": {"type": "string"},
                                "predicate": {"type": "string", "enum": ["assert_zero", "assert_max_abs"]},
                                "bound": {"type": "number"},
                                "bound_source": {"type": "string"}
                            },
                            "required": ["left", "right"],
                            "additionalProperties": false
                        }
                    }
                },
                "required": ["name", "links", "claims"],
                "additionalProperties": false
            }
        },
        {
            "name": "verify_chain",
            "description": "Re-run a chain certificate from its cited child copies and re-evaluate its final claims. Checks the chain.json binding and the child copy hashes. Does not inherit child verdicts.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "certificate": {"type": "string"}
                },
                "required": ["certificate"],
                "additionalProperties": false
            }
        },
        {
            "name": "identify",
            "description": "Static identifiability (X2): classify inputs as determined, free, or dropped relative to the declared outputs, and list the lossy ops on each path. intent=section|inverse refuses a lossy path and names the op (X3). A refusal is a result.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "listing": {"type": "string"},
                    "listing_path": {"type": "string"},
                    "outputs": {"type": "array", "items": {"type": "string"}, "description": "Declared outputs; inferred as unconsumed produced streams if omitted."},
                    "intent": {"type": "string", "enum": ["query", "section", "inverse"]}
                },
                "additionalProperties": false
            }
        },
        {
            "name": "trace",
            "description": "Diagnostic only: re-emit every intermediate stream to the nonfpu target, run it on the payload, and report the first instruction whose bytes differ from the interpreter, with the first mismatching element/plane. Use when certify says exact=false. This produces no certificate.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "Trace run directory under runs/."},
                    "listing": {"type": "string"},
                    "listing_path": {"type": "string"},
                    "payload": {"type": "object"},
                    "payload_path": {"type": "string"}
                },
                "additionalProperties": false
            }
        },
        {
            "name": "certify_artifact",
            "description": "Certify a pre-built artifact (for example a CUDA graph) against an independent reference. Mixed input dtypes are supported; float outputs use an agreement gate, exact outputs (i64/u8/bool) use byte equality. Optional `repeats` adds a run-to-run control; with one run the certificate states that run-to-run determinism was not tested. Use when the graph is too large to re-run through the interpreter. Writes a sealed certificate and the run layout publish expects.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "artifact": {"type": "string"},
                    "manifest": {"type": "string"},
                    "listing": {"type": "string"},
                    "inputs_dir": {"type": "string"},
                    "reference": {"type": "string", "description": "Raw reference file; dtype from reference_dtype."},
                    "output": {"type": "string"},
                    "shape": {"type": "array", "items": {"type": "integer"}},
                    "output_dtype": {"type": "string", "enum": ["f32", "f64", "i64", "u8", "bool"], "description": "Default f32."},
                    "reference_dtype": {"type": "string", "enum": ["f32", "f64", "i64", "u8", "bool"], "description": "Default output_dtype."},
                    "input_dtypes": {"type": "object", "description": "Per-input dtype: f32 (default), f64, i64, u8, bool."},
                    "input_suffixes": {"type": "object", "description": "Per-input file suffix; default .<dtype>."},
                    "repeats": {"type": "integer", "minimum": 1, "maximum": 32, "description": "Times to run the artifact on the staged input; >1 adds a run-to-run agreement control. Default 1."},
                    "agreement": {"type": "object", "description": "Required for a float output; not used for an exact output."},
                    "target": {"type": "string", "description": "Default cuda."}
                },
                "required": ["name", "artifact", "manifest", "inputs_dir", "reference", "output", "shape"],
                "additionalProperties": false
            }
        },
        {
            "name": "publish",
            "description": "Freeze a certified run as a host-facing interface. Copies the listing, artifact, and certificate into published/<slug>/v<N>/ and generates a Python binding from the manifest. Does not publish the emitted source. Call only when the user explicitly asks to integrate or use the feature from a program.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "The certified run to publish."},
                    "target": {"type": "string", "enum": ["nonfpu", "c", "rust"]}
                },
                "required": ["name"],
                "additionalProperties": false
            }
        },
        {
            "name": "step",
            "description": "Run a Jotnar step listing for N steps on a payload file. The step is the listing; this tool only moves STEP/LR and the P/M/V outputs into the next step. The listing must use the linked core's ops (ADAM and the *_BWD ops are not in the default build). Returns losses and parameter SHA-256. Acceptance lane, not a certificate.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "step_path": {"type": "string", "description": "Path to the generated step listing."},
                    "payload_path": {"type": "string", "description": "Path to the payload JSON (forward inputs + M/V/G_L are initialised if missing)."},
                    "steps": {"type": "integer", "description": "Optimizer steps (default 1)."},
                    "lr": {"type": "number", "description": "Learning rate (default 2e-4)."},
                    "loss": {"type": "string", "description": "Loss stream (default L)."},
                    "target": {"type": "string", "enum": ["interpreter", "rust-step"], "description": "Executor: the interpreter (default, the oracle) or the table-driven Rust realization (requires the MCP `train` feature at runtime; refuses by name otherwise)."},
                    "params": {"type": "array", "items": {"type": "string"}, "description": "Trainable streams; defaults to CONFIG train in the step listing."},
                    "save_dir": {"type": "string", "description": "Optional directory for final P_*.f32 files."},
                    "out": {"type": "string", "description": "Optional path for run.json."}
                },
                "required": ["step_path", "payload_path"],
                "additionalProperties": false
            }
        },
        {
            "name": "rc",
            "description": "Release-candidate (experimental) techniques the tool is aware of: T2->T downcast, phi-block round-trip, phi-scale moment, Gaussian amplitude, seedless gamma_n projection, exact-operator/declared-frame. Returns an envelope (status, certified:false, notice, contract, items); with `id`, the same envelope filtered to one entry. NOT certified; sessions are encouraged to improve, refute, or modify them with a gate/witness and record the result.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "id": {"type": "string", "description": "Optional technique id; returns the envelope filtered to that one entry."}
                },
                "additionalProperties": false
            }
        },
    ])
}

fn dispatch(name: &str, args: &Json) -> Result<Json, String> {
    match name {
        "scope" => t_scope(args),
        "help" => t_help(args),
        "declare" => t_declare(args),
        "numeric_model" => t_numeric_model(args),
        "t2_encode" => t_t2_encode(args),
        "t2_decode" => t_t2_decode(args),
        "ops" => t_ops(args),
        "explain" => t_explain(args),
        "check" => t_check(args),
        "verify" => t_verify(args),
        "run" => t_run(args),
        "step" => t_step(args),
        "run_values" => t_run_values(args),
        "emit" => t_emit(args),
        "certify" => t_certify(args),
        "verify_claims" => {
            let p = args
                .get("certificate")
                .and_then(|v| v.as_str())
                .ok_or_else(|| "missing 'certificate'".to_string())?;
            certify::verify_claims_at(Path::new(p))
        }
        "verify_toolchain" => {
            let p = args
                .get("certificate")
                .and_then(|v| v.as_str())
                .ok_or_else(|| "missing 'certificate'".to_string())?;
            toolchain::verify_at(Path::new(p))
        }
        "identify" => t_identify(args),
        "certify_chain" => chain::certify_chain(args),
        "verify_chain" => {
            let p = args
                .get("certificate")
                .and_then(|v| v.as_str())
                .ok_or_else(|| "missing 'certificate'".to_string())?;
            chain::verify_chain_at(Path::new(p))
        }
        "trace" => certify::trace(args),
        "certify_artifact" => artifact::certify_artifact(args),
        "publish" => t_publish(args),
        "rc" => t_rc(args),
        other => Err(format!("unknown tool '{other}'")),
    }
}

fn respond(msg: Json) -> io::Result<()> {
    let mut out = io::stdout().lock();
    serde_json::to_writer(&mut out, &msg)?;
    out.write_all(b"\n")?;
    out.flush()
}

fn respond_result(id: Json, result: Json) {
    let _ = respond(json!({"jsonrpc": "2.0", "id": id, "result": result}));
}

fn respond_error(id: Json, code: i64, message: String) {
    let _ = respond(json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": {"code": code, "message": message}
    }));
}

fn handle(msg: Json) {
    let id = msg.get("id").cloned();
    let method = msg.get("method").and_then(|m| m.as_str()).unwrap_or("");
    let params = msg.get("params").cloned().unwrap_or_else(|| json!({}));

    // Notifications have no id and never get a response.
    let is_notification = id.is_none();

    match method {
        "initialize" => {
            let requested = params
                .get("protocolVersion")
                .and_then(|v| v.as_str())
                .unwrap_or("2024-11-05");
            let known = ["2024-11-05", "2025-03-26", "2025-06-18", "2025-11-25"];
            let version = if known.contains(&requested) {
                requested
            } else {
                "2024-11-05"
            };
            respond_result(
                id.unwrap_or(Json::Null),
                json!({
                    "protocolVersion": version,
                    "capabilities": {"tools": {"listChanged": false}},
                    "serverInfo": {
                        "name": SERVER_NAME,
                        "version": SERVER_VERSION,
                        "variant": "v2",
                        "implementation": "jotnar-mcp-v2"
                    },
                    "instructions": INSTRUCTIONS
                }),
            );
        }
        "notifications/initialized" | "initialized" => {}
        "ping" => respond_result(id.unwrap_or(Json::Null), json!({})),
        "tools/list" => respond_result(id.unwrap_or(Json::Null), json!({"tools": tool_defs()})),
        "resources/list" => respond_result(id.unwrap_or(Json::Null), json!({"resources": []})),
        "resources/templates/list" => {
            respond_result(id.unwrap_or(Json::Null), json!({"resourceTemplates": []}))
        }
        "prompts/list" => respond_result(id.unwrap_or(Json::Null), json!({"prompts": []})),
        "tools/call" => {
            if is_notification {
                return;
            }
            let name = params
                .get("name")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            let args = params
                .get("arguments")
                .cloned()
                .unwrap_or_else(|| json!({}));
            match dispatch(&name, &args) {
                Ok(value) => {
                    let text = serde_json::to_string_pretty(&value).unwrap_or_default();
                    respond_result(
                        id.unwrap_or(Json::Null),
                        json!({
                            "content": [{"type": "text", "text": text}],
                            "isError": false
                        }),
                    );
                }
                Err(e) => {
                    respond_result(
                        id.unwrap_or(Json::Null),
                        json!({
                            "content": [{"type": "text", "text": e}],
                            "isError": true
                        }),
                    );
                }
            }
        }
        _ => {
            if !is_notification {
                respond_error(
                    id.unwrap_or(Json::Null),
                    -32601,
                    format!("method not found: {method}"),
                );
            }
        }
    }
}

/// One-time corpus migration (B4): mark a `current` certificate that has no
/// toolchain identity as `historical`, record its unknown provenance, and keep
/// the old seal hash. This is bookkeeping, not arithmetic.
fn migrate_corpus(dir: &Path) -> Result<Json, String> {
    let mut migrated = Vec::new();
    let mut skipped = 0usize;
    let entries = std::fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    for entry in entries {
        let entry = entry.map_err(|e| e.to_string())?;
        let cert_path = entry.path().join("certificate.json");
        if !cert_path.is_file() {
            continue;
        }
        let text = std::fs::read_to_string(&cert_path).map_err(|e| e.to_string())?;
        let v: Json = serde_json::from_str(&text).map_err(|e| e.to_string())?;
        let current = v.get("status").and_then(|x| x.as_str()) == Some("current");
        if !current || v.get("toolchain").is_some() {
            skipped += 1;
            continue;
        }
        let old_sha = v
            .get("certificate_sha256")
            .and_then(|x| x.as_str())
            .map(|s| s.to_string());
        let mut c = jotnar_lab::model::Certificate::read(&cert_path)?;
        c.status = jotnar_lab::model::Status::Historical;
        c.seal();
        let mut out = serde_json::to_value(&c).map_err(|e| e.to_string())?;
        if let Some(obj) = out.as_object_mut() {
            obj.insert(
                "toolchain".to_string(),
                json!({
                    "status": "unknown",
                    "note": "pre-toolchain certificate; migrated to historical by B4",
                    "jotnar_commit": "unknown",
                    "mcp_version": "unknown",
                    "registry_sha256": "unknown",
                    "registry_count": Json::Null,
                    "ops_ledger_sha256": "unknown",
                    "ops_ledger_entries": Json::Null,
                }),
            );
            obj.insert(
                "migration".to_string(),
                json!({
                    "from_status": "current",
                    "from_certificate_sha256": old_sha,
                    "reason": "B4 corpus provenance: pre-toolchain certificate marked historical; provenance unknown",
                }),
            );
        }
        let mut text = serde_json::to_string_pretty(&out).map_err(|e| e.to_string())?;
        text.push('\n');
        std::fs::write(&cert_path, text).map_err(|e| e.to_string())?;
        migrated.push(cert_path.display().to_string());
    }
    Ok(json!({
        "ok": true,
        "migrated": migrated,
        "skipped": skipped,
        "note": "current certificates without toolchain are now historical with unknown provenance",
    }))
}

fn main() {
    let argv: Vec<String> = std::env::args().collect();
    if let Some(i) = argv.iter().position(|a| a == "--surface") {
        if argv
            .get(i + 1)
            .map(|s| s.eq_ignore_ascii_case("v3"))
            .unwrap_or(false)
        {
            std::env::set_var("JOTNAR_SURFACE", "v3");
        }
    }
    if let Some(i) = argv.iter().position(|a| a == "--verify-claims") {
        let Some(path) = argv.get(i + 1) else {
            eprintln!("usage: jotnar-mcp --verify-claims <certificate.json>");
            std::process::exit(1);
        };
        match certify::verify_claims_at(Path::new(path)) {
            Ok(v) => {
                println!("{}", serde_json::to_string_pretty(&v).unwrap_or_default());
                let verdict = v
                    .get("verdict")
                    .and_then(|x| x.as_str())
                    .unwrap_or("bottom");
                let ok = v.get("ok").and_then(|x| x.as_bool()).unwrap_or(false);
                if !ok || verdict == "bottom" {
                    std::process::exit(1);
                }
                if verdict == "fail" {
                    std::process::exit(2);
                }
                std::process::exit(0);
            }
            Err(e) => {
                eprintln!("verify-claims: {e}");
                std::process::exit(1);
            }
        }
    }
    if let Some(i) = argv.iter().position(|a| a == "--verify-toolchain") {
        let Some(path) = argv.get(i + 1) else {
            eprintln!("usage: jotnar-mcp --verify-toolchain <certificate.json>");
            std::process::exit(1);
        };
        match toolchain::verify_at(Path::new(path)) {
            Ok(v) => {
                println!("{}", serde_json::to_string_pretty(&v).unwrap_or_default());
                let ok = v.get("ok").and_then(|x| x.as_bool()).unwrap_or(false);
                std::process::exit(if ok { 0 } else { 1 });
            }
            Err(e) => {
                eprintln!("verify-toolchain: {e}");
                std::process::exit(1);
            }
        }
    }
    if let Some(i) = argv.iter().position(|a| a == "--verify-chain") {
        let Some(path) = argv.get(i + 1) else {
            eprintln!("usage: jotnar-mcp --verify-chain <certificate.json>");
            std::process::exit(1);
        };
        match chain::verify_chain_at(Path::new(path)) {
            Ok(v) => {
                println!("{}", serde_json::to_string_pretty(&v).unwrap_or_default());
                let verdict = v
                    .get("verdict")
                    .and_then(|x| x.as_str())
                    .unwrap_or("bottom");
                let ok = v.get("ok").and_then(|x| x.as_bool()).unwrap_or(false);
                if !ok || verdict == "bottom" {
                    std::process::exit(1);
                }
                if verdict == "fail" {
                    std::process::exit(2);
                }
                std::process::exit(0);
            }
            Err(e) => {
                eprintln!("verify-chain: {e}");
                std::process::exit(1);
            }
        }
    }
    if let Some(i) = argv.iter().position(|a| a == "--migrate-corpus") {
        let dir = argv.get(i + 1).map(Path::new).unwrap_or(Path::new("runs"));
        match migrate_corpus(dir) {
            Ok(v) => {
                println!("{}", serde_json::to_string_pretty(&v).unwrap_or_default());
                std::process::exit(0);
            }
            Err(e) => {
                eprintln!("migrate-corpus: {e}");
                std::process::exit(1);
            }
        }
    }
    if std::env::args().any(|a| a == "--registry") {
        let reg = jotnar::ops::registry();
        for name in reg.names() {
            println!("{name}");
        }
        eprintln!("{} mnemonics", reg.len());
        return;
    }
    // Keep stdout clean for the protocol.
    eprintln!(
        "jotnar-mcp-v2 {} (root={}, out={}, published={})",
        SERVER_VERSION,
        ctx().root.display(),
        ctx().out.display(),
        ctx().published.display()
    );
    let stdin = io::stdin();
    for line in stdin.lock().lines() {
        let line = match line {
            Ok(l) => l,
            Err(e) => {
                eprintln!("stdin: {e}");
                break;
            }
        };
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        match serde_json::from_str::<Json>(line) {
            Ok(msg) => handle(msg),
            Err(e) => eprintln!("bad JSON-RPC message: {e}"),
        }
    }
}

#[cfg(test)]
mod check_tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn check_surfaces_verify_errors() {
        let listing = "CONFIG t2 24\nIN A AS T:[2,3]\nIN B AS T:[1,4]\nC = CONCAT(A, B, 0)\n";
        let out = t_check(&json!({"listing": listing})).expect("check");
        assert_eq!(out["ok"], json!(false));
        assert_eq!(out["stage"], json!("verify"));
        let errors = out["errors"].as_array().expect("errors array");
        assert!(
            errors
                .iter()
                .any(|e| e.as_str().unwrap_or("").contains("CONCAT geometry")),
            "{errors:?}"
        );
    }
}
