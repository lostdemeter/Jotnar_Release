use std::path::{Path, PathBuf};
use std::process::ExitCode;

use jotnar::asm::{self, AsmOptions};
use jotnar::codegen::{self, CompileOptions, Target};
use jotnar::payload;

fn usage() -> &'static str {
    "jotnar — geometric assembly (Rust reference)\n\
     \n\
     usage:\n\
       jotnar check  <file.asm> [--stdlib DIR]\n\
       jotnar verify <file.asm> [--stdlib DIR] [--json]\n\
       jotnar run    <file.asm> --payload FILE [--out FILE] [--outputs a,b] [--threads N] [--stdlib DIR]\n\
       jotnar emit-c <file.asm> --payload FILE --outputs a,b [--out FILE.c] [--stdlib DIR]\n\
       jotnar emit-rust <file.asm> --payload FILE --outputs a,b [--out FILE.rs] [--stdlib DIR] (needs rustc)\n\
       jotnar emit-step <file.asm> --payload FILE --outputs a,b [--out FILE.rs] [--stdlib DIR] (table-driven step, needs rustc)\n\
       jotnar build  <file.asm> --payload FILE --outputs a,b [--workdir DIR] [--name NAME] [--stdlib DIR] [--shape-only] [--stage-out FILE] [--descriptor-only] [--opt 0..3] [--opt-report]\n\
       jotnar repeat <file.asm> --payload FILE [--grow a,b] [--out FILE] [--stdlib DIR]\n\
       jotnar fusion <file.asm> --plan FILE --out FILE [--provenance FILE] [--stdlib DIR]\n\
       jotnar downcast <file.asm> --plan FILE --out FILE [--provenance FILE] [--payload FILE] [--outputs a,b] [--bound B] [--stdlib DIR]\n\
       jotnar opt <file.asm> [--payload FILE] [--payload-out FILE] [--outputs a,b] [--opt 0..3] [--precompose-bound B] [--out FILE] [--opt-report] [--stdlib DIR]\n\
       jotnar ops\n"
}

struct Args {
    cmd: String,
    file: PathBuf,
    stdlib: Option<PathBuf>,
    payload: Option<PathBuf>,
    out: Option<PathBuf>,
    outputs: Option<Vec<String>>,
    json: bool,
    workdir: Option<PathBuf>,
    name: Option<String>,
    target: String,
    fp16: bool,
    grow: Option<Vec<String>>,
    plan: Option<PathBuf>,
    provenance: Option<PathBuf>,
    bound: Option<f64>,
    precompose_bound: Option<f64>,
    payload_out: Option<PathBuf>,
    threads: usize,
    shape_only: bool,
    stage_out: Option<PathBuf>,
    descriptor_only: bool,
    opt: u8,
    opt_report: bool,
}

fn parse_args() -> Result<Args, String> {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        return Err(usage().to_string());
    }
    let cmd = args.remove(0);
    if cmd == "-h" || cmd == "--help" || cmd == "help" {
        return Err(usage().to_string());
    }
    if args.first().map(|s| s == "-h" || s == "--help").unwrap_or(false) {
        return Err(usage().to_string());
    }
    if cmd == "ops" {
        return Ok(Args {
            cmd,
            file: PathBuf::new(),
            stdlib: None,
            payload: None,
            out: None,
            outputs: None,
            json: false,
            workdir: None,
            name: None,
            target: "c".to_string(),
            fp16: false,
            grow: None,
            plan: None,
            provenance: None,
            bound: None,
            precompose_bound: None,
            payload_out: None,
            threads: 1,
            shape_only: false,
            stage_out: None,
            descriptor_only: false,
            opt: 0,
            opt_report: false,
        });
    }
    let file = if args.is_empty() {
        return Err(format!("{cmd}: missing listing path\n\n{}", usage()));
    } else {
        PathBuf::from(args.remove(0))
    };
    let mut a = Args {
        cmd,
        file,
        stdlib: None,
        payload: None,
        out: None,
        outputs: None,
        json: false,
        workdir: None,
        name: None,
        target: "c".to_string(),
        fp16: false,
        grow: None,
        plan: None,
        provenance: None,
        bound: None,
        precompose_bound: None,
        payload_out: None,
        threads: 1,
        shape_only: false,
        stage_out: None,
        descriptor_only: false,
        opt: 0,
        opt_report: false,
    };
    let mut it = args.into_iter();
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--stdlib" => {
                a.stdlib = Some(PathBuf::from(
                    it.next().ok_or("--stdlib needs a directory")?,
                ))
            }
            "--payload" | "--in" => {
                a.payload = Some(PathBuf::from(it.next().ok_or("--payload needs a file")?))
            }
            "--out" => a.out = Some(PathBuf::from(it.next().ok_or("--out needs a file")?)),
            "--outputs" => {
                let s = it.next().ok_or("--outputs needs a comma list")?;
                a.outputs = Some(s.split(',').map(|s| s.trim().to_string()).collect());
            }
            "--bound" => {
                let s = it.next().ok_or("--bound needs a number")?;
                a.bound = Some(s.parse().map_err(|_| format!("--bound: bad number {s:?}"))?);
            }
            "--precompose-bound" => {
                let s = it.next().ok_or("--precompose-bound needs a number")?;
                let v: f64 = s
                    .parse()
                    .map_err(|_| format!("--precompose-bound: bad number {s:?}"))?;
                if !v.is_finite() || v < 0.0 {
                    return Err(format!(
                        "--precompose-bound must be finite and >= 0 (got {s})"
                    ));
                }
                a.precompose_bound = Some(v);
            }
            "--payload-out" => {
                a.payload_out = Some(PathBuf::from(
                    it.next().ok_or("--payload-out needs a file")?,
                ))
            }
            "--json" => a.json = true,
            "--workdir" => {
                a.workdir = Some(PathBuf::from(it.next().ok_or("--workdir needs a dir")?))
            }
            "--name" => a.name = Some(it.next().ok_or("--name needs a value")?),
            "--target" => a.target = it.next().ok_or("--target needs a value")?,
            "--fp16" => a.fp16 = true,
            "--shape-only" => a.shape_only = true,
            "--opt" => {
                let s = it.next().ok_or("--opt needs a level")?;
                a.opt = s.parse::<u8>().map_err(|e| format!("bad --opt: {e}"))?;
                if a.opt > 3 {
                    return Err("--opt must be 0..3".to_string());
                }
            }
            "--opt-report" => a.opt_report = true,
            "--no-opt" => a.opt = 0,
            _ if arg.starts_with("-O") && arg.len() == 3 => {
                a.opt = arg[2..3]
                    .parse::<u8>()
                    .map_err(|e| format!("bad {arg}: {e}"))?;
                if a.opt > 3 {
                    return Err(format!("{arg}: level must be 0..3"));
                }
            }
            _ if arg.starts_with("--opt=") => {
                a.opt = arg[6..]
                    .parse::<u8>()
                    .map_err(|e| format!("bad {arg}: {e}"))?;
                if a.opt > 3 {
                    return Err(format!("{arg}: level must be 0..3"));
                }
            }
            "--stage-out" => {
                a.stage_out = Some(PathBuf::from(it.next().ok_or("--stage-out needs a file")?))
            }
            "--descriptor-only" => a.descriptor_only = true,
            "--threads" => {
                let s = it.next().ok_or("--threads needs a count")?;
                a.threads = s
                    .parse::<usize>()
                    .map_err(|e| format!("bad --threads: {e}"))?;
                if a.threads == 0 {
                    return Err("--threads must be >= 1".to_string());
                }
            }
            "--grow" => {
                let s = it.next().ok_or("--grow needs a comma list")?;
                a.grow = Some(s.split(',').map(|x| x.trim().to_string()).collect());
            }
            "--plan" => a.plan = Some(PathBuf::from(it.next().ok_or("--plan needs a file")?)),
            "--provenance" => {
                a.provenance = Some(PathBuf::from(it.next().ok_or("--provenance needs a file")?))
            }
            "-h" | "--help" => return Err(usage().to_string()),
            other => return Err(format!("unknown argument '{other}'\n\n{}", usage())),
        }
    }
    Ok(a)
}

fn maybe_optimize(
    text: &mut String,
    asm_opts: &AsmOptions,
    level: u8,
    outputs: &[String],
    report: bool,
    feeds: Option<&mut jotnar::payload::Feeds>,
    precompose_bound: Option<f64>,
) -> Result<Vec<String>, String> {
    if level == 0 {
        return Ok(Vec::new());
    }
    let mut added = Vec::new();
    // Level 2: projection–weight precomposition. It needs the weight values,
    // so it runs only when a payload was supplied (never for --shape-only).
    if level >= 2 {
        if let Some(feeds) = feeds {
            let (folded, rep) = jotnar::precompose::apply(
                text,
                asm_opts,
                feeds,
                outputs,
                level,
                precompose_bound,
            )
            .map_err(|e| e.to_string())?;
            if report {
                eprintln!("{rep}");
            }
            if !rep.added.is_empty() {
                *text = folded;
                added = rep.added.clone();
            }
        } else if report {
            eprintln!("precompose: skipped (no payload values; --shape-only or missing --payload)");
        }
    }
    let (reduced, rep) =
        jotnar::opt::optimize_text(text, asm_opts, level, outputs).map_err(|e| e.to_string())?;
    if report {
        eprintln!("{rep}");
    }
    *text = reduced;
    Ok(added)
}

fn options_for(path: &Path, stdlib: Option<PathBuf>) -> AsmOptions {
    let basedir = path.parent().unwrap_or(Path::new(".")).to_path_buf();
    let mut opts = AsmOptions::new(basedir);
    opts.stdlib = stdlib;
    opts.origin = Some(path.display().to_string());
    opts
}

fn main() -> ExitCode {
    match real_main() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            if e.starts_with("jotnar — geometric assembly") {
                println!("{e}");
                return ExitCode::SUCCESS;
            }
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}

fn real_main() -> Result<(), String> {
    let args = parse_args()?;
    if args.cmd == "ops" {
        let reg = jotnar::ops::registry();
        for name in reg.names() {
            let def = reg.get(name).unwrap();
            println!(
                "{:<14} {:>2} -> {:<2}  {}",
                name,
                def.arity_in,
                def.arity_out,
                if def.run.is_some() {
                    ""
                } else {
                    "(no pattern yet)"
                }
            );
        }
        println!("\n{} mnemonics", reg.len());
        return Ok(());
    }

    let mut text = std::fs::read_to_string(&args.file)
        .map_err(|e| format!("cannot read {}: {e}", args.file.display()))?;
    let opts = options_for(&args.file, args.stdlib);

    if args.cmd == "fusion" {
        let plan_path = args.plan.as_ref().ok_or("fusion: --plan is required")?;
        let out = args.out.as_ref().ok_or("fusion: --out is required")?;
        let plan_text = std::fs::read_to_string(plan_path)
            .map_err(|e| format!("cannot read {}: {e}", plan_path.display()))?;
        let plan: serde_json::Value =
            serde_json::from_str(&plan_text).map_err(|e| format!("bad fusion plan JSON: {e}"))?;
        let (fused, provenance) = jotnar::fusion::apply(&text, &plan).map_err(|e| e.to_string())?;
        // The fused listing must still assemble and bind before we write it.
        asm::assemble(&fused, &opts).map_err(|e| e.to_string())?;
        std::fs::write(out, fused).map_err(|e| format!("cannot write {}: {e}", out.display()))?;
        if let Some(p) = args.provenance.as_ref() {
            std::fs::write(p, serde_json::to_string_pretty(&provenance).unwrap())
                .map_err(|e| format!("cannot write {}: {e}", p.display()))?;
        }
        let n = provenance["groups"]
            .as_array()
            .map(|a| a.len())
            .unwrap_or(0);
        println!(
            "fusion: {n} group(s), pass {:?}, wrote {}",
            provenance["pass_version"].as_str().unwrap_or("?"),
            out.display()
        );
        return Ok(());
    }

    if args.cmd == "downcast" {
        let plan_path = args.plan.as_ref().ok_or("downcast: --plan is required")?;
        let out = args.out.as_ref().ok_or("downcast: --out is required")?;
        let plan_text = std::fs::read_to_string(plan_path)
            .map_err(|e| format!("cannot read {}: {e}", plan_path.display()))?;
        let plan: serde_json::Value = serde_json::from_str(&plan_text)
            .map_err(|e| format!("bad downcast plan JSON: {e}"))?;
        let (reduced, mut provenance) =
            jotnar::downcast::apply(&text, &opts, &plan).map_err(|e| e.to_string())?;
        // The reduced listing must still assemble and bind before we write it.
        // Point the error at the reduced text, not at the original file.
        let mut ropts = opts.clone();
        ropts.origin = Some(out.display().to_string());
        asm::assemble(&reduced, &ropts).map_err(|e| e.to_string())?;

        // Optional payload gate. `lane: exact` on a plan-supplied constant
        // (`precompose`) marks the plan `requires_gate`; refusing to write it
        // ungated is the whole point of the lane field.
        let lane = provenance["lane"].as_str().unwrap_or("exact");
        let requires_gate = provenance["requires_gate"].as_bool().unwrap_or(false);
        if let Some(payload_path) = args.payload.as_ref() {
            let payload = payload::read_payload(payload_path).map_err(|e| e.to_string())?;
            let outputs: Vec<String> = {
                // `--outputs` is additive: the plan/original outputs are always
                // gated, so a caller cannot narrow the gate past the rewritten
                // stream.
                let mut set: Vec<String> = provenance["outputs"]
                    .as_array()
                    .map(|a| {
                        a.iter()
                            .filter_map(|s| s.as_str().map(str::to_string))
                            .collect()
                    })
                    .unwrap_or_default();
                if let Some(extra) = args.outputs.clone() {
                    for o in extra {
                        if !set.contains(&o) {
                            set.push(o);
                        }
                    }
                }
                set
            };
            let lane = match lane {
                "acceptance" => jotnar::downcast::Lane::Acceptance,
                _ => jotnar::downcast::Lane::Exact,
            };
            let (bound, bound_source) = match (args.bound, plan.get("bound").and_then(|v| v.as_f64())) {
                (Some(b), _) => (Some(b), "cli --bound".to_string()),
                (None, Some(b)) => {
                    let src = plan
                        .get("bound_source")
                        .and_then(|v| v.as_str())
                        .ok_or("downcast: acceptance lane needs plan 'bound_source' next to 'bound'")?;
                    (Some(b), src.to_string())
                }
                (None, None) => (None, String::new()),
            };
            let mut report = jotnar::downcast::gate(
                &text, &reduced, &opts, &payload, &outputs, lane, bound,
            )
            .map_err(|e| e.to_string())?;
            if lane == jotnar::downcast::Lane::Acceptance {
                report["bound_source"] = serde_json::json!(bound_source);
            }
            provenance["gate"] = serde_json::json!("payload");
            provenance["verified"] = serde_json::json!(true);
            provenance["plan_file_sha256"] = serde_json::json!(jotnar::downcast::sha256_hex(
                plan_text.as_bytes()
            ));
            provenance["verification"] = report;
        } else if requires_gate {
            return Err(
                "downcast: plan declares lane=exact on a plan-supplied constant; \
                 pass --payload to gate the rewrite (refusing to write it ungated)"
                    .to_string(),
            );
        }

        let prov_bytes = serde_json::to_string_pretty(&provenance).unwrap();
        write_atomic(out, args.provenance.as_deref(), reduced.as_bytes(), prov_bytes.as_bytes())?;
        let n = provenance["groups"]
            .as_array()
            .map(|a| a.len())
            .unwrap_or(0);
        let gate_note = if provenance["verified"] == true {
            format!(
                ", gate {} max|Δ|={:.3e}",
                provenance["verification"]["lane"].as_str().unwrap_or("?"),
                provenance["verification"]["max_abs"].as_f64().unwrap_or(0.0)
            )
        } else {
            String::new()
        };
        println!(
            "downcast: {n} group(s), pass {:?}{gate_note}, wrote {}",
            provenance["pass_version"].as_str().unwrap_or("?"),
            out.display()
        );
        return Ok(());
    }

    if args.cmd == "opt" {
        // Standalone optimizer surface: the same pipeline `build --opt` uses,
        // without emitting a target. Precomposition needs the weight values, so
        // the payload is optional but required for the S1 fold.
        let mut payload = match args.payload.as_ref() {
            Some(p) => payload::read_payload(p).map_err(|e| e.to_string())?,
            None => jotnar::payload::Feeds::new(),
        };
        let outputs = match args.outputs.clone() {
            Some(o) => o,
            None => default_outputs(&text, &opts)?,
        };
        let added = maybe_optimize(
            &mut text,
            &opts,
            args.opt,
            &outputs,
            args.opt_report,
            if args.payload.is_some() {
                Some(&mut payload)
            } else {
                None
            },
            args.precompose_bound,
        )?;
        let payload_json = if added.is_empty() {
            None
        } else {
            let out = args.payload_out.as_ref().ok_or_else(|| {
                format!(
                    "opt: precompose folded {} weight(s) into new inputs ({}); \
                     pass --payload-out FILE to write the extended payload",
                    added.len(),
                    added.join(",")
                )
            })?;
            let json = payload::feeds_to_json(&payload, None).map_err(|e| e.to_string())?;
            Some((out.clone(), serde_json::to_string_pretty(&json).unwrap()))
        };
        match (args.out.as_ref(), &payload_json) {
            (Some(out), Some((ppath, pjson))) => {
                write_atomic(out, Some(ppath), text.as_bytes(), pjson.as_bytes())?;
            }
            (Some(out), None) => write_atomic(out, None, text.as_bytes(), b"")?,
            (None, Some((ppath, _))) => {
                write_payload(ppath, &payload)?;
                print!("{text}");
            }
            (None, None) => print!("{text}"),
        }
        return Ok(());
    }

    match args.cmd.as_str() {
        "check" => {
            let bound = asm::assemble(&text, &opts).map_err(|e| e.to_string())?;
            println!(
                "ok: {} instructions, {} inputs, {} state stream(s)",
                bound.instrs.len(),
                bound.inputs.len(),
                bound.state.len()
            );
            Ok(())
        }
        "verify" => {
            let report = asm::verify(&text, &opts).map_err(|e| e.to_string())?;
            if args.json {
                let mut defs = serde_json::Map::new();
                for (name, iface) in &report.defs {
                    defs.insert(
                        name.clone(),
                        serde_json::json!({
                            "formals": iface.formals,
                            "returns": iface.returns,
                            "origin": iface.origin,
                        }),
                    );
                }
                println!(
                    "{}",
                    serde_json::json!({
                        "errors": report.errors,
                        "resolved": report.resolved,
                        "total": report.total,
                        "layouts": report.layouts,
                        "defs": defs,
                    })
                );
            } else {
                for e in &report.errors {
                    eprintln!("error: {e}");
                }
                println!(
                    "layouts resolved: {}/{} ({} error(s))",
                    report.resolved,
                    report.total,
                    report.errors.len()
                );
                for (name, iface) in &report.defs {
                    let f: Vec<String> = iface
                        .formals
                        .iter()
                        .map(|(n, l)| match l {
                            Some(l) => format!("{n}:{l}"),
                            None => n.clone(),
                        })
                        .collect();
                    let r: Vec<String> = iface
                        .returns
                        .iter()
                        .map(|(n, l)| match l {
                            Some(l) => format!("{n}:{l}"),
                            None => n.clone(),
                        })
                        .collect();
                    println!(
                        "DEF {name}({}) -> ({})  [{}]",
                        f.join(", "),
                        r.join(", "),
                        iface.origin
                    );
                }
            }
            if report.errors.is_empty() {
                Ok(())
            } else {
                Err(format!("{} layout error(s)", report.errors.len()))
            }
        }
        "emit-c" | "emit-rust" | "emit-step" => {
            let cmd = args.cmd.clone();
            let payload_path = args
                .payload
                .ok_or_else(|| format!("{cmd}: --payload is required\n\n{}", usage()))?;
            let outputs = args
                .outputs
                .ok_or_else(|| format!("{cmd}: --outputs is required\n\n{}", usage()))?;
            let mut payload = if args.shape_only {
                payload::read_payload_shapes(&payload_path)
            } else {
                payload::read_payload(&payload_path)
            }
            .map_err(|e| e.to_string())?;
            let added = maybe_optimize(
                &mut text,
                &opts,
                args.opt,
                &outputs,
                args.opt_report,
                if args.shape_only {
                    None
                } else {
                    Some(&mut payload)
                },
                args.precompose_bound,
            )?;
            if !added.is_empty() {
                let out = args.payload_out.as_ref().ok_or_else(|| {
                    format!(
                        "{cmd}: precompose folded {} weight(s) into new inputs ({}); \
                         pass --payload-out FILE to write the extended payload the artifact expects",
                        added.len(),
                        added.join(",")
                    )
                })?;
                write_payload(out, &payload)?;
            }
            let target = match args.cmd.as_str() {
                "emit-rust" => Target::Rust,
                "emit-step" => Target::RustStep,
                _ => Target::parse(&args.target).map_err(|e| e.to_string())?,
            };
            let opts = CompileOptions {
                target,
                outputs,
                asm: opts,
                use_fp16: args.fp16,
            };
            let art = codegen::compile_program(&text, &opts, payload).map_err(|e| e.to_string())?;
            if let Some(out) = args.out {
                std::fs::write(&out, &art.source)
                    .map_err(|e| format!("cannot write {}: {e}", out.display()))?;
            } else {
                print!("{}", art.source);
            }
            Ok(())
        }
        "build" => {
            let payload_path = args
                .payload
                .ok_or_else(|| format!("build: --payload is required\n\n{}", usage()))?;
            let outputs = args
                .outputs
                .ok_or_else(|| format!("build: --outputs is required\n\n{}", usage()))?;
            let mut payload = if args.shape_only {
                payload::read_payload_shapes(&payload_path)
            } else {
                payload::read_payload(&payload_path)
            }
            .map_err(|e| e.to_string())?;
            let added = maybe_optimize(
                &mut text,
                &opts,
                args.opt,
                &outputs,
                args.opt_report,
                if args.shape_only {
                    None
                } else {
                    Some(&mut payload)
                },
                args.precompose_bound,
            )?;
            // A fold adds a generated weight input; persist the extended
            // payload next to the artifact so the build is reproducible.
            let payload_sidecar = if added.is_empty() {
                None
            } else {
                let wd = args.workdir.clone().unwrap_or_else(|| PathBuf::from("."));
                let nm = args.name.clone().unwrap_or_else(|| "prog".to_string());
                let path = args
                    .payload_out
                    .clone()
                    .unwrap_or_else(|| wd.join(format!("{nm}.payload.json")));
                let json = payload::feeds_to_json(&payload, None).map_err(|e| e.to_string())?;
                Some((path, serde_json::to_string_pretty(&json).unwrap()))
            };
            let target = Target::parse(&args.target).map_err(|e| e.to_string())?;
            let asm_opts = opts.clone();
            let program = asm::parse(&text, &asm_opts).map_err(|e| e.to_string())?;
            let sample = payload.clone();
            let opts = CompileOptions {
                target,
                outputs,
                asm: opts,
                use_fp16: args.fp16,
            };
            let art = codegen::compile_program(&text, &opts, payload).map_err(|e| e.to_string())?;
            let workdir = args.workdir.unwrap_or_else(|| PathBuf::from("."));
            let name = args.name.unwrap_or_else(|| "prog".to_string());
            if args.descriptor_only && args.stage_out.is_none() {
                return Err("build: --descriptor-only needs --stage-out FILE".to_string());
            }
            let exe = if args.descriptor_only {
                None
            } else {
                Some(
                    codegen::build(&art.source, &workdir, &name, opts.target)
                        .map_err(|e| e.to_string())?,
                )
            };
            // Write the sidecar only after the build succeeds, so a failed
            // compile does not leave an orphan payload.
            if let Some((path, bytes)) = &payload_sidecar {
                write_atomic(path, None, bytes.as_bytes(), b"")?;
            }
            let mut shapes = serde_json::Map::new();
            for (src, san) in art.source_inputs.iter().zip(art.inputs.iter()) {
                if let Some(s) = art.streams.get(san) {
                    shapes.insert(src.clone(), serde_json::json!(s.shape));
                }
            }
            for (src, san) in art.source_outputs.iter().zip(art.outputs.iter()) {
                if let Some(s) = art.streams.get(san) {
                    shapes.insert(src.clone(), serde_json::json!(s.shape));
                }
            }
            let manifest = serde_json::json!({
                "target": opts.target.as_str(),
                "dtype": opts.target.dtype(),
                "inputs": art.source_inputs,
                "outputs": art.source_outputs,
                "shapes": shapes,
                "argv": art.n_argv,
                "warm_frame": art.warm_frame,
                "half_inputs": art.config.get("half_inputs"),
                "executable": exe.as_ref().and_then(|p| p.file_name())
                    .map(|x| x.to_string_lossy().into_owned())
                    .unwrap_or_default(),
                "payload": payload_sidecar.as_ref().map(|(p, _)| {
                    if let Ok(rel) = p.strip_prefix(&workdir) {
                        rel.display().to_string()
                    } else {
                        std::fs::canonicalize(p)
                            .unwrap_or_else(|_| p.clone())
                            .display()
                            .to_string()
                    }
                }),
                "serve": {
                    "input": art.config.get("serve_input"),
                    "output": art.config.get("serve_output"),
                    "inputs": art.config.get("serve_inputs"),
                    "outputs": art.config.get("serve_outputs"),
                    "shm": art.config.get("serve_shm")
                        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                        .unwrap_or(false),
                },
            });
            let mpath = workdir.join(format!("{name}.manifest.json"));
            std::fs::write(&mpath, serde_json::to_string_pretty(&manifest).unwrap())
                .map_err(|e| format!("cannot write {}: {e}", mpath.display()))?;
            if let Some(path) = &args.stage_out {
                let descriptor = jotnar::stage::build(&jotnar::stage::StageContext {
                    name: &name,
                    listing: &text,
                    target: opts.target,
                    artifact: &art,
                    program: &program,
                    sample: &sample,
                    compiler_version: env!("CARGO_PKG_VERSION"),
                    compiler_runtime: jotnar::protocol::RUNTIME_VERSION,
                })
                .map_err(|e| format!("stage descriptor: {e}"))?;
                if let Some(parent) = path.parent() {
                    std::fs::create_dir_all(parent)
                        .map_err(|e| format!("create {}: {e}", parent.display()))?;
                }
                std::fs::write(path, serde_json::to_string_pretty(&descriptor).unwrap())
                    .map_err(|e| format!("cannot write {}: {e}", path.display()))?;
                eprintln!("stage: {}", path.display());
            }
            if let Some(exe) = &exe {
                println!("{}", exe.display());
            }
            Ok(())
        }
        "repeat" => {
            let payload_path = args
                .payload
                .ok_or_else(|| format!("repeat: --payload is required\n\n{}", usage()))?;
            let seq = payload::read_sequence(&payload_path).map_err(|e| e.to_string())?;
            let grow = args.grow.unwrap_or_default();
            let (hist, last) =
                jotnar::runtime::repeat(&text, &opts, &seq, &grow).map_err(|e| e.to_string())?;
            let json = payload::feeds_to_json(&last, None).map_err(|e| e.to_string())?;
            let rendered = serde_json::to_string_pretty(&json).unwrap();
            if let Some(out) = args.out {
                std::fs::write(&out, rendered)
                    .map_err(|e| format!("cannot write {}: {e}", out.display()))?;
            } else {
                println!("{rendered}");
            }
            eprintln!("{} iterations", hist.len());
            Ok(())
        }
        "run" => {
            let payload_path = args
                .payload
                .ok_or_else(|| format!("run: --payload is required\n\n{}", usage()))?;
            let payload = payload::read_payload(&payload_path).map_err(|e| e.to_string())?;
            let exec = jotnar::runtime::ExecOptions::new(args.threads);
            let feeds = jotnar::runtime::run_text_with_options(&text, &opts, &payload, &exec)
                .map_err(|e| e.to_string())?;
            let json = payload::feeds_to_json(&feeds, args.outputs.as_deref())
                .map_err(|e| e.to_string())?;
            let rendered = serde_json::to_string_pretty(&json).unwrap();
            if let Some(out) = args.out {
                std::fs::write(&out, rendered)
                    .map_err(|e| format!("cannot write {}: {e}", out.display()))?;
            } else {
                println!("{rendered}");
            }
            Ok(())
        }
        other => Err(format!("unknown command '{other}'\n\n{}", usage())),
    }
}

/// Write the reduced listing and its provenance sidecar without leaving a
/// partial result behind if either path is bad.
fn write_atomic(
    out: &Path,
    provenance: Option<&Path>,
    out_bytes: &[u8],
    prov_bytes: &[u8],
) -> Result<(), String> {
    for p in std::iter::once(out).chain(provenance) {
        if let Some(parent) = p.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("cannot create {}: {e}", parent.display()))?;
            }
        }
    }
    let tmp_of = |p: &Path| {
        let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("out");
        p.with_file_name(format!(".{name}.{}.tmp", std::process::id()))
    };
    let out_tmp = tmp_of(out);
    std::fs::write(&out_tmp, out_bytes)
        .map_err(|e| format!("cannot write {}: {e}", out.display()))?;
    let prov_tmp = match provenance {
        Some(p) => {
            let t = tmp_of(p);
            if let Err(e) = std::fs::write(&t, prov_bytes) {
                let _ = std::fs::remove_file(&out_tmp);
                return Err(format!("cannot write {}: {e}", p.display()));
            }
            Some(t)
        }
        None => None,
    };
    // Rename the primary output first: if it is a directory (or otherwise
    // unwritable), fail before any sidecar is published. If the sidecar rename
    // then fails, roll the listing back so the command is all-or-nothing.
    if let Err(e) = std::fs::rename(&out_tmp, out) {
        let _ = std::fs::remove_file(&out_tmp);
        if let Some(t) = prov_tmp.as_ref() {
            let _ = std::fs::remove_file(t);
        }
        return Err(format!("cannot write {}: {e}", out.display()));
    }
    if let (Some(p), Some(t)) = (provenance, prov_tmp.as_ref()) {
        if let Err(e) = std::fs::rename(t, p) {
            let _ = std::fs::remove_file(out);
            let _ = std::fs::remove_file(t);
            return Err(format!("cannot write {}: {e}", p.display()));
        }
    }
    Ok(())
}

/// Streams the listing produces that nothing consumes: the default outputs for
/// `jotnar opt` when `--outputs` is omitted.
fn default_outputs(text: &str, opts: &AsmOptions) -> Result<Vec<String>, String> {
    let program = asm::assemble(text, opts).map_err(|e| e.to_string())?;
    let mut out: Vec<String> = Vec::new();
    for ins in &program.instrs {
        for o in &ins.outs {
            if o.starts_with("__") || out.contains(o) {
                continue;
            }
            let used = program
                .instrs
                .iter()
                .any(|j| j.args.iter().any(|a| a == o));
            if !used {
                out.push(o.clone());
            }
        }
    }
    Ok(out)
}

/// Write an extended payload (for a precompose fold) as pretty JSON.
fn write_payload(path: &Path, feeds: &jotnar::payload::Feeds) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("cannot create {}: {e}", parent.display()))?;
        }
    }
    let json = payload::feeds_to_json(feeds, None).map_err(|e| e.to_string())?;
    std::fs::write(path, serde_json::to_string_pretty(&json).unwrap())
        .map_err(|e| format!("cannot write {}: {e}", path.display()))
}
