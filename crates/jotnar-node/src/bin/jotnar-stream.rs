//! Streaming controller CLI.
//!
//! Reads a `jotnar.stream/1` descriptor, runs the frame loop against the GPU
//! executors, and writes a per-frame receipt and summary. The wall is the first
//! customer; DOOM will use the same controller once its source/sink adapters
//! are wired.

use std::path::PathBuf;
use std::process::{Command, ExitCode};

use jotnar_node_tools::fleet::{JobClass, Reservation};
use jotnar_node_tools::stream::{run_stream, GpuEndpoint, StreamDescriptor, StreamRunConfig};

fn usage() -> &'static str {
    "jotnar-stream — typed streaming controller above the executors\n\
     \n\
     usage:\n\
       jotnar-stream --descriptor FILE --cuda ADDR --hip ADDR [--token T]\n\
                     [--frames N] [--warmup-frames N] [--fleet-dir DIR] [--lease-ms N]\n\
                     [--fleet-reservation shared|exclusive]\n\
                     [--fleet-job-class interactive|serving|batch]\n\
                     [--fleet-host-cpu-slots N] [--fleet-host-capacity N]\n\
                     [--reference DIR] [--clip DIR] [--out DIR] [--receipt DIR]\n\
                     [--record-source DIR] [--all-cuda] [--viewer] [--timeout-ms N]\n\
                     [--request-timeout-ms N] [--quarantine-frames N] [--warm-fallbacks]\n\
     \n\
     The descriptor declares the stream clock, source, tiled GPU stage, sink,\n\
     and receipt policy. `--clip` overrides a frames source; `--out` overrides\n\
     a frames sink. `--reference` compares each composited frame to\n\
     frame_%06d.rgb in that directory. `--viewer` starts jotnar-doom-view for a\n\
     tcp sink."
}

struct Args {
    descriptor: PathBuf,
    cuda: Option<String>,
    hip: Option<String>,
    token: Option<String>,
    frames: Option<u64>,
    warmup_frames: u64,
    fleet_dir: Option<PathBuf>,
    lease_ms: u64,
    fleet_reservation: String,
    fleet_job_class: String,
    fleet_host_cpu_slots: u32,
    fleet_host_capacity: u32,
    reference: Option<PathBuf>,
    clip: Option<PathBuf>,
    out: Option<PathBuf>,
    receipt: Option<PathBuf>,
    record_source: Option<PathBuf>,
    all_cuda: bool,
    viewer: bool,
    timeout_ms: u64,
    request_timeout_ms: u64,
    quarantine_frames: u64,
    warm_fallbacks: bool,
}

fn parse() -> Result<Args, String> {
    let raw: Vec<String> = std::env::args().skip(1).collect();
    let mut it = raw.into_iter();
    let mut descriptor = None;
    let mut cuda = None;
    let mut hip = None;
    let mut token = None;
    let mut frames = None;
    let mut warmup_frames = 0u64;
    let mut fleet_dir = None;
    let mut lease_ms = 3_000u64;
    let mut fleet_reservation = "shared".to_string();
    let mut fleet_job_class = "interactive".to_string();
    let mut fleet_host_cpu_slots = 1u32;
    let mut fleet_host_capacity = 4u32;
    let mut reference = None;
    let mut clip = None;
    let mut out = None;
    let mut receipt = None;
    let mut record_source = None;
    let mut all_cuda = false;
    let mut viewer = false;
    let mut timeout_ms = 10_000u64;
    let mut request_timeout_ms = 1_000u64;
    let mut quarantine_frames = 4u64;
    let mut warm_fallbacks = false;
    while let Some(arg) = it.next() {
        let mut value = |flag: &str| it.next().ok_or_else(|| format!("{flag} needs a value"));
        match arg.as_str() {
            "--descriptor" => descriptor = Some(PathBuf::from(value("--descriptor")?)),
            "--cuda" => cuda = Some(value("--cuda")?),
            "--hip" => hip = Some(value("--hip")?),
            "--token" => token = Some(value("--token")?),
            "--frames" => {
                frames = Some(
                    value("--frames")?
                        .parse()
                        .map_err(|_| "--frames must be an integer")?,
                )
            }
            "--warmup-frames" => {
                warmup_frames = value("--warmup-frames")?
                    .parse()
                    .map_err(|_| "--warmup-frames must be an integer")?
            }
            "--fleet-dir" => fleet_dir = Some(PathBuf::from(value("--fleet-dir")?)),
            "--fleet-reservation" => {
                let value = value("--fleet-reservation")?;
                if Reservation::parse(&value).is_none() {
                    return Err("--fleet-reservation must be shared or exclusive".to_string());
                }
                fleet_reservation = value;
            }
            "--fleet-job-class" => {
                let value = value("--fleet-job-class")?;
                if JobClass::parse(&value).is_none() {
                    return Err(
                        "--fleet-job-class must be interactive, serving, or batch".to_string()
                    );
                }
                fleet_job_class = value;
            }
            "--fleet-host-cpu-slots" => {
                fleet_host_cpu_slots = value("--fleet-host-cpu-slots")?
                    .parse()
                    .map_err(|_| "--fleet-host-cpu-slots must be an integer")?;
            }
            "--fleet-host-capacity" => {
                fleet_host_capacity = value("--fleet-host-capacity")?
                    .parse()
                    .map_err(|_| "--fleet-host-capacity must be an integer")?;
            }
            "--lease-ms" => {
                lease_ms = value("--lease-ms")?
                    .parse()
                    .map_err(|_| "--lease-ms must be an integer")?
            }
            "--reference" => reference = Some(PathBuf::from(value("--reference")?)),
            "--clip" => clip = Some(PathBuf::from(value("--clip")?)),
            "--out" => out = Some(PathBuf::from(value("--out")?)),
            "--receipt" => receipt = Some(PathBuf::from(value("--receipt")?)),
            "--record-source" => record_source = Some(PathBuf::from(value("--record-source")?)),
            "--all-cuda" => all_cuda = true,
            "--viewer" => viewer = true,
            "--timeout-ms" => {
                timeout_ms = value("--timeout-ms")?
                    .parse()
                    .map_err(|_| "--timeout-ms must be an integer")?
            }
            "--request-timeout-ms" => {
                request_timeout_ms = value("--request-timeout-ms")?
                    .parse()
                    .map_err(|_| "--request-timeout-ms must be an integer")?
            }
            "--quarantine-frames" => {
                quarantine_frames = value("--quarantine-frames")?
                    .parse()
                    .map_err(|_| "--quarantine-frames must be an integer")?
            }
            "--warm-fallbacks" => warm_fallbacks = true,
            "-h" | "--help" => return Err(usage().to_string()),
            other => return Err(format!("unknown argument {other:?}\n\n{}", usage())),
        }
    }
    Ok(Args {
        descriptor: descriptor.ok_or("need --descriptor FILE")?,
        cuda,
        hip,
        token,
        frames,
        warmup_frames,
        fleet_dir,
        lease_ms: lease_ms.max(1),
        fleet_reservation,
        fleet_job_class,
        fleet_host_cpu_slots,
        fleet_host_capacity,
        reference,
        clip,
        out,
        receipt,
        record_source,
        all_cuda,
        viewer,
        timeout_ms: timeout_ms.max(1),
        request_timeout_ms: request_timeout_ms.max(1),
        quarantine_frames,
        warm_fallbacks,
    })
}

fn real_main() -> Result<(), String> {
    let args = parse()?;
    let (mut descriptor, sha) = StreamDescriptor::load(&args.descriptor)?;
    if let Some(clip) = args.clip {
        if descriptor.source.kind != "frames" {
            return Err("--clip only applies to a frames source".to_string());
        }
        descriptor.source.dir = Some(clip);
    }
    if let Some(out) = args.out {
        if descriptor.sink.kind != "frames" {
            return Err("--out only applies to a frames sink".to_string());
        }
        descriptor.sink.dir = Some(out);
    }
    if let Some(receipt) = args.receipt {
        descriptor
            .receipt
            .get_or_insert_with(|| jotnar_node_tools::stream::ReceiptSpec {
                kind: "every-frame".to_string(),
                dir: None,
            })
            .dir = Some(receipt);
    }
    if descriptor.stage.targets.is_empty() {
        return Err("stream stage has no targets".to_string());
    }
    let mut endpoints = Vec::new();
    for target in &descriptor.stage.targets {
        match target.as_str() {
            "cuda" => {
                let addr = args
                    .cuda
                    .clone()
                    .ok_or("stream targets cuda but --cuda ADDR is missing")?;
                endpoints.push(GpuEndpoint::new("cuda", &addr, args.token.clone()));
            }
            "hip" => {
                let addr = args
                    .hip
                    .clone()
                    .ok_or("stream targets hip but --hip ADDR is missing")?;
                endpoints.push(GpuEndpoint::new("hip", &addr, args.token.clone()));
            }
            other => return Err(format!("unknown GPU target {other:?}")),
        }
    }
    if endpoints.is_empty() {
        return Err("stream needs at least one GPU endpoint".to_string());
    }
    let cfg = StreamRunConfig {
        frame_limit: args.frames,
        warmup_frames: args.warmup_frames,
        all_first_target: args.all_cuda,
        reference_dir: args.reference,
        fleet_dir: args.fleet_dir,
        lease_ms: args.lease_ms,
        fleet_reservation: Reservation::parse(&args.fleet_reservation)
            .unwrap_or(Reservation::Shared),
        fleet_job_class: JobClass::parse(&args.fleet_job_class).unwrap_or(JobClass::Interactive),
        fleet_host_cpu_slots: args.fleet_host_cpu_slots,
        fleet_host_capacity: args.fleet_host_capacity.max(1),
        timeout_ms: args.timeout_ms,
        request_timeout_ms: args.request_timeout_ms,
        quarantine_frames: args.quarantine_frames,
        warm_fallbacks: args.warm_fallbacks,
        record_source: args.record_source,
    };
    let mut viewer = None;
    if descriptor.sink.kind == "tcp" {
        let addr = descriptor
            .sink
            .listen
            .as_deref()
            .ok_or("tcp sink needs listen")?;
        if args.viewer {
            let local = PathBuf::from("target/release/jotnar-doom-view");
            let program = if local.exists() {
                local
            } else {
                PathBuf::from("jotnar-doom-view")
            };
            eprintln!("viewer: starting {} --addr {addr}", program.display());
            viewer = Some(
                Command::new(program)
                    .args(["--addr", addr])
                    .spawn()
                    .map_err(|e| format!("start viewer: {e}"))?,
            );
        } else {
            eprintln!("viewer: run `jotnar-doom-view --addr {addr}` in another terminal");
        }
    } else if args.viewer {
        return Err("--viewer needs a tcp sink".to_string());
    }
    let result = run_stream(&descriptor, &sha, &endpoints, &cfg);
    if let Some(mut child) = viewer {
        let _ = child.kill();
        let _ = child.wait();
    }
    let summary = result?;
    println!(
        "{}",
        serde_json::to_string_pretty(&summary).map_err(|e| e.to_string())?
    );
    Ok(())
}

fn main() -> ExitCode {
    match real_main() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}
