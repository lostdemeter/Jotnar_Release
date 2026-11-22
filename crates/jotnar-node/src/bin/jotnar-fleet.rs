//! `jotnar-fleet` — read-only status and audit for a shared fleet directory.
//!
//! The fleet directory is the only shared object the controllers, coordinator,
//! and model server agree on. This tool makes it legible before and after a
//! schema change. It never plans, admits, or renews: `audit --reap` is the one
//! explicit mutation and removes only expired artifacts.

use std::path::PathBuf;
use std::process::ExitCode;

use serde_json::Value as Json;

use jotnar_node_tools::fleet::{audit_with, status_json_with, AuditReport, Capacities};

fn usage() -> &'static str {
    "jotnar-fleet — inspect a shared fleet directory\n\
     \n\
     usage:\n\
       jotnar-fleet status --fleet-dir DIR [--capacity N] [--capacity TARGET=N] [--json]\n\
       jotnar-fleet audit  --fleet-dir DIR [--capacity N] [--capacity TARGET=N] [--json] [--reap]\n\
     \n\
     status prints live leases, in-flight batch admissions, and waiters per\n\
     target with the declared capacity. audit checks schema, expiry, ids,\n\
     owners, timestamps, and capacity math; it exits 1 on an anomaly. --reap\n\
     explicitly removes expired leases/admissions/waiters (never malformed or\n\
     duplicate files). capacity defaults to 1 and is the controller's\n\
     declaration; it is not stored in the shared directory. Use\n\
     --capacity host:NAME=4 for a controller host pool.\n"
}

struct Args {
    command: String,
    fleet_dir: Option<PathBuf>,
    capacities: Capacities,
    json: bool,
    reap: bool,
}

fn parse_args() -> Result<Option<Args>, String> {
    let mut command = None;
    let mut fleet_dir = None;
    let mut capacities = Capacities::uniform(1);
    let mut json = false;
    let mut reap = false;
    let mut args = std::env::args().skip(1);

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-h" | "--help" => return Ok(None),
            "--fleet-dir" => {
                fleet_dir = Some(PathBuf::from(
                    args.next().ok_or("--fleet-dir needs a directory")?,
                ));
            }
            "--capacity" => {
                let value = args.next().ok_or("--capacity needs a number")?;
                if let Some((target, number)) = value.split_once('=') {
                    let capacity = number
                        .parse()
                        .map_err(|_| "--capacity TARGET=N needs an integer N")?;
                    capacities = capacities.with_target(target, capacity);
                } else {
                    capacities.default =
                        value.parse().map_err(|_| "--capacity must be an integer")?;
                }
            }
            "--json" => json = true,
            "--reap" => reap = true,
            other if other.starts_with('-') => {
                return Err(format!("unknown option {other:?}\n\n{}", usage()));
            }
            other => {
                if command.is_some() {
                    return Err(format!("unexpected argument {other:?}\n\n{}", usage()));
                }
                command = Some(other.to_string());
            }
        }
    }

    let command = command.ok_or_else(|| format!("need a command\n\n{}", usage()))?;
    if !matches!(command.as_str(), "status" | "audit") {
        return Err(format!("unknown command {command:?}\n\n{}", usage()));
    }
    let fleet_dir = Some(fleet_dir.ok_or("need --fleet-dir DIR")?);
    Ok(Some(Args {
        command,
        fleet_dir,
        capacities,
        json,
        reap,
    }))
}

fn print_status(value: &Json) {
    println!(
        "fleet {}  capacity {}  verdict {}",
        value["dir"].as_str().unwrap_or("?"),
        value["capacity"].as_u64().unwrap_or(0),
        value["verdict"].as_str().unwrap_or("?")
    );
    let targets = value["targets"].as_array().cloned().unwrap_or_default();
    if targets.is_empty() {
        println!("  (no live leases, admissions, or waiters)");
    }
    for target in targets {
        println!(
            "  {:<6} {:<10} leases {:<2} admissions {:<2} waiters {:<2} available {}",
            target["target"].as_str().unwrap_or("?"),
            target["verdict"].as_str().unwrap_or("?"),
            target["leases"].as_array().map(Vec::len).unwrap_or(0),
            target["admissions"].as_array().map(Vec::len).unwrap_or(0),
            target["waiters"].as_array().map(Vec::len).unwrap_or(0),
            target["available"].as_u64().unwrap_or(0),
        );
    }
    let totals = &value["totals"];
    println!(
        "  totals: {} lease(s), {} admission(s), {} waiter(s), {} expired, {} invalid",
        totals["leases"].as_u64().unwrap_or(0),
        totals["admissions"].as_u64().unwrap_or(0),
        totals["waiters"].as_u64().unwrap_or(0),
        totals["expired"].as_u64().unwrap_or(0),
        totals["invalid"].as_u64().unwrap_or(0),
    );
    if let Some(errors) = value["errors"].as_array() {
        for error in errors {
            println!(
                "  {}: {}",
                error["kind"].as_str().unwrap_or("error"),
                error["detail"].as_str().unwrap_or("")
            );
        }
    }
}

fn print_audit(report: &AuditReport) {
    for anomaly in &report.anomalies {
        println!(
            "  {:<20} {}{}",
            anomaly.kind,
            anomaly
                .path
                .as_deref()
                .map(|path| format!("{path}: "))
                .unwrap_or_default(),
            anomaly.detail
        );
    }
    if report.ok {
        println!(
            "audit: clean  ({}, capacity {})",
            report.json["dir"].as_str().unwrap_or("?"),
            report.capacity
        );
    } else {
        println!(
            "audit: {} anomaly(s)  ({}, capacity {})",
            report.anomalies.len(),
            report.json["dir"].as_str().unwrap_or("?"),
            report.capacity
        );
    }
    if !report.reaped.is_empty() {
        println!("reaped {} expired file(s)", report.reaped.len());
    }
}

fn main() -> ExitCode {
    let args = match parse_args() {
        Ok(Some(args)) => args,
        Ok(None) => {
            print!("{}", usage());
            return ExitCode::SUCCESS;
        }
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::from(2);
        }
    };
    let Some(dir) = args.fleet_dir.as_deref() else {
        return ExitCode::from(2);
    };

    match args.command.as_str() {
        "status" => match status_json_with(dir, &args.capacities) {
            Ok(value) => {
                if args.json {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&value).unwrap_or_else(|_| "{}".to_string())
                    );
                } else {
                    print_status(&value);
                }
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("status {}: {e}", dir.display());
                ExitCode::from(2)
            }
        },
        "audit" => match audit_with(dir, &args.capacities, args.reap) {
            Ok(report) => {
                if args.json {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&report.json)
                            .unwrap_or_else(|_| "{}".to_string())
                    );
                } else {
                    print_audit(&report);
                }
                if report.ok {
                    ExitCode::SUCCESS
                } else {
                    ExitCode::from(1)
                }
            }
            Err(e) => {
                eprintln!("audit {}: {e}", dir.display());
                ExitCode::from(2)
            }
        },
        _ => ExitCode::from(2),
    }
}
