use std::collections::BTreeMap;
use std::env;
use std::path::PathBuf;
use std::process::ExitCode;

use jotnar_t2z::{read_npy_f32, write_t2_planes, Container, Error};

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("jotnar-t2z: {e}");
            ExitCode::from(1)
        }
    }
}

fn run() -> Result<(), Error> {
    let args: Vec<String> = env::args().skip(1).collect();
    let Some(cmd) = args.first().map(String::as_str) else {
        usage();
        return Ok(());
    };
    match cmd {
        "info" => cmd_info(&args[1..]),
        "extract" => cmd_extract(&args[1..]),
        "extract-graphs" => cmd_extract_graphs(&args[1..]),
        "verify" => cmd_verify(&args[1..]),
        "encode-x" => cmd_encode_x(&args[1..]),
        "-h" | "--help" | "help" => {
            usage();
            Ok(())
        }
        other => {
            eprintln!("jotnar-t2z: unknown command {other:?}");
            usage();
            Ok(())
        }
    }
}

fn usage() {
    eprintln!(
        "\
usage:
  jotnar-t2z info <container>
  jotnar-t2z extract <container> --dir layer0 --out <dir> [--verify]
  jotnar-t2z extract <container> --layer 0 --out <dir> [--verify]
  jotnar-t2z extract-graphs <container> --out <dir>
  jotnar-t2z verify <container> [--dir layer0]
  jotnar-t2z encode-x --npy <X.npy> --out <dir> [--m-bits 30] [--name X]

The container is decoded losslessly. `extract` writes the same plane layout the
compiled Jotnar listings read: NAME.s.bin (packed sign), NAME.e.bin (u16),
NAME.m.bin (i32), NAME.z.bin (packed zero flag)."
    );
}

fn cmd_info(args: &[String]) -> Result<(), Error> {
    let container = arg_value(args, 0, "container")?;
    let c = Container::open(&container)?;
    let h = c.header();
    let params: usize = h.tensors.iter().map(|t| t.n).sum();
    let mut dirs: BTreeMap<&str, (usize, usize)> = BTreeMap::new();
    for t in &h.tensors {
        let e = dirs.entry(t.dir.as_str()).or_insert((0, 0));
        e.0 += 1;
        e.1 += t.n;
    }
    println!("{}", container);
    println!(
        "  format={} codec={} tensors={} params={} data={} graphs={}",
        h.format,
        h.codec,
        h.tensors.len(),
        params,
        h.data_len,
        h.graphs.len()
    );
    for g in &h.graphs {
        println!("  graph {:<24} len={:>10}", g.name, g.len);
    }
    println!("  dirs={}", dirs.len());
    for (dir, (tensors, n)) in dirs {
        println!("    {dir:<12} tensors={tensors:<4} params={n}");
    }
    Ok(())
}

fn cmd_extract(args: &[String]) -> Result<(), Error> {
    let container = arg_value(args, 0, "container")?;
    let out = PathBuf::from(flag_value(args, "--out").unwrap_or_else(|| ".".into()));
    let dir = if let Some(dir) = flag_value(args, "--dir") {
        dir
    } else if let Some(layer) = flag_value(args, "--layer") {
        format!("layer{layer}")
    } else {
        return Err(Error::Bad("extract needs --dir or --layer".into()));
    };
    let verify = args.iter().any(|a| a == "--verify");
    let c = Container::open(&container)?;
    let report = if verify {
        c.extract_dir_verified(&dir, &out)?
    } else {
        c.extract_dir(&dir, &out)?
    };
    println!(
        "{}: {} tensors, {} params, {} bytes -> {}",
        report.dir,
        report.tensors,
        report.params,
        report.bytes,
        out.display()
    );
    Ok(())
}

fn cmd_extract_graphs(args: &[String]) -> Result<(), Error> {
    let container = arg_value(args, 0, "container")?;
    let out = PathBuf::from(flag_value(args, "--out").unwrap_or_else(|| ".".into()));
    let c = Container::open(&container)?;
    let n = c.extract_graphs(&out)?;
    println!("{n} graphs -> {}", out.display());
    Ok(())
}

fn cmd_verify(args: &[String]) -> Result<(), Error> {
    let container = arg_value(args, 0, "container")?;
    let dir = flag_value(args, "--dir");
    let c = Container::open(&container)?;
    if !c.verify_footer()? {
        return Err(Error::Bad("container footer sha256 mismatch".into()));
    }
    let mut count = 0usize;
    let mut params = 0usize;
    for t in c.tensors() {
        if let Some(dir) = &dir {
            if &t.dir != dir {
                continue;
            }
        }
        c.verify_tensor(t)?;
        count += 1;
        params += t.n;
    }
    println!("OK {container}: {count} tensors, {params} params");
    Ok(())
}

fn cmd_encode_x(args: &[String]) -> Result<(), Error> {
    let npy = flag_value(args, "--npy").ok_or_else(|| Error::Bad("encode-x needs --npy".into()))?;
    let out = PathBuf::from(flag_value(args, "--out").unwrap_or_else(|| ".".into()));
    let name = flag_value(args, "--name").unwrap_or_else(|| "X".into());
    let m_bits: i64 = flag_value(args, "--m-bits")
        .unwrap_or_else(|| "30".into())
        .parse()
        .map_err(|_| Error::Bad("--m-bits must be an integer".into()))?;
    let values = read_npy_f32(&npy)?;
    let values: Vec<f64> = values.into_iter().map(f64::from).collect();
    let bytes = write_t2_planes(&out, &name, &values, m_bits)?;
    println!(
        "{}: {} values encoded at m_bits={} -> {} ({} bytes)",
        npy,
        values.len(),
        m_bits,
        out.display(),
        bytes
    );
    Ok(())
}

fn arg_value(args: &[String], index: usize, name: &str) -> Result<String, Error> {
    args.get(index)
        .filter(|a| !a.starts_with("--"))
        .cloned()
        .ok_or_else(|| Error::Bad(format!("missing {name}")))
}

fn flag_value(args: &[String], flag: &str) -> Option<String> {
    args.iter()
        .position(|a| a == flag)
        .and_then(|i| args.get(i + 1))
        .cloned()
}
