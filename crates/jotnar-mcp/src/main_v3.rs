//! `jotnar-mcp-v3` — the v3 surface preview.
//!
//! The engine is the v2 binary; this wrapper only selects the surface and
//! re-execs it with the same stdio, so an MCP client sees one process.
//! Set `JOTNAR_SURFACE=v3` directly to get the same mode from `jotnar-mcp-v2`.

use std::os::unix::process::CommandExt;

fn main() {
    let exe = std::env::current_exe().expect("current_exe");
    let dir = exe.parent().expect("binary has a parent");
    let v2 = dir.join("jotnar-mcp-v2");
    let err = std::process::Command::new(&v2)
        .args(std::env::args().skip(1))
        .env("JOTNAR_SURFACE", "v3")
        .exec();
    eprintln!(
        "jotnar-mcp-v3: cannot exec {}: {err}",
        v2.display()
    );
    std::process::exit(1);
}
