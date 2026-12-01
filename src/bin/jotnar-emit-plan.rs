//! Emit the indexed-stream trainer (compact, fast to build).
//!
//! Default: table-driven runtime with the plan/hash/val/checkpoint runner.
//! `--linear` emits the previous straight-line form (the regression oracle).
use jotnar::asm::AsmOptions;
use jotnar::codegen::{train_plan, CompileOptions, Target};
use jotnar::payload;
use std::path::PathBuf;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let listing = a.get(1).expect("listing");
    let payload = a.get(2).expect("payload");
    let out = a.get(3).expect("out.rs");
    let linear = a.iter().any(|x| x == "--linear");
    let text = std::fs::read_to_string(listing).expect("read");
    let feeds = payload::read_payload_shapes(std::path::Path::new(payload)).expect("shapes");
    let opts = CompileOptions {
        target: Target::Rust,
        outputs: vec!["L".into()],
        asm: AsmOptions::new(PathBuf::from(".")),
        use_fp16: false,
    };
    let src = if linear {
        train_plan::emit_plan_linear(&text, &opts, feeds).expect("emit-plan --linear")
    } else {
        train_plan::emit_plan(&text, &opts, feeds).expect("emit-plan")
    };
    std::fs::write(out, src).expect("write");
    println!("wrote {out}");
}
