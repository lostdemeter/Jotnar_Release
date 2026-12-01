//! Emit a standalone training program for a float listing.
use std::path::PathBuf;

use jotnar::asm::AsmOptions;
use jotnar::codegen::{train, CompileOptions, Target};
use jotnar::payload;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let listing = a.get(1).expect("listing");
    let payload_path = a.get(2).expect("payload");
    let out = a.get(3).expect("out.rs");
    let text = std::fs::read_to_string(listing).expect("read");
    let feeds =
        payload::read_payload_shapes(std::path::Path::new(payload_path)).expect("payload shapes");
    let opts = CompileOptions {
        target: Target::Rust,
        outputs: vec!["L".into()],
        asm: AsmOptions::new(PathBuf::from(".")),
        use_fp16: false,
    };
    let src = train::emit_train(&text, &opts, feeds).expect("emit-train");
    std::fs::write(out, src).expect("write");
    println!("wrote {out}");
}
