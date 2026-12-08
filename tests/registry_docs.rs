//! The registry is the authority; the docs must not drift from it.
//!
//! This is a small guard against the exact failure mode that adding an opcode
//! invites: a new mnemonic in `src/ops/mod.rs` with a stale manual count.

use std::collections::BTreeSet;

use jotnar::ops::registry;

fn read(path: &str) -> String {
    std::fs::read_to_string(format!("{}/{path}", env!("CARGO_MANIFEST_DIR")))
        .unwrap_or_else(|e| panic!("read {path}: {e}"))
}

#[test]
fn registry_and_manual_register_agree() {
    let names: BTreeSet<&str> = registry().names().into_iter().collect();
    let tsv = read("manual/data/ops.tsv");
    let manual: BTreeSet<String> = tsv
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| line.split('\t').next().unwrap_or_default().to_string())
        .collect();

    assert_eq!(
        names.len(),
        manual.len(),
        "registry vs manual register size"
    );
    for name in &names {
        assert!(
            manual.contains(*name),
            "{name} is in the Rust registry but missing from manual/data/ops.tsv"
        );
    }
    for name in &manual {
        assert!(
            names.contains(name.as_str()),
            "{name} is in manual/data/ops.tsv but not in the Rust registry"
        );
    }
}

#[test]
fn mnemonic_count_is_documented() {
    let count = registry().len();
    // The registry is the authority: do not pin a literal here. A new opcode
    // must appear in the manual register and in these counts, which is what
    // this test checks.
    let readme = read("README.md");
    assert!(
        readme.contains(&format!("{count} mnemonics")),
        "README must state the registry count ({count})"
    );
    let register = read("manual/content/12-register.md");
    assert!(
        register.contains(&format!("ALL {count} MNEMONICS")),
        "manual register kicker must state the registry count ({count})"
    );
    let manual_readme = read("manual/README.md");
    assert!(
        manual_readme.contains(&format!("all {count} mnemonics")),
        "manual README must state the registry count ({count})"
    );
    assert!(
        manual_readme.contains(&format!("{count}-mnemonic register")),
        "manual README register line must state the registry count ({count})"
    );
    let press = read("manual/press/src/main.rs");
    assert!(
        press.contains("THE {mnemonic_count}-MNEMONIC REGISTER"),
        "press cover must derive the register count from manual/data/ops.tsv"
    );
    assert!(
        !press.contains("86-MNEMONIC") && !press.contains("86-mnemonic"),
        "press must not hardcode the old 86-mnemonic count"
    );
    let usage = read("docs/USAGE.md");
    assert!(
        usage.contains(&format!("all {count} mnemonics")),
        "docs/USAGE.md must state the registry count ({count})"
    );
    let glossary = read("manual/content/20-glossary.md");
    assert!(
        glossary.contains(&format!("{count} mnemonics")),
        "manual glossary must state the registry count ({count})"
    );
    let porting = read("docs/PORTING.md");
    assert!(
        porting.contains(&format!("all {count} mnemonics")),
        "docs/PORTING.md must state the registry count ({count})"
    );
    assert!(
        porting.contains(&format!("all {count} op semantics")),
        "docs/PORTING.md must state the runtime-parity count ({count})"
    );
    let backlog = read("docs/PORT_BACKLOG.md");
    assert!(
        backlog.contains(&format!("registry extends to {count}")),
        "docs/PORT_BACKLOG.md must state the registry count ({count})"
    );
    let register_body = read("manual/content/12-register.md");
    assert!(
        register_body.contains(&format!("registry’s {count} entries")),
        "manual register body must state the registry count ({count})"
    );
    let toolchain = read("manual/content/15-toolchain.md");
    assert!(
        toolchain.contains(&format!("all {count} names")),
        "manual toolchain chapter must state the registry count ({count})"
    );
    let book = read("manual/book.toml");
    assert!(
        book.contains("One hundred and thirty-three mnemonics, six families"),
        "manual book deck must state 126 mnemonics and six families"
    );
    let mcp_readme = read("crates/jotnar-mcp/README.md");
    assert!(
        mcp_readme.contains(&format!("today that is {count} mnemonics")),
        "MCP README must state the registry count ({count})"
    );
    let manifesto = read("manual/content/02-manifesto.md");
    assert!(
        manifesto.contains(&format!("There are {count} mnemonics")),
        "manifesto must state the registry count ({count})"
    );
    let image_pipeline = read("manual/content/17-image-pipeline.md");
    assert!(
        image_pipeline.contains(&format!("full {count}-mnemonic register")),
        "image-pipeline chapter must state the registry count ({count})"
    );
    let press_chapter = read("manual/content/19-press.md");
    assert!(
        press_chapter.contains(&format!("{count}-mnemonic register")),
        "press chapter must state the registry count ({count})"
    );
    let rocm = read("docs/ROCM_FEASIBILITY.md");
    assert!(
        rocm.contains(&format!("full {count}-mnemonic language")),
        "ROCM feasibility doc must state the registry count ({count})"
    );
    let vulkan = read("docs/VULKAN_FEASIBILITY.md");
    assert!(
        vulkan.contains(&format!("all {count} mnemonics")),
        "Vulkan feasibility doc must state the registry count ({count})"
    );
    assert!(
        press.contains("\"train\""),
        "press must render the train family; a hardcoded family list will drop the training ops"
    );
    let html = read("manual/out/manual.html");
    let rows = html.matches("class=\"op-name\"").count();
    assert_eq!(
        rows, count,
        "generated manual register must render every mnemonic (regenerate the press)"
    );
    assert!(
        !html.contains("One hundred and one"),
        "generated manual must not carry the old 101-mnemonic deck"
    );
    assert!(
        !html.contains("106 entries") && !html.contains("106 names"),
        "generated manual must not carry a stale 106 count"
    );

    // The PDF is a generated artifact too. 3c1441e regenerated only the HTML
    // and left the PDF byte-identical to the 124-op base; the HTML row count
    // could not see it. Gate the PDF text as well.
    let pdf_path = format!(
        "{}/manual/out/jotnar-field-manual.pdf",
        env!("CARGO_MANIFEST_DIR")
    );
    let out = std::process::Command::new("pdftotext")
        .arg(&pdf_path)
        .arg("-")
        .output()
        .expect("run pdftotext (poppler is part of the manual toolchain)");
    assert!(out.status.success(), "pdftotext failed on {pdf_path}");
    let pdf = String::from_utf8_lossy(&out.stdout);
    assert!(
        pdf.contains(&format!("THE {count}-MNEMONIC REGISTER")),
        "PDF cover must state the registry count ({count})"
    );
    assert!(
        pdf.contains("T2CONST") && pdf.contains("T2IDX"),
        "PDF register must render the T2 seam ops (regenerate the manual)"
    );
    let info = std::process::Command::new("pdfinfo")
        .arg(&pdf_path)
        .output()
        .expect("run pdfinfo (poppler is part of the manual toolchain)");
    assert!(info.status.success(), "pdfinfo failed on {pdf_path}");
    let info = String::from_utf8_lossy(&info.stdout);
    let pages = info
        .lines()
        .find(|l| l.starts_with("Pages:"))
        .and_then(|l| l.split_whitespace().last())
        .unwrap_or("");
    assert_eq!(pages, "105", "PDF page count must match the documented 105");
    assert!(
        readme.contains("105 pages"),
        "README page count must match the generated PDF"
    );
    assert!(
        manual_readme.contains("105 pages"),
        "manual README page count must match the generated PDF"
    );
}
