//! Machine-local proof that a layer decoded from T2Z1 is byte-identical to the
//! materialized source cache. Run explicitly:
//!
//! ```sh
//! JOTNAR_T2Z=/home/balrog/models/t2z/qwen2-7b.l2.t2z \
//! JOTNAR_T2Z_CACHE=/tmp/opencode/qwen_cache \
//! cargo test -p jotnar-t2z --test layer0 -- --ignored --nocapture
//! ```

use std::env;
use std::fs;
use std::path::PathBuf;

use jotnar_t2z::Container;

#[test]
#[ignore = "requires the 9.4 GB Qwen2-7B T2Z1 container and a materialized cache"]
fn layer0_matches_source_cache() {
    let packed = env::var("JOTNAR_T2Z")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("/home/balrog/models/t2z/qwen2-7b.l2.t2z"));
    let cache = env::var("JOTNAR_T2Z_CACHE")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("/tmp/opencode/qwen_cache"));
    if !packed.exists() || !cache.exists() {
        eprintln!(
            "skip: {} or {} is absent",
            packed.display(),
            cache.display()
        );
        return;
    }
    let out = tempfile::tempdir().expect("tempdir");
    let container = Container::open(&packed).expect("open container");
    let report = container
        .extract_dir_verified("layer0", out.path())
        .expect("extract layer0");
    assert_eq!(report.tensors, 12);
    assert_eq!(report.params, 233_076_224);

    let cache_layer = cache.join("layer0");
    let mut checked = 0usize;
    for entry in fs::read_dir(out.path()).expect("read temp layer") {
        let entry = entry.expect("dir entry");
        let name = entry.file_name();
        let want = cache_layer.join(&name);
        let got = entry.path();
        let got_bytes = fs::read(&got).expect("read extracted plane");
        let want_bytes = fs::read(&want)
            .unwrap_or_else(|e| panic!("missing source plane {}: {e}", want.display()));
        assert_eq!(
            got_bytes,
            want_bytes,
            "{} differs from {}",
            got.display(),
            want.display()
        );
        checked += 1;
    }
    assert_eq!(checked, 48, "expected four planes for twelve tensors");
    println!(
        "layer0: {} tensors, {} params, {} bytes, all {} files exact",
        report.tensors, report.params, report.bytes, checked
    );
}
