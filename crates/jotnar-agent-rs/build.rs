fn main() {
    // The ROCm static llama libs are built without -fPIC; link the final
    // binary non-PIE so their relocations are valid. This applies only to this
    // crate's targets, not to proc-macros or dependencies.
    if std::env::var_os("CARGO_FEATURE_ROCM").is_some() {
        println!("cargo:rustc-link-arg=-no-pie");
    }
}
