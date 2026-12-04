use std::path::{Path, PathBuf};
use std::process::Command;

fn first_existing(dirs: &[Option<PathBuf>]) -> Option<PathBuf> {
    for d in dirs.iter().flatten() {
        if d.join("libcudart.so").exists() || d.join("libcudart.so.13").exists() {
            return Some(d.clone());
        }
    }
    None
}

fn main() {
    // The ROCm static llama libs are built without -fPIC; link the final
    // binary non-PIE so their relocations are valid. This applies only to this
    // crate's targets, not to proc-macros or dependencies.
    if std::env::var_os("CARGO_FEATURE_ROCM").is_some() {
        println!("cargo:rustc-link-arg=-no-pie");
    }

    // whisper.cpp vendors its own ggml. When llama.cpp is a shared library,
    // the static whisper/ggml symbols in the executable would otherwise
    // preempt llama's ggml and corrupt its graph. Hide archive symbols so each
    // copy resolves internally.
    if std::env::var_os("CARGO_FEATURE_STT").is_some() {
        println!("cargo:rustc-link-arg=-Wl,--exclude-libs,ALL");
    }

    if std::env::var_os("CARGO_FEATURE_CUDA").is_none() {
        return;
    }

    // whisper-rs-sys links `culibos` unconditionally on Linux. The pip CUDA
    // toolkit ships cudart/cublas but not culibos, and ggml links cudart
    // dynamically, so an empty culibos archive satisfies the linker. Emitting
    // the search path here keeps `cargo build --features cuda` self-contained.
    let home = std::env::var_os("HOME").map(PathBuf::from);
    let cuda_root = std::env::var_os("CUDAToolkit_ROOT").map(PathBuf::from);
    let cuda_path = std::env::var_os("CUDA_PATH").map(PathBuf::from);
    let dirs = vec![
        cuda_root.as_ref().map(|p| p.join("lib")),
        cuda_path.as_ref().map(|p| p.join("lib")),
        home.as_ref().map(|h| h.join(
            ".local/lib/python3.12/site-packages/nvidia/cu13/lib")),
        Some(PathBuf::from("/usr/local/cuda/lib64")),
        Some(PathBuf::from("/opt/cuda/lib64")),
    ];
    let Some(libdir) = first_existing(&dirs) else {
        return;
    };
    println!("cargo:rustc-link-search=native={}", libdir.display());

    if !libdir.join("libculibos.a").exists() {
        let out = std::env::var_os("OUT_DIR").map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("."));
        let shim = out.join("libculibos.a");
        if !shim.exists() {
            let _ = std::fs::remove_file(&shim);
            let status = Command::new("ar")
                .arg("rcs").arg(&shim).status();
            if !matches!(status, Ok(s) if s.success()) {
                panic!("failed to create culibos linker shim at {}",
                       shim.display());
            }
        }
        println!("cargo:rustc-link-search=native={}", out.display());
        println!("cargo:rerun-if-changed={}", libdir.display());
    }
}
