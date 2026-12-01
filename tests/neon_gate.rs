//! NEON is an explicit optimization of the f32 acceptance lane, and every
//! emitted input is length-checked before a kernel runs.
//!
//! The kernels themselves only execute on aarch64; these tests cover the
//! config contract and the input gate on the host. `device/run.sh` is the
//! aarch64 gate.

use std::path::PathBuf;
use std::process::Command;

use jotnar::asm::AsmOptions;
use jotnar::codegen::{build, compile_program, CompileOptions, Target};
use jotnar::payload::Feeds;
use jotnar::value::Value;
use ndarray::{ArrayD, IxDyn};

const LISTING: &str = "\
CONFIG accept f32
IN A AS F:W
IN B AS F:W
O = ADD(A, B)
";

fn feeds() -> Feeds {
    let mut f = Feeds::new();
    for (n, v) in [("A", [1.0f64, 2.0]), ("B", [3.0, 4.0])] {
        f.insert(
            n.into(),
            Value::F64(ArrayD::from_shape_vec(IxDyn(&[2]), v.to_vec()).unwrap()),
        );
    }
    f
}

fn opts() -> CompileOptions {
    CompileOptions {
        target: Target::Rust,
        outputs: vec!["O".into()],
        asm: AsmOptions::new(PathBuf::from(".")),
        use_fp16: false,
    }
}

#[test]
fn neon_requires_f32_acceptance() {
    let listing = LISTING.replace("CONFIG accept f32\n", "CONFIG neon on\n");
    let err = compile_program(&listing, &opts(), feeds()).unwrap_err();
    assert!(
        err.to_string().contains("requires CONFIG accept f32"),
        "unexpected error: {err}"
    );
}

#[test]
fn f32_matmul_runs_with_and_without_neon() {
    // The f32 lane must be a coherent scalar program on x86; NEON only changes
    // the path taken on aarch64. This is the test the deferral never had.
    let base = "CONFIG accept f32\nIN A AS F:HW\nIN B AS F:WK\nO = MATMUL(A, B)\n";
    let mut f = Feeds::new();
    f.insert(
        "A".into(),
        Value::F64(
            ArrayD::from_shape_vec(IxDyn(&[2, 3]), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap(),
        ),
    );
    f.insert(
        "B".into(),
        Value::F64(
            ArrayD::from_shape_vec(IxDyn(&[3, 2]), vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0]).unwrap(),
        ),
    );
    let want = [58.0f32, 64.0, 139.0, 154.0];

    for (name, listing) in [
        ("scalar", base.to_string()),
        ("neon", format!("CONFIG neon on\n{base}")),
    ] {
        let opts = CompileOptions {
            target: Target::Rust,
            outputs: vec!["O".into()],
            asm: AsmOptions::new(PathBuf::from(".")),
            use_fp16: false,
        };
        let art = compile_program(&listing, &opts, f.clone()).expect("compile");
        let dir = tempfile::tempdir().unwrap();
        let exe = build(&art.source, dir.path(), "m_f32", Target::Rust).expect("build");

        let a = dir.path().join("A.f32");
        let b = dir.path().join("B.f32");
        let o = dir.path().join("O.f32");
        write_f32(&a, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        write_f32(&b, &[7.0, 8.0, 9.0, 10.0, 11.0, 12.0]);
        let status = Command::new(&exe)
            .args([a.as_os_str(), b.as_os_str(), o.as_os_str()])
            .status()
            .expect("run");
        assert!(status.success(), "{name}: program failed");

        let raw = std::fs::read(&o).expect("output");
        let got: Vec<f32> = raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(got.len(), 4, "{name}: output length");
        for (g, w) in got.iter().zip(want) {
            assert!((g - w).abs() < 1e-4, "{name}: {g} vs {w}");
        }
    }
}

fn write_f32(p: &std::path::Path, v: &[f32]) {
    let mut b = Vec::new();
    for x in v {
        b.extend_from_slice(&x.to_le_bytes());
    }
    std::fs::write(p, b).unwrap();
}

fn read_f32(p: &std::path::Path) -> Vec<f32> {
    std::fs::read(p)
        .unwrap()
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

#[test]
fn f32_conv_softmax_deconv_gelu_match_the_interpreter() {
    // The f32 scalar helpers are new code. Build coverage proves the lane
    // compiles; this runs the emitted scalar program and compares the values
    // to the reference interpreter on the same listing.
    let cases: Vec<(&str, Vec<(&str, Vec<usize>, Vec<f64>)>, f64)> = vec![
        (
            "CONFIG accept f32\nIN X AS F:HW\nO = SOFTMAX(X)\n",
            vec![("X", vec![2, 2], vec![0.1, 0.2, 0.3, 0.4])],
            1e-5,
        ),
        (
            "CONFIG accept f32\nIN X AS F:HWC\nIN W AS F:CONV\nIN B AS F:SEQ\nO = CONV2D(X, W, B, 1, 0)\n",
            vec![
                ("X", vec![2, 2, 1], vec![1.0, 2.0, 3.0, 4.0]),
                ("W", vec![1, 2, 2, 1], vec![1.0, 2.0, 3.0, 4.0]),
                ("B", vec![1], vec![0.0]),
            ],
            1e-4,
        ),
        (
            "CONFIG accept f32\nIN X AS F:HWC\nIN W AS F:CONV\nIN B AS F:SEQ\nO = DECONV2D(X, W, B, 2, 0)\n",
            vec![
                ("X", vec![1, 2, 1], vec![1.0, 2.0]),
                ("W", vec![1, 1, 1, 1], vec![1.0]),
                ("B", vec![1], vec![0.0]),
            ],
            1e-4,
        ),
        (
            "CONFIG accept f32\nIN X AS F:HW\nO = GELU(X)\n",
            vec![("X", vec![4], vec![-1.0, 0.0, 1.0, 2.0])],
            1e-4,
        ),
    ];
    for (listing, inputs, tol) in cases {
        let mut f = Feeds::new();
        for (n, shape, data) in &inputs {
            f.insert(
                (*n).into(),
                Value::F64(ArrayD::from_shape_vec(IxDyn(shape), data.clone()).unwrap()),
            );
        }
        let expected = jotnar::run_text(listing, &AsmOptions::new("."), &f).expect("interpreter");
        let want: Vec<f64> = match expected.get("O").expect("O") {
            Value::F64(a) => a.iter().copied().collect(),
            other => panic!("O is not F: {other:?}"),
        };
        let art = compile_program(listing, &opts(), f).expect("compile");
        let dir = tempfile::tempdir().unwrap();
        let exe = build(&art.source, dir.path(), "f32_case", Target::Rust).expect("build");
        let mut args = Vec::new();
        for (n, _, data) in &inputs {
            let p = dir.path().join(format!("{n}.f32"));
            let vals: Vec<f32> = data.iter().map(|x| *x as f32).collect();
            write_f32(&p, &vals);
            args.push(p);
        }
        let o = dir.path().join("O.f32");
        args.push(o.clone());
        let out = Command::new(&exe).args(&args).output().expect("run");
        assert!(
            out.status.success(),
            "{listing}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let got = read_f32(&o);
        assert_eq!(got.len(), want.len(), "{listing}: output length");
        for (g, w) in got.iter().zip(want) {
            assert!(
                (*g as f64 - w).abs() <= tol,
                "{listing}: f32 {g} vs interpreter {w}"
            );
        }
    }
}

#[test]
fn f32_conv_and_softmax_compile_off_aarch64() {
    // These were the call sites that referenced NEON-only functions while the
    // f32 fallback called the f64 helpers. Building proves the lane is whole.
    let cases = [
        (
            "CONFIG accept f32\nIN X AS F:HW\nO = SOFTMAX(X)\n",
            "X",
            vec![2usize, 2],
            vec![0.1, 0.2, 0.3, 0.4],
        ),
        (
            "CONFIG accept f32\nIN X AS F:HWC\nIN W AS F:CONV\nIN B AS F:SEQ\nO = CONV2D(X, W, B, 1, 0)\n",
            "X",
            vec![1usize, 4, 1],
            vec![1.0, 2.0, 3.0, 4.0],
        ),
    ];
    for (listing, name, shape, data) in cases {
        let mut f = Feeds::new();
        f.insert(
            name.into(),
            Value::F64(ArrayD::from_shape_vec(IxDyn(&shape), data).unwrap()),
        );
        if listing.contains("CONV2D") {
            f.insert(
                "W".into(),
                Value::F64(ArrayD::from_shape_vec(IxDyn(&[1, 1, 1, 1]), vec![1.0]).unwrap()),
            );
            f.insert(
                "B".into(),
                Value::F64(ArrayD::from_shape_vec(IxDyn(&[1]), vec![0.0]).unwrap()),
            );
        }
        let opts = CompileOptions {
            target: Target::Rust,
            outputs: vec!["O".into()],
            asm: AsmOptions::new(PathBuf::from(".")),
            use_fp16: false,
        };
        let art = compile_program(listing, &opts, f).expect("compile");
        let dir = tempfile::tempdir().unwrap();
        build(&art.source, dir.path(), "f32_lane", Target::Rust).expect("build f32 lane");
    }
}

#[test]
fn emitted_program_refuses_a_short_input() {
    let art = compile_program(LISTING, &opts(), feeds()).expect("compile");
    assert!(
        art.source.contains("__expect_len"),
        "the emitted program must length-check inputs"
    );
    let dir = tempfile::tempdir().unwrap();
    let exe = build(&art.source, dir.path(), "neon_gate", Target::Rust).expect("build");

    let a = dir.path().join("A.f32");
    let b = dir.path().join("B.f32");
    let o = dir.path().join("O.f32");
    // A is deliberately one element short of the declared W=2.
    std::fs::write(&a, 1.0f32.to_le_bytes()).unwrap();
    std::fs::write(&b, {
        let mut v = Vec::new();
        for x in [3.0f32, 4.0] {
            v.extend_from_slice(&x.to_le_bytes());
        }
        v
    })
    .unwrap();

    let out = Command::new(&exe)
        .args([
            a.to_string_lossy().as_ref(),
            b.to_string_lossy().as_ref(),
            o.to_string_lossy().as_ref(),
        ])
        .output()
        .expect("run");
    assert_eq!(out.status.code(), Some(2), "short input must exit 2");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("expected 2"),
        "the refusal must name the expected length: {stderr}"
    );
    assert!(!o.exists(), "no output may be written for a refused input");
}

#[test]
fn emitted_program_refuses_a_trailing_byte() {
    let art = compile_program(LISTING, &opts(), feeds()).expect("compile");
    let dir = tempfile::tempdir().unwrap();
    let exe = build(&art.source, dir.path(), "neon_gate", Target::Rust).expect("build");

    let a = dir.path().join("A.f32");
    let b = dir.path().join("B.f32");
    let o = dir.path().join("O.f32");
    // 2 f32 elements plus a stray byte: the element count looks right, but
    // the file is not a whole number of f32 words.
    std::fs::write(&a, [1u8, 2, 3, 4, 5, 6, 7, 8, 9]).unwrap();
    std::fs::write(&b, {
        let mut v = Vec::new();
        for x in [3.0f32, 4.0] {
            v.extend_from_slice(&x.to_le_bytes());
        }
        v
    })
    .unwrap();

    let out = Command::new(&exe)
        .args([
            a.to_string_lossy().as_ref(),
            b.to_string_lossy().as_ref(),
            o.to_string_lossy().as_ref(),
        ])
        .output()
        .expect("run");
    assert_eq!(out.status.code(), Some(2), "trailing byte must exit 2");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("not a multiple of 4"),
        "the refusal must name the byte-width problem: {stderr}"
    );
    assert!(!o.exists(), "no output may be written for a refused input");
}

#[test]
fn emitted_program_refuses_a_long_input() {
    let art = compile_program(LISTING, &opts(), feeds()).expect("compile");
    let dir = tempfile::tempdir().unwrap();
    let exe = build(&art.source, dir.path(), "neon_gate", Target::Rust).expect("build");

    let a = dir.path().join("A.f32");
    let b = dir.path().join("B.f32");
    let o = dir.path().join("O.f32");
    // One element too many for the declared W=2.
    write_f32(&a, &[1.0, 2.0, 5.0]);
    write_f32(&b, &[3.0, 4.0]);

    let out = Command::new(&exe)
        .args([
            a.to_string_lossy().as_ref(),
            b.to_string_lossy().as_ref(),
            o.to_string_lossy().as_ref(),
        ])
        .output()
        .expect("run");
    assert_eq!(out.status.code(), Some(2), "long input must exit 2");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("expected 2"),
        "the refusal must name the expected length: {stderr}"
    );
    assert!(!o.exists(), "no output may be written for a refused input");
}
