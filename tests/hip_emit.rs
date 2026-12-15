//! HIP emitter wiring and CUDA->HIP API surface.
//!
//! These checks do not need a GPU or hipcc: they exercise target selection
//! and the generated source. The numerical gate lives in
//! `scripts/parity_hip.py` and runs on a ROCm host.

use std::path::Path;

use jotnar::asm::AsmOptions;
use jotnar::codegen::hip::build_hip;
use jotnar::codegen::{compile_program, CompileOptions, Target};
use jotnar::payload::Feeds;
use jotnar::value::Value;
use ndarray::{ArrayD, IxDyn};

fn feeds(pairs: &[(&str, Value)]) -> Feeds {
    let mut f = Feeds::new();
    for (k, v) in pairs {
        f.insert((*k).into(), v.clone());
    }
    f
}

fn opts(outputs: &[&str]) -> CompileOptions {
    CompileOptions {
        target: Target::Hip,
        outputs: outputs.iter().map(|s| s.to_string()).collect(),
        asm: AsmOptions::new("."),
        use_fp16: false,
    }
}

#[test]
fn hip_target_parses() {
    assert_eq!(Target::parse("hip").unwrap(), Target::Hip);
    assert_eq!(Target::parse("cuda").unwrap(), Target::Cuda);
}

#[test]
fn hip_elementwise_uses_hip_apis() {
    let listing = "IN a\nIN b\nC = ADD(a, b)\nOUT = MUL(C, a)\n";
    let a = Value::F64(ArrayD::from_shape_vec(IxDyn(&[4]), vec![1.0, 2.0, 3.0, 4.0]).unwrap());
    let b = Value::F64(ArrayD::from_shape_vec(IxDyn(&[4]), vec![5.0, 6.0, 7.0, 8.0]).unwrap());
    let art = compile_program(listing, &opts(&["OUT"]), feeds(&[("a", a), ("b", b)]))
        .expect("compile hip");
    assert!(art.source.contains("#include <hip/hip_runtime.h>"));
    assert!(art.source.contains("#include <hip/hip_fp16.h>"));
    assert!(art.source.contains("#include <hipblas/hipblas.h>"));
    assert!(art.source.contains("hipMalloc"));
    assert!(art.source.contains("hipMemcpyHostToDevice"));
    assert!(art.source.contains("hipLaunchKernelGGL"));
    assert!(art.source.contains("hipDeviceSynchronize"));
    assert!(art.source.contains("k_add"));
    assert!(art.source.contains("k_mul"));
    assert!(!art.source.contains("cudaMalloc"));
    assert!(!art.source.contains("cudaMemcpy"));
    assert!(!art.source.contains("<<<"));
}

#[test]
fn hip_integer_and_matmul_use_hip_apis() {
    let listing = "IN a AS I\nIN b AS I\nOUT = IADD(a, b)\n";
    let a = Value::I64(ArrayD::from_shape_vec(IxDyn(&[3]), vec![1, 2, 3]).unwrap());
    let b = Value::I64(ArrayD::from_shape_vec(IxDyn(&[3]), vec![4, 5, 6]).unwrap());
    let art = compile_program(listing, &opts(&["OUT"]), feeds(&[("a", a), ("b", b)]))
        .expect("compile hip integer");
    assert!(art.source.contains("hipMalloc"));
    assert!(art.source.contains("k_iadd"));
    assert!(!art.source.contains("cuda"));

    let listing = "IN a\nIN b\nOUT = MATMUL(a, b)\n";
    let a = Value::F64(
        ArrayD::from_shape_vec(IxDyn(&[2, 3]), (1..=6).map(|x| x as f64).collect()).unwrap(),
    );
    let b = Value::F64(
        ArrayD::from_shape_vec(IxDyn(&[3, 2]), (1..=6).map(|x| x as f64).collect()).unwrap(),
    );
    let art = compile_program(listing, &opts(&["OUT"]), feeds(&[("a", a), ("b", b)]))
        .expect("compile hip matmul");
    assert!(art.source.contains("k_matmul"));
}

#[test]
fn hip_refuses_ops_outside_the_slice() {
    let listing = "IN a\nOUT = GELU(a)\n";
    let a = Value::F64(ArrayD::from_shape_vec(IxDyn(&[4]), vec![1.0, 2.0, 3.0, 4.0]).unwrap());
    let err = compile_program(listing, &opts(&["OUT"]), feeds(&[("a", a)]))
        .unwrap_err()
        .to_string();
    assert!(err.to_lowercase().contains("no pattern"), "{err}");
}

#[test]
fn hip_concat_axis0_uses_the_row_prepend_kernel() {
    // The only language-target change in the phase-2 stack: the HIP axis-0
    // CONCAT mirror of CUDA's k_concat0. This is a host-side source witness;
    // numerical parity remains in scripts/parity_hip.py on a ROCm host.
    let listing = "IN CLS AS F:HW\nIN TOK AS F:HW\nOUT = CONCAT(CLS, TOK, 0)\n";
    let cls = Value::F64(ArrayD::from_shape_vec(IxDyn(&[1, 4]), vec![1.0, 2.0, 3.0, 4.0]).unwrap());
    let tok = Value::F64(
        ArrayD::from_shape_vec(IxDyn(&[3, 4]), (0..12).map(|i| i as f64 * 0.5).collect()).unwrap(),
    );
    let art = compile_program(
        listing,
        &opts(&["OUT"]),
        feeds(&[("CLS", cls), ("TOK", tok)]),
    )
    .expect("compile hip concat axis0");
    assert!(
        art.source.contains("hipLaunchKernelGGL(k_concat0,"),
        "axis 0 must use the row-prepend kernel"
    );

    // Axis 1 keeps the row-append kernel, so the two paths do not collapse.
    let listing = "IN L AS F:HW\nIN R AS F:HW\nOUT = CONCAT(L, R, 1)\n";
    let l = Value::F64(ArrayD::from_shape_vec(IxDyn(&[4, 1]), vec![1.0, 2.0, 3.0, 4.0]).unwrap());
    let r = Value::F64(
        ArrayD::from_shape_vec(IxDyn(&[4, 3]), (0..12).map(|i| i as f64).collect()).unwrap(),
    );
    let art = compile_program(listing, &opts(&["OUT"]), feeds(&[("L", l), ("R", r)]))
        .expect("compile hip concat axis1");
    assert!(
        art.source.contains("hipLaunchKernelGGL(k_concat,"),
        "axis 1 must keep the row-append kernel"
    );
}

#[test]
fn hip_missing_toolchain_is_actionable() {
    let previous = std::env::var_os("HIPCC");
    std::env::set_var("HIPCC", "/definitely/missing/hipcc");
    let dir = tempfile::tempdir().unwrap();
    let err = build_hip(
        "int main() { return 0; }\n",
        Path::new(dir.path()),
        "missing",
        None,
    )
    .unwrap_err()
    .to_string();
    match previous {
        Some(value) => std::env::set_var("HIPCC", value),
        None => std::env::remove_var("HIPCC"),
    }
    assert!(err.contains("hipcc not found"), "{err}");
}

#[test]
fn hip_image_ops_emit_kernels() {
    let listing = "\
CONFIG eps_ln 1e-6
IN X AS F:[8,8,4]
IN WC AS F:[6,3,3,4]
IN BC AS F:[6]
IN GAMMA AS F:[6]
IN BETA AS F:[6]
IN BIAS2 AS F:[6]
IN Q AS F:[64,6]
C = CONV2D(X, WC, BC, 1, 1)
N = GROUPNORM(C, GAMMA, BETA, 2, 1e-6)
P = PAD2D(N, 0, 1, 0, 1)
U = NEAREST2D(N, 16, 16)
A = ADD_BIAS(N, BIAS2)
CC = CONCAT(N, N, 2)
R = RESHAPE2(N, 64, 6)
S = SELF_ATTN(Q, Q, Q, 1, 6, 0.408248290463863)
OUT = CONCAT(A, A, 2)
";
    // fix the gamma name typo so the graph is valid
    let listing = listing.replace("GAMMA", "GAMMA");
    let f = |shape: &[usize], v: f32| {
        Value::F32(
            ArrayD::from_shape_vec(IxDyn(shape), vec![v; shape.iter().product()]).unwrap(),
        )
    };
    let feeds = feeds(&[
        ("X", f(&[8, 8, 4], 0.25)),
        ("WC", f(&[6, 3, 3, 4], 0.1)),
        ("BC", f(&[6], 0.0)),
        ("GAMMA", f(&[6], 1.0)),
        ("BETA", f(&[6], 0.0)),
        ("BIAS2", f(&[6], 0.0)),
        ("Q", f(&[64, 6], 0.5)),
    ]);
    let opts = CompileOptions {
        target: Target::Hip,
        outputs: vec!["S".to_string(), "R".to_string(), "P".to_string(), "U".to_string(), "CC".to_string()],
        asm: AsmOptions::new("."),
        use_fp16: false,
    };
    let art = compile_program(&listing, &opts, feeds).expect("compile image ops");
    for needle in [
        "k_im2col",
        "k_matmul_bt",
        "k_group_norm",
        "k_pad2d",
        "k_nearest2d",
        "k_self_attn",
        "k_concat",
        "k_add_bias",
        "hipMemcpy",
    ] {
        assert!(art.source.contains(needle), "missing {needle}");
    }
}

#[test]
fn hip_dit_ops_emit() {
    let listing = "\
IN X AS F:[8,256]
IN A AS F:[8,32]
IN B AS F:[32,256]
IN COS AS F:[8,128]
IN SIN AS F:[8,128]
IN SC AS F:[1,256]
IN SH AS F:[1,256]
IN G AS F:[1,256]
MM = MATMUL(A, B)
R = ROPE_TABLE(X, COS, SIN, 2, 128)
N = ADALN(X, SC, SH)
S = SCALE(N, G)
OUT = ADD(MM, S)
";
    let f = |shape: &[usize], v: f32| {
        Value::F32(
            ArrayD::from_shape_vec(IxDyn(shape), vec![v; shape.iter().product()]).unwrap(),
        )
    };
    let feeds = feeds(&[
        ("X", f(&[8, 256], 0.1)),
        ("A", f(&[8, 32], 0.1)),
        ("B", f(&[32, 256], 0.1)),
        ("COS", f(&[8, 128], 1.0)),
        ("SIN", f(&[8, 128], 0.0)),
        ("SC", f(&[1, 256], 0.0)),
        ("SH", f(&[1, 256], 0.0)),
        ("G", f(&[1, 256], 1.0)),
    ]);
    let opts = CompileOptions {
        target: Target::Hip,
        outputs: vec!["OUT".to_string()],
        asm: AsmOptions::new("."),
        use_fp16: false,
    };
    let art = compile_program(&listing, &opts, feeds).expect("compile dit ops");
    for needle in ["k_matmul_t", "k_rope_table", "k_adaln", "k_scale"] {
        assert!(art.source.contains(needle), "missing {needle}");
    }
}
