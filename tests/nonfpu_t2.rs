//! Non-FPU emission gates for the opt-in T+mantissa (T2) format.
//!
//! The interpreter (via `phi_core::t2`) is the reference. Emitted integer C
//! must match it bit-for-bit on all four planes (s, e, m, z) and pass the
//! float trap.

use std::fs;
use std::path::Path;
use std::process::Command;

use jotnar::asm::AsmOptions;
use jotnar::codegen::{build, compile_program, CompileOptions, Target};
use jotnar::payload::{feeds_from_json_shapes, Feeds};
use jotnar::t2;
use jotnar::value::{Triple, Value};
use ndarray::{ArrayD, IxDyn};
use serde_json::json;

const LISTING: &str = "\
CONFIG t2 24
CONFIG bridge_f 24
CONFIG eps_ln 1e-6
IN A
IN B
IN B2
IN X
IN W
IN BB
M = MUL(A, B)
S = ADD(A, B)
D = SUB(A, B)
LN = LAYERNORM(X, W, BB)
G = GELU(X)
SM = SOFTMAX(X)
MM = MATMUL(A, B2)
DV = DIV(A, B)
TR = TRANSPOSE(A)
";

fn arr(shape: &[usize], v: &[f64]) -> Triple {
    t2::encode_array(
        &ArrayD::from_shape_vec(IxDyn(shape), v.to_vec()).unwrap(),
        24,
    )
}

fn feeds() -> Feeds {
    let mut f = Feeds::new();
    f.insert(
        "A".into(),
        Value::Triple(arr(&[2, 3], &[0.5, -1.25, 2.0, -0.75, 3.5, 0.125])),
    );
    f.insert(
        "B".into(),
        Value::Triple(arr(&[2, 3], &[-0.25, 0.0, -1.0, 4.0, 0.5, -2.0])),
    );
    f.insert(
        "B2".into(),
        Value::Triple(arr(&[3, 2], &[0.5, -1.5, 2.0, 0.25, -0.75, 1.25])),
    );
    f.insert(
        "X".into(),
        Value::Triple(arr(&[2, 3], &[0.1, -0.2, 0.3, 1.5, -2.5, 0.5])),
    );
    f.insert("W".into(), Value::Triple(arr(&[3], &[2.0, 0.5, 1.5])));
    f.insert("BB".into(), Value::Triple(arr(&[3], &[0.1, -0.2, 0.3])));
    f
}

fn write_planes(dir: &Path, name: &str, t: &Triple) -> Vec<String> {
    let ps = dir.join(format!("{name}_s.bin"));
    let pe = dir.join(format!("{name}_e.bin"));
    let pm = dir.join(format!("{name}_m.bin"));
    let pz = dir.join(format!("{name}_z.bin"));
    fs::write(&ps, t.s.iter().map(|v| *v as u8).collect::<Vec<u8>>()).unwrap();
    let mut eb = Vec::new();
    for v in t.e.iter() {
        eb.extend_from_slice(&v.to_le_bytes());
    }
    fs::write(&pe, eb).unwrap();
    let mut mb = Vec::new();
    for v in t.m.as_ref().expect("t2").iter() {
        mb.extend_from_slice(&v.to_le_bytes());
    }
    fs::write(&pm, mb).unwrap();
    fs::write(&pz, t.z.iter().copied().collect::<Vec<u8>>()).unwrap();
    vec![
        ps.to_string_lossy().into_owned(),
        pe.to_string_lossy().into_owned(),
        pm.to_string_lossy().into_owned(),
        pz.to_string_lossy().into_owned(),
    ]
}

fn read_planes(dir: &Path, name: &str, shape: &[usize]) -> Triple {
    let s = fs::read(dir.join(format!("{name}_s.bin"))).unwrap();
    let e = fs::read(dir.join(format!("{name}_e.bin"))).unwrap();
    let m = fs::read(dir.join(format!("{name}_m.bin"))).unwrap();
    let z = fs::read(dir.join(format!("{name}_z.bin"))).unwrap();
    let sv: Vec<i8> = s.iter().map(|v| *v as i8).collect();
    let ev: Vec<i32> = e
        .chunks(4)
        .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let mv: Vec<i32> = m
        .chunks(4)
        .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    Triple::from_vecs_opt(shape, sv, ev, z.to_vec(), Some(mv)).unwrap()
}

#[test]
fn nonfpu_t2_matches_interpreter() {
    let f = feeds();
    let expected = jotnar::run_text(LISTING, &AsmOptions::new("."), &f).expect("interpreter");
    let opts = CompileOptions {
        target: Target::NonFpu,
        outputs: vec![
            "M".into(),
            "S".into(),
            "D".into(),
            "LN".into(),
            "G".into(),
            "SM".into(),
            "MM".into(),
            "DV".into(),
            "TR".into(),
        ],
        asm: AsmOptions::new("."),
        use_fp16: false,
    };
    let art = compile_program(LISTING, &opts, f.clone()).expect("compile nonfpu t2");
    let dir = tempfile::tempdir().unwrap();
    let exe = build(&art.source, dir.path(), "nft2", Target::NonFpu).expect("build");

    let mut argv: Vec<String> = Vec::new();
    for name in ["A", "B", "B2", "X", "W", "BB"] {
        let t = match f.get(name).unwrap() {
            Value::Triple(t) => t,
            _ => unreachable!(),
        };
        argv.extend(write_planes(dir.path(), name, t));
    }
    for name in ["M", "S", "D", "LN", "G", "SM", "MM", "DV", "TR"] {
        for comp in ["s", "e", "m", "z"] {
            argv.push(
                dir.path()
                    .join(format!("{name}_{comp}.bin"))
                    .to_string_lossy()
                    .into_owned(),
            );
        }
    }
    let status = Command::new(&exe).args(&argv).status().expect("run");
    assert!(status.success());

    let shapes: &[(&str, &[usize])] = &[
        ("M", &[2, 3]),
        ("S", &[2, 3]),
        ("D", &[2, 3]),
        ("LN", &[2, 3]),
        ("G", &[2, 3]),
        ("SM", &[2, 3]),
        ("MM", &[2, 2]),
        ("DV", &[2, 3]),
        ("TR", &[3, 2]),
    ];
    for (name, shape) in shapes {
        let got = read_planes(dir.path(), name, shape);
        let want = match expected.get(*name).unwrap() {
            Value::Triple(t) => t,
            _ => unreachable!(),
        };
        assert_eq!(&got.s, &want.s, "{name} sign");
        assert_eq!(&got.e, &want.e, "{name} exponent");
        assert_eq!(
            got.m.as_ref().unwrap(),
            want.m.as_ref().unwrap(),
            "{name} mantissa"
        );
        assert_eq!(&got.z, &want.z, "{name} zero");
    }
}

const COMMON_LISTING: &str = "\
CONFIG t2 24
CONFIG bridge_f 24
CONFIG common_e 38905
IN A
IN B
S = ADD(A, B)
D = SUB(A, B)
";

fn common_triple(shape: &[usize], vals: &[f64], e: i32) -> Triple {
    let m = 24;
    let mut s = Vec::new();
    let mut ev = Vec::new();
    let mut mv = Vec::new();
    let mut zv = Vec::new();
    for v in vals {
        let t = t2::encode_at(*v, m, e).expect("encode_at");
        s.push(t.s);
        ev.push(t.e);
        mv.push(t.m);
        zv.push(t.z);
    }
    Triple::from_vecs_opt(shape, s, ev, zv, Some(mv)).unwrap()
}

#[test]
fn nonfpu_common_exponent_matches_interpreter() {
    let e = 38905;
    let mut f = Feeds::new();
    f.insert(
        "A".into(),
        Value::Triple(common_triple(&[2, 2], &[100.0, 200.0, 300.0, 400.0], e)),
    );
    f.insert(
        "B".into(),
        Value::Triple(common_triple(&[2, 2], &[50.0, 25.0, 10.0, 5.0], e)),
    );

    let expected =
        jotnar::run_text(COMMON_LISTING, &AsmOptions::new("."), &f).expect("interpreter");
    let opts = CompileOptions {
        target: Target::NonFpu,
        outputs: vec!["S".into(), "D".into()],
        asm: AsmOptions::new("."),
        use_fp16: false,
    };
    let art = compile_program(COMMON_LISTING, &opts, f.clone()).expect("compile nonfpu common-e");
    let dir = tempfile::tempdir().unwrap();
    let exe = build(&art.source, dir.path(), "nfce", Target::NonFpu).expect("build");

    let mut argv: Vec<String> = Vec::new();
    for name in ["A", "B"] {
        let t = match f.get(name).unwrap() {
            Value::Triple(t) => t,
            _ => unreachable!(),
        };
        argv.extend(write_planes(dir.path(), name, t));
    }
    for name in ["S", "D"] {
        for comp in ["s", "e", "m", "z"] {
            argv.push(
                dir.path()
                    .join(format!("{name}_{comp}.bin"))
                    .to_string_lossy()
                    .into_owned(),
            );
        }
    }
    let status = Command::new(&exe).args(&argv).status().expect("run");
    assert!(status.success());

    for name in ["S", "D"] {
        let got = read_planes(dir.path(), name, &[2, 2]);
        let want = match expected.get(name).unwrap() {
            Value::Triple(t) => t,
            _ => unreachable!(),
        };
        assert_eq!(&got.s, &want.s, "{name} sign");
        assert_eq!(&got.e, &want.e, "{name} exponent");
        assert_eq!(
            got.m.as_ref().unwrap(),
            want.m.as_ref().unwrap(),
            "{name} mantissa"
        );
        assert_eq!(&got.z, &want.z, "{name} zero");
    }
}

fn single_feed() -> Feeds {
    let mut f = Feeds::new();
    f.insert(
        "A".into(),
        Value::Triple(arr(&[2, 2], &[0.5, -1.25, 2.0, -0.75])),
    );
    f
}

#[test]
fn t2_requires_nonfpu_target() {
    let listing = "CONFIG t2 24\nIN A AS T:HW\nOUT = TRANSPOSE(A)\n";
    for target in [Target::C, Target::Rust, Target::Cuda] {
        let opts = CompileOptions {
            target,
            outputs: vec!["OUT".into()],
            asm: AsmOptions::new("."),
            use_fp16: false,
        };
        let err = compile_program(listing, &opts, single_feed())
            .expect_err("T2 must not lower on a non-NonFpu target");
        let msg = err.to_string();
        assert!(
            msg.contains("T2 requires --target nonfpu"),
            "target {target:?}: {msg}"
        );
    }
}

#[test]
fn invalid_t2_widths_are_typed_errors() {
    for cfg in ["t2 64", "t2 0", "bridge_f 0", "bridge_f 13", "bridge_f 63"] {
        let listing = format!("CONFIG {cfg}\nIN A AS T:HW\nOUT = MUL(A, A)\n");
        let r = jotnar::run_text(&listing, &AsmOptions::new("."), &single_feed());
        assert!(r.is_err(), "CONFIG {cfg} must refuse");
        let msg = r.unwrap_err().to_string();
        assert!(
            msg.contains("t2") || msg.contains("bridge_f"),
            "CONFIG {cfg}: {msg}"
        );
    }
    // bridge_f below M is raised to the validated T2 bridge width.
    let listing = "CONFIG t2 24\nCONFIG bridge_f 18\nIN A AS T:HW\nOUT = MUL(A, A)\n";
    assert!(jotnar::run_text(listing, &AsmOptions::new("."), &single_feed()).is_ok());
}

#[test]
fn t2_image_ops_match_interpreter() {
    let listing = "\
CONFIG t2 24
CONFIG bridge_f 24
IN X AS T:HW
IN W AS T:HW
IN B AS T:SEQ
IN R AS T:HW
CV = CONV2D(X, W, B, 1, 1)
DC = DECONV2D(X, W, B, 2, 1)
RS = RESIZE2D(R, 5, 7, 0)
RL = RELU(R)
SL = SILU(R)
";
    let xv = [
        0.5, -1.25, 2.0, -0.75, 3.5, 0.125, -0.5, 1.0, 0.25, -2.0, 0.75, 1.5, -1.0, 0.5, 2.5,
        -0.25, -1.5, 0.75, 0.125, 3.0, -0.5, 1.25, -2.5, 0.5,
    ];
    let wv: Vec<f64> = (0..3 * 3 * 3 * 2)
        .map(|i| (i as f64 * 0.17).sin() * 0.4)
        .collect();
    let bv = [0.1, -0.2, 0.3];
    let rv = xv;
    let mut f = Feeds::new();
    f.insert("X".into(), Value::Triple(arr(&[3, 4, 2], &xv)));
    f.insert("W".into(), Value::Triple(arr(&[3, 3, 3, 2], &wv)));
    f.insert("B".into(), Value::Triple(arr(&[3], &bv)));
    f.insert("R".into(), Value::Triple(arr(&[3, 4, 2], &rv)));
    let expected = jotnar::run_text(listing, &AsmOptions::new("."), &f).expect("interpreter");
    let opts = CompileOptions {
        target: Target::NonFpu,
        outputs: vec![
            "CV".into(),
            "DC".into(),
            "RS".into(),
            "RL".into(),
            "SL".into(),
        ],
        asm: AsmOptions::new("."),
        use_fp16: false,
    };
    let art = compile_program(listing, &opts, f.clone()).expect("compile t2 image ops");
    let dir = tempfile::tempdir().unwrap();
    let exe = build(&art.source, dir.path(), "nft2img", Target::NonFpu).expect("build");
    let mut argv: Vec<String> = Vec::new();
    for name in ["X", "W", "B", "R"] {
        let t = match f.get(name).unwrap() {
            Value::Triple(t) => t,
            _ => unreachable!(),
        };
        argv.extend(write_planes(dir.path(), name, t));
    }
    for name in ["CV", "DC", "RS", "RL", "SL"] {
        for comp in ["s", "e", "m", "z"] {
            argv.push(
                dir.path()
                    .join(format!("{name}_{comp}.bin"))
                    .to_string_lossy()
                    .into_owned(),
            );
        }
    }
    assert!(Command::new(&exe).args(&argv).status().unwrap().success());
    let shapes: &[(&str, &[usize])] = &[
        ("CV", &[3, 4, 3]),
        ("DC", &[5, 7, 3]),
        ("RS", &[5, 7, 2]),
        ("RL", &[3, 4, 2]),
        ("SL", &[3, 4, 2]),
    ];
    for (name, shape) in shapes {
        let got = read_planes(dir.path(), name, shape);
        let want = match expected.get(*name).unwrap() {
            Value::Triple(t) => t,
            _ => unreachable!(),
        };
        assert_eq!(&got.s, &want.s, "{name} sign");
        assert_eq!(&got.e, &want.e, "{name} exponent");
        assert_eq!(
            got.m.as_ref().unwrap(),
            want.m.as_ref().unwrap(),
            "{name} mantissa"
        );
        assert_eq!(&got.z, &want.z, "{name} zero");
    }
}

#[test]
fn t2_silu_zero_planes_match_interpreter() {
    // Exact zeros in the source must stay zero through the sigmoid-LUT path
    // (the T2 zero plane), and the emitted integer C must match the reference
    // on all four planes, including both saturation tails.
    let listing = "\
CONFIG t2 24
CONFIG bridge_f 24
IN X AS T:HW
OUT = SILU(X)
";
    let xv = [
        0.0, 1.0, -1.0, 2.0, -2.0, 0.0, 0.5, -0.5, 3.0, -3.0, 0.0, 8.0,
    ];
    let mut f = Feeds::new();
    f.insert("X".into(), Value::Triple(arr(&[3, 4], &xv)));
    let expected = jotnar::run_text(listing, &AsmOptions::new("."), &f).expect("interpreter");
    let opts = CompileOptions {
        target: Target::NonFpu,
        outputs: vec!["OUT".into()],
        asm: AsmOptions::new("."),
        use_fp16: false,
    };
    let art = compile_program(listing, &opts, f.clone()).expect("compile t2 silu");
    let dir = tempfile::tempdir().unwrap();
    let exe = build(&art.source, dir.path(), "nft2silu", Target::NonFpu).expect("build");
    let mut argv: Vec<String> = Vec::new();
    let t = match f.get("X").unwrap() {
        Value::Triple(t) => t,
        _ => unreachable!(),
    };
    argv.extend(write_planes(dir.path(), "X", t));
    for comp in ["s", "e", "m", "z"] {
        argv.push(
            dir.path()
                .join(format!("OUT_{comp}.bin"))
                .to_string_lossy()
                .into_owned(),
        );
    }
    assert!(Command::new(&exe).args(&argv).status().unwrap().success());
    let got = read_planes(dir.path(), "OUT", &[3, 4]);
    let want = match expected.get("OUT").unwrap() {
        Value::Triple(t) => t,
        _ => unreachable!(),
    };
    assert_eq!(&got.s, &want.s, "sign");
    assert_eq!(&got.e, &want.e, "exponent");
    assert_eq!(
        got.m.as_ref().unwrap(),
        want.m.as_ref().unwrap(),
        "mantissa"
    );
    assert_eq!(&got.z, &want.z, "zero");
    // Source positions 0 and 5 were exactly zero and must remain zero.
    let wz = want.z.as_slice().unwrap();
    assert_eq!(wz[0], 1, "SILU(0) must stay zero");
    assert_eq!(wz[5], 1, "SILU(0) must stay zero");
}

#[test]
fn t2_seam_slice_reshape_match_interpreter() {
    let listing = "\
CONFIG t2 24
IN X AS T:HW
S = SLICE(X, 0, 1, 3)
OUT = RESHAPE3(S, 2, 2, 2)
";
    let xv: Vec<f64> = (0..3 * 4).map(|i| i as f64 * 0.25 - 1.0).collect();
    let mut f = Feeds::new();
    f.insert("X".into(), Value::Triple(arr(&[3, 4], &xv)));
    let expected = jotnar::run_text(listing, &AsmOptions::new("."), &f).expect("interp");
    let opts = CompileOptions {
        target: Target::NonFpu,
        outputs: vec!["OUT".into()],
        asm: AsmOptions::new("."),
        use_fp16: false,
    };
    let art = compile_program(listing, &opts, f.clone()).expect("compile seam");
    let dir = tempfile::tempdir().unwrap();
    let exe = build(&art.source, dir.path(), "seam", Target::NonFpu).expect("build");
    let t = match f.get("X").unwrap() {
        Value::Triple(t) => t,
        _ => unreachable!(),
    };
    let mut argv = write_planes(dir.path(), "X", t);
    for comp in ["s", "e", "m", "z"] {
        argv.push(
            dir.path()
                .join(format!("OUT_{comp}.bin"))
                .to_string_lossy()
                .into_owned(),
        );
    }
    assert!(Command::new(&exe).args(&argv).status().unwrap().success());
    let got = read_planes(dir.path(), "OUT", &[2, 2, 2]);
    let want = match expected.get("OUT").unwrap() {
        Value::Triple(t) => t,
        _ => unreachable!(),
    };
    assert_eq!(got.s, want.s);
    assert_eq!(got.e, want.e);
    assert_eq!(got.m.as_ref().unwrap(), want.m.as_ref().unwrap());
    assert_eq!(got.z, want.z);
}

#[test]
fn threads_preserve_t2_results() {
    let listing =
        "CONFIG t2 24\nCONFIG threads 4\nIN A AS T:HW\nIN B AS T:HW\nOUT = MATMUL(A, B)\n";
    let mut f = Feeds::new();
    f.insert(
        "A".into(),
        Value::Triple(arr(&[2, 2], &[0.5, -1.25, 2.0, -0.75])),
    );
    f.insert(
        "B".into(),
        Value::Triple(arr(&[2, 2], &[1.5, 0.25, -0.5, 2.0])),
    );
    let expected = jotnar::run_text(listing, &AsmOptions::new("."), &f).expect("interpreter");
    let opts = CompileOptions {
        target: Target::NonFpu,
        outputs: vec!["OUT".into()],
        asm: AsmOptions::new("."),
        use_fp16: false,
    };
    let art = compile_program(listing, &opts, f.clone()).expect("compile threaded t2");
    assert!(art.source.contains("#pragma omp"), "threads pragma missing");
    let dir = tempfile::tempdir().unwrap();
    let exe = build(&art.source, dir.path(), "nft2t", Target::NonFpu).expect("build threaded");
    let mut argv: Vec<String> = Vec::new();
    for name in ["A", "B"] {
        let t = match f.get(name).unwrap() {
            Value::Triple(t) => t,
            _ => unreachable!(),
        };
        argv.extend(write_planes(dir.path(), name, t));
    }
    for comp in ["s", "e", "m", "z"] {
        argv.push(
            dir.path()
                .join(format!("OUT_{comp}.bin"))
                .to_string_lossy()
                .into_owned(),
        );
    }
    assert!(Command::new(&exe).args(&argv).status().unwrap().success());
    let got = read_planes(dir.path(), "OUT", &[2, 2]);
    let want = match expected.get("OUT").unwrap() {
        Value::Triple(t) => t,
        _ => unreachable!(),
    };
    assert_eq!(got.s, want.s);
    assert_eq!(got.e, want.e);
    assert_eq!(got.m.as_ref().unwrap(), want.m.as_ref().unwrap());
    assert_eq!(got.z, want.z);
}

#[test]
fn threads_preserve_t2_data_movement() {
    // GATHER, SLICE (both axes) and CONCAT all route through c.rs for the
    // nonfpu target. With threads > 1 each loop gets an omp pragma; the result
    // must still match the interpreter on all four planes, byte for byte.
    let listing = "\
CONFIG t2 24
CONFIG threads 4
IN T AS T:[16,4]
IN IDS AS I:[16]
G = GATHER(T, IDS)
S0 = SLICE(T, 0, 4, 12)
S1 = SLICE(T, 1, 1, 3)
C = CONCAT(S1, S1, 1)
";
    let mut f = Feeds::new();
    let vals: Vec<f64> = (0..64).map(|i| (i as f64 - 32.0) / 8.0).collect();
    f.insert("T".into(), Value::Triple(arr(&[16, 4], &vals)));
    f.insert(
        "IDS".into(),
        Value::I64(
            ArrayD::from_shape_vec(IxDyn(&[16]), (0..16).map(|i| (15 - i) as i64).collect())
                .unwrap(),
        ),
    );
    let expected = jotnar::run_text(listing, &AsmOptions::new("."), &f).expect("interpreter");
    let outputs = ["G", "S0", "S1", "C"];
    let opts = CompileOptions {
        target: Target::NonFpu,
        outputs: outputs.iter().map(|s| s.to_string()).collect(),
        asm: AsmOptions::new("."),
        use_fp16: false,
    };
    let art = compile_program(listing, &opts, f.clone()).expect("compile threaded data movement");
    assert!(
        art.source.matches("#pragma omp parallel for").count() >= 4,
        "expected omp on GATHER/SLICE/CONCAT:\n{}",
        art.source
    );
    let dir = tempfile::tempdir().unwrap();
    let exe = build(&art.source, dir.path(), "nft2move", Target::NonFpu).expect("build");

    let mut argv: Vec<String> = Vec::new();
    let t = match f.get("T").unwrap() {
        Value::Triple(t) => t,
        _ => unreachable!(),
    };
    argv.extend(write_planes(dir.path(), "T", t));
    let ids_path = dir.path().join("IDS.bin");
    let mut bytes = Vec::new();
    for v in (0..16).rev() {
        bytes.extend_from_slice(&(v as i64).to_le_bytes());
    }
    fs::write(&ids_path, bytes).unwrap();
    argv.push(ids_path.to_string_lossy().into_owned());
    for name in outputs {
        for comp in ["s", "e", "m", "z"] {
            argv.push(
                dir.path()
                    .join(format!("{name}_{comp}.bin"))
                    .to_string_lossy()
                    .into_owned(),
            );
        }
    }
    let status = Command::new(&exe).args(&argv).status().expect("run");
    assert!(status.success());

    for (name, shape) in [
        ("G", &[16usize, 4][..]),
        ("S0", &[8, 4][..]),
        ("S1", &[16, 2][..]),
        ("C", &[16, 4][..]),
    ] {
        let got = read_planes(dir.path(), name, shape);
        let want = match expected.get(name).unwrap() {
            Value::Triple(t) => t,
            _ => unreachable!(),
        };
        assert_eq!(&got.s, &want.s, "{name} sign");
        assert_eq!(&got.e, &want.e, "{name} exponent");
        assert_eq!(
            got.m.as_ref().expect("T2 output must keep the mantissa"),
            want.m
                .as_ref()
                .expect("T2 reference must keep the mantissa"),
            "{name} mantissa"
        );
        assert_eq!(&got.z, &want.z, "{name} zero");
    }
}

#[test]
fn invalid_threads_is_a_typed_error() {
    let listing = "CONFIG t2 24\nCONFIG threads 0\nIN A AS T:HW\nOUT = MUL(A, A)\n";
    let opts = CompileOptions {
        target: Target::NonFpu,
        outputs: vec!["OUT".into()],
        asm: AsmOptions::new("."),
        use_fp16: false,
    };
    let err = compile_program(listing, &opts, single_feed()).expect_err("threads 0 must refuse");
    assert!(err.to_string().contains("threads"), "{err}");
}

#[test]
fn nonfpu_t2_gather_preserves_all_four_planes() {
    let listing = "\
CONFIG t2 24
IN T
IN IDS
OUT = GATHER(T, IDS)
";
    let mut f = Feeds::new();
    f.insert(
        "T".into(),
        Value::Triple(arr(&[3, 2], &[0.5, -1.25, 2.0, -0.75, 3.5, 0.125])),
    );
    f.insert(
        "IDS".into(),
        Value::I64(ArrayD::from_shape_vec(IxDyn(&[2]), vec![2i64, 0]).unwrap()),
    );
    let expected = jotnar::run_text(listing, &AsmOptions::new("."), &f).expect("interpreter");
    let opts = CompileOptions {
        target: Target::NonFpu,
        outputs: vec!["OUT".into()],
        asm: AsmOptions::new("."),
        use_fp16: false,
    };
    let art = compile_program(listing, &opts, f.clone()).expect("compile T2 GATHER");
    let dir = tempfile::tempdir().unwrap();
    let exe = build(&art.source, dir.path(), "nft2gather", Target::NonFpu).expect("build");

    let mut argv: Vec<String> = Vec::new();
    let t = match f.get("T").unwrap() {
        Value::Triple(t) => t,
        _ => unreachable!(),
    };
    argv.extend(write_planes(dir.path(), "T", t));
    let ids = dir.path().join("IDS.bin");
    let mut bytes = Vec::new();
    for v in [2i64, 0] {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    fs::write(&ids, bytes).unwrap();
    argv.push(ids.to_string_lossy().into_owned());
    for comp in ["s", "e", "m", "z"] {
        argv.push(
            dir.path()
                .join(format!("OUT_{comp}.bin"))
                .to_string_lossy()
                .into_owned(),
        );
    }
    let status = Command::new(&exe).args(&argv).status().expect("run");
    assert!(status.success());

    let got = read_planes(dir.path(), "OUT", &[2, 2]);
    let want = match expected.get("OUT").unwrap() {
        Value::Triple(t) => t,
        _ => unreachable!(),
    };
    assert_eq!(&got.s, &want.s, "sign");
    assert_eq!(&got.e, &want.e, "exponent");
    assert_eq!(
        got.m.as_ref().expect("T2 output must keep the mantissa"),
        want.m
            .as_ref()
            .expect("T2 reference must keep the mantissa"),
        "mantissa"
    );
    assert_eq!(&got.z, &want.z, "zero");
}

const T2_SELECTION: &str = "\
CONFIG t2 24
IN X
IN Y
IN MASK
IN CODES
CONST ONE AS T2:[2,3] = 1.0
Y1 = MUL(X, ONE)
G = GT(X, Y)
S = SELECT(MASK, X, Y)
IDX = T2IDX(X, CODES)
";

fn pack_code(t: &Triple, i: usize) -> i64 {
    let m = t.m.as_ref().expect("t2");
    (((t.s.as_slice().unwrap()[i] as i64) & 0xFF) << 57)
        | (((t.e.as_slice().unwrap()[i] as i64) & 0xFFFF) << 41)
        | (((m.as_slice().unwrap()[i] as i64) & 0xFFFF_FFFF) << 9)
        | ((t.z.as_slice().unwrap()[i] as i64) & 1)
}

fn write_i64_input(dir: &Path, name: &str, values: &[i64]) -> String {
    let p = dir.join(format!("{name}.bin"));
    let mut bytes = Vec::new();
    for v in values {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    fs::write(&p, bytes).unwrap();
    p.to_string_lossy().into_owned()
}

fn read_i64_output(dir: &Path, name: &str) -> Vec<i64> {
    let bytes = fs::read(dir.join(format!("{name}.bin"))).unwrap();
    bytes
        .chunks_exact(8)
        .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

#[test]
fn nonfpu_t2_selection_matches_interpreter() {
    let mut f = Feeds::new();
    let x = arr(&[2, 3], &[0.5, 0.0, 2.0, -0.75, 3.5, 0.125]);
    let y = arr(&[2, 3], &[-0.25, 0.0, -1.0, -4.0, 0.5, -2.0]);
    let codes: Vec<i64> = (0..6).map(|i| pack_code(&x, i)).collect();
    f.insert("X".into(), Value::Triple(x.clone()));
    f.insert("Y".into(), Value::Triple(y.clone()));
    f.insert(
        "MASK".into(),
        Value::I64(ArrayD::from_shape_vec(IxDyn(&[2, 3]), vec![1, 0, 1, 0, 1, 0]).unwrap()),
    );
    f.insert(
        "CODES".into(),
        Value::I64(ArrayD::from_shape_vec(IxDyn(&[6]), codes.clone()).unwrap()),
    );

    let expected = jotnar::run_text(T2_SELECTION, &AsmOptions::new("."), &f).expect("interpreter");
    let opts = CompileOptions {
        target: Target::NonFpu,
        outputs: vec!["Y1".into(), "G".into(), "S".into(), "IDX".into()],
        asm: AsmOptions::new("."),
        use_fp16: false,
    };
    let art = compile_program(T2_SELECTION, &opts, f.clone()).expect("compile nonfpu t2 selection");
    let dir = tempfile::tempdir().unwrap();
    let exe = build(&art.source, dir.path(), "nft2sel", Target::NonFpu).expect("build");

    let mut argv: Vec<String> = Vec::new();
    argv.extend(write_planes(dir.path(), "X", &x));
    argv.extend(write_planes(dir.path(), "Y", &y));
    argv.push(write_i64_input(dir.path(), "MASK", &[1, 0, 1, 0, 1, 0]));
    argv.push(write_i64_input(dir.path(), "CODES", &codes));
    for comp in ["s", "e", "m", "z"] {
        argv.push(
            dir.path()
                .join(format!("Y1_{comp}.bin"))
                .to_string_lossy()
                .into_owned(),
        );
    }
    argv.push(dir.path().join("G.bin").to_string_lossy().into_owned());
    for comp in ["s", "e", "m", "z"] {
        argv.push(
            dir.path()
                .join(format!("S_{comp}.bin"))
                .to_string_lossy()
                .into_owned(),
        );
    }
    argv.push(dir.path().join("IDX.bin").to_string_lossy().into_owned());

    let status = Command::new(&exe).args(&argv).status().expect("run");
    assert!(status.success());

    for name in ["Y1", "S"] {
        let got = read_planes(dir.path(), name, &[2, 3]);
        let want = match expected.get(name).unwrap() {
            Value::Triple(t) => t,
            _ => unreachable!(),
        };
        assert_eq!(&got.s, &want.s, "{name} sign");
        assert_eq!(&got.e, &want.e, "{name} exponent");
        assert_eq!(
            got.m.as_ref().unwrap(),
            want.m.as_ref().unwrap(),
            "{name} mantissa"
        );
        assert_eq!(&got.z, &want.z, "{name} zero");
    }

    let g = read_i64_output(dir.path(), "G");
    let g_want: Vec<i64> = match expected.get("G").unwrap() {
        Value::I64(a) => a.iter().copied().collect(),
        Value::Bool(a) => a.iter().map(|b| *b as i64).collect(),
        _ => unreachable!(),
    };
    assert_eq!(g, g_want, "GT");

    let idx = read_i64_output(dir.path(), "IDX");
    let idx_want: Vec<i64> = match expected.get("IDX").unwrap() {
        Value::I64(a) => a.iter().copied().collect(),
        _ => unreachable!(),
    };
    assert_eq!(idx, idx_want, "T2IDX");
}

const T2_GATHER_MISS: &str = "\
CONFIG t2 24
IN X
IN CODES
IN TABLE
IDX = T2IDX(X, CODES)
OUT = GATHER(TABLE, IDX)
";

const T2_GATHER_MISS_THREADS: &str = "\
CONFIG t2 24
CONFIG threads 4
IN X
IN CODES
IN TABLE
IDX = T2IDX(X, CODES)
OUT = GATHER(TABLE, IDX)
";

fn gather_refusal(listing: &str, exe_name: &str) {
    let x = arr(&[2, 3], &[0.5, -1.25, 2.0, -0.75, 3.5, 0.125]);
    let mut codes: Vec<i64> = (0..6).map(|i| pack_code(&x, i)).collect();
    codes.remove(2); // x[2] is absent from the table
    let table = arr(&[6, 1], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);

    let mut f = Feeds::new();
    f.insert("X".into(), Value::Triple(x.clone()));
    f.insert(
        "CODES".into(),
        Value::I64(ArrayD::from_shape_vec(IxDyn(&[5]), codes.clone()).unwrap()),
    );
    f.insert("TABLE".into(), Value::Triple(table.clone()));

    // The interpreter refuses the negative index from T2IDX's -1 sentinel.
    let err = jotnar::run_text(listing, &AsmOptions::new("."), &f).unwrap_err();
    assert!(
        format!("{err:?}").contains("ids out of range"),
        "unexpected interpreter error: {err:?}"
    );

    // The emitted nonfpu C must refuse the same -1 instead of reading before
    // the table.
    let opts = CompileOptions {
        target: Target::NonFpu,
        outputs: vec!["OUT".into()],
        asm: AsmOptions::new("."),
        use_fp16: false,
    };
    let art = compile_program(listing, &opts, f).expect("compile nonfpu gather");
    let dir = tempfile::tempdir().unwrap();
    let exe = build(&art.source, dir.path(), exe_name, Target::NonFpu).expect("build");

    let mut argv: Vec<String> = Vec::new();
    argv.extend(write_planes(dir.path(), "X", &x));
    argv.push(write_i64_input(dir.path(), "CODES", &codes));
    argv.extend(write_planes(dir.path(), "TABLE", &table));
    for comp in ["s", "e", "m", "z"] {
        argv.push(
            dir.path()
                .join(format!("OUT_{comp}.bin"))
                .to_string_lossy()
                .into_owned(),
        );
    }

    let out = Command::new(&exe).args(&argv).output().expect("run");
    assert_eq!(
        out.status.code(),
        Some(3),
        "negative GATHER index must exit 3, got {:?}: {}",
        out.status.code(),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        !dir.path().join("OUT_s.bin").exists()
            && !dir.path().join("OUT_e.bin").exists()
            && !dir.path().join("OUT_m.bin").exists()
            && !dir.path().join("OUT_z.bin").exists(),
        "a refused GATHER must not write any plane of an output row"
    );
}

#[test]
fn nonfpu_t2_gather_refuses_a_missing_code() {
    gather_refusal(T2_GATHER_MISS, "nft2gather");
}

#[test]
fn nonfpu_t2_gather_refuses_a_missing_code_with_threads() {
    gather_refusal(T2_GATHER_MISS_THREADS, "nft2gather_t");
}

#[test]
fn codec_fast_paths_match_the_128_bit_reference() {
    // `nf_from_fixed` now uses one lzcnt and `nf_t2_from_fixed` takes a
    // 64-bit divide when the numerator fits. Both must agree with the
    // original branchy / 128-bit bodies for every input. The differential
    // harness is appended to a real emitted T2 runtime, so it exercises the
    // generated functions and the real tables, not a Rust reimplementation.
    let listing = "CONFIG t2 24\nIN A AS T:[1,1]\nOUT = ADD(A, A)\n";
    let mut f = Feeds::new();
    f.insert("A".into(), Value::Triple(arr(&[1, 1], &[0.5])));
    let opts = CompileOptions {
        target: Target::NonFpu,
        outputs: vec!["OUT".into()],
        asm: AsmOptions::new("."),
        use_fp16: false,
    };
    let art = compile_program(listing, &opts, f).expect("compile T2 runtime");
    assert!(art.source.contains("static void nf_t2_from_fixed"));
    assert!(art.source.contains("static void nf_from_fixed"));
    let src = art.source.replacen("int main(", "int artifact_main(", 1);
    assert_ne!(src, art.source, "emitted main not found");

    let harness = r#"
#include <stdio.h>

static void nf_from_fixed_ref(int64_t q, int m, int8_t *s, int32_t *e, uint8_t *z) {
  *z = (q == 0);
  *s = (q > 0) ? 1 : -1;
  uint64_t a = (q >= 0) ? (uint64_t)q : (uint64_t)(-(q + 1)) + 1u;
  int bl = 0; uint64_t x = a;
  if (x >> 32) { bl += 32; x >>= 32; }
  if (x >> 16) { bl += 16; x >>= 16; }
  if (x >> 8) { bl += 8; x >>= 8; }
  if (x >> 4) { bl += 4; x >>= 4; }
  if (x >> 2) { bl += 2; x >>= 2; }
  if (x >> 1) { bl += 1; }
  bl += (a != 0);
  int shift = bl - 15;
  uint64_t mant = (shift >= 0) ? ((shift > 0) ? (a >> shift) : a)
                               : (a << (-shift));
  int t = shift + 14 - NF_FIXED_F;
  int idx = t + 64;
  if (idx < 0) idx = 0;
  if (idx > 192) idx = 192;
  int64_t fi = (int64_t)mant - 16384;
  if (fi < 0) fi = 0;
  if (fi > 16383) fi = 16383;
  int64_t ev = (int64_t)m + NF_COARSE[idx] + NF_FINE[fi];
  if (ev < 0) ev = 0;
  if (ev > 65535) ev = 65535;
  *e = (int32_t)ev;
}

static void nf_t2_from_fixed_ref(int64_t q, int m0, int8_t *s, int32_t *e,
                                 int32_t *m, uint8_t *z) {
  if (q == 0) { *z = 1; *s = 1; *e = 32768; *m = 0; return; }
  *z = 0; *s = (q > 0) ? 1 : -1;
  uint64_t a = (q >= 0) ? (uint64_t)q : (uint64_t)(-(q + 1)) + 1u;
  int bl = 0; uint64_t x = a;
  if (x >> 32) { bl += 32; x >>= 32; }
  if (x >> 16) { bl += 16; x >>= 16; }
  if (x >> 8) { bl += 8; x >>= 8; }
  if (x >> 4) { bl += 4; x >>= 4; }
  if (x >> 2) { bl += 2; x >>= 2; }
  if (x >> 1) { bl += 1; }
  bl += (a != 0);
  int shift = bl - 15;
  uint64_t mant = (shift >= 0) ? ((shift > 0) ? (a >> shift) : a) : (a << (-shift));
  int t = shift + 14 - NF_FIXED_F;
  int idx = t + 64; if (idx < 0) idx = 0; if (idx > 192) idx = 192;
  int64_t fi = (int64_t)mant - 16384; if (fi < 0) fi = 0; if (fi > 16383) fi = 16383;
  int64_t ev = (int64_t)m0 + NF_COARSE[idx] + NF_FINE[fi];
  if (ev < 0) ev = 0; if (ev > 65535) ev = 65535;
  *e = (int32_t)ev;
  int64_t base = nf_t2_base((int)((int64_t)m0 - ev));
  if (base == 0) { *m = 0; return; }
  __int128 num = ((__int128)a) << NF_T2_M;
  __int128 ratio = (num + base / 2) / base;
  __int128 mm = ratio - NF_T2_SCALE;
  if (mm < -NF_T2_HALF) mm = -NF_T2_HALF;
  if (mm > NF_T2_HALF - 1) mm = NF_T2_HALF - 1;
  *m = (int32_t)mm;
}

static int check(int64_t q, int m0) {
  int8_t s1, s2; int32_t e1, e2, m1, m2; uint8_t z1, z2;
  nf_from_fixed(q, m0, &s1, &e1, &z1);
  nf_from_fixed_ref(q, m0, &s2, &e2, &z2);
  if (s1 != s2 || e1 != e2 || z1 != z2) {
    printf("nf_from_fixed mismatch q=%lld m0=%d: (%d,%d,%d) vs (%d,%d,%d)\n",
           (long long)q, m0, s1, e1, z1, s2, e2, z2);
    return 1;
  }
  nf_t2_from_fixed(q, m0, &s1, &e1, &m1, &z1);
  nf_t2_from_fixed_ref(q, m0, &s2, &e2, &m2, &z2);
  if (s1 != s2 || e1 != e2 || m1 != m2 || z1 != z2) {
    printf("nf_t2_from_fixed mismatch q=%lld m0=%d: (%d,%d,%d,%d) vs (%d,%d,%d,%d)\n",
           (long long)q, m0, s1, e1, m1, z1, s2, e2, m2, z2);
    return 1;
  }
  return 0;
}

int main(void) {
  uint64_t st = 0x243f6a8885a308d3ULL;
  for (long i = 0; i < 20000000; ++i) {
    st = st * 6364136223846793005ULL + 1442695040888963407ULL;
    int64_t q = (int64_t)st;
    int m0 = (int)((st >> 33) % 200001) - 100000;
    if (check(q, m0)) return 1;
  }
  /* Targeted fast-path sweep: full-width random q almost never satisfies
     a < 2^39, so exercise the 64-bit branch directly. */
  uint64_t st2 = 0x9e3779b97f4a7c15ULL;
  for (long i = 0; i < 2000000; ++i) {
    st2 = st2 * 6364136223846793005ULL + 1442695040888963407ULL;
    int64_t mag = (int64_t)((st2 >> 1) % (1ULL << 39));
    int64_t q = (st2 & 1) ? mag : -mag;
    int m0 = (int)((st2 >> 40) % 200001) - 100000;
    if (check(q, m0)) return 1;
  }
  int64_t qs[] = {0, 1, -1, 2, -2, (int64_t)((1ULL << 39) - 1),
                  (int64_t)(1ULL << 39), (int64_t)((1ULL << 39) + 1),
                  (int64_t)(1ULL << 62), (int64_t)((1ULL << 63) - 1),
                  -(int64_t)((1ULL << 63) - 1), (int64_t)(1ULL << 63)};
  int m0s[] = {-200000, -100000, -1, 0, 1, 32767, 32768, 32769, 65535,
               100000, 200000};
  for (unsigned i = 0; i < sizeof(qs) / sizeof(qs[0]); ++i)
    for (unsigned j = 0; j < sizeof(m0s) / sizeof(m0s[0]); ++j)
      if (check(qs[i], m0s[j])) return 1;
  return 0;
}
"#;
    let full = format!("{src}\n{harness}");
    let dir = tempfile::tempdir().unwrap();
    let exe =
        build(&full, dir.path(), "nft2codec", Target::NonFpu).expect("build codec differential");
    let out = Command::new(&exe).output().expect("run codec differential");
    assert!(
        out.status.success(),
        "codec differential failed: {}",
        String::from_utf8_lossy(&out.stdout)
    );
}

#[test]
fn threads_small_m_and_many_rows_preserve_t2_matmul() {
    // m=1 must partition flattened output elements; m >= threads keeps the
    // row partition. Both paths must match the interpreter on all four planes.
    let listing = "\
CONFIG t2 24
CONFIG threads 4
IN A AS T:[1,8]
IN B AS T:[8,16]
IN C AS T:[8,8]
IN D AS T:[8,16]
R1 = MATMUL(A, B)
R2 = MATMUL(C, D)
";
    let mut f = Feeds::new();
    let a: Vec<f64> = (0..8).map(|i| (i as f64 - 4.0) / 4.0).collect();
    let b: Vec<f64> = (0..128).map(|i| ((i % 7) as f64 - 3.0) / 4.0).collect();
    let c: Vec<f64> = (0..64).map(|i| ((i % 5) as f64 - 2.0) / 3.0).collect();
    let d: Vec<f64> = (0..128).map(|i| ((i % 9) as f64 - 4.0) / 8.0).collect();
    f.insert("A".into(), Value::Triple(arr(&[1, 8], &a)));
    f.insert("B".into(), Value::Triple(arr(&[8, 16], &b)));
    f.insert("C".into(), Value::Triple(arr(&[8, 8], &c)));
    f.insert("D".into(), Value::Triple(arr(&[8, 16], &d)));
    let expected = jotnar::run_text(listing, &AsmOptions::new("."), &f).expect("interpreter");
    let outputs = ["R1", "R2"];
    let opts = CompileOptions {
        target: Target::NonFpu,
        outputs: outputs.iter().map(|s| s.to_string()).collect(),
        asm: AsmOptions::new("."),
        use_fp16: false,
    };
    let art = compile_program(listing, &opts, f.clone()).expect("compile threaded matmul");
    assert!(
        art.source.contains("for (int64_t w_o = 0; w_o <"),
        "small-m arm missing:\n{}",
        art.source
    );
    assert!(
        art.source.contains("for (int64_t w_i = 0; w_i < 8; ++w_i)"),
        "many-row arm missing:\n{}",
        art.source
    );
    let dir = tempfile::tempdir().unwrap();
    let exe = build(&art.source, dir.path(), "nft2mm", Target::NonFpu).expect("build");
    let mut argv: Vec<String> = Vec::new();
    for name in ["A", "B", "C", "D"] {
        let t = match f.get(name).unwrap() {
            Value::Triple(t) => t,
            _ => unreachable!(),
        };
        argv.extend(write_planes(dir.path(), name, t));
    }
    for name in outputs {
        for comp in ["s", "e", "m", "z"] {
            argv.push(
                dir.path()
                    .join(format!("{name}_{comp}.bin"))
                    .to_string_lossy()
                    .into_owned(),
            );
        }
    }
    assert!(Command::new(&exe).args(&argv).status().unwrap().success());
    for (name, shape) in [("R1", &[1usize, 16][..]), ("R2", &[8, 16][..])] {
        let got = read_planes(dir.path(), name, shape);
        let want = match expected.get(name).unwrap() {
            Value::Triple(t) => t,
            _ => unreachable!(),
        };
        assert_eq!(&got.s, &want.s, "{name} sign");
        assert_eq!(&got.e, &want.e, "{name} exponent");
        assert_eq!(
            got.m.as_ref().expect("T2 output must keep the mantissa"),
            want.m
                .as_ref()
                .expect("T2 reference must keep the mantissa"),
            "{name} mantissa"
        );
        assert_eq!(&got.z, &want.z, "{name} zero");
    }
}

#[test]
fn threads_preserve_t2_elementwise_and_softmax() {
    // The elementwise loops and the two independent softmax passes get an omp
    // prefix at 256 elements. Every element is independent, so the planes must
    // still be byte-identical to the interpreter.
    let listing = "\
CONFIG t2 24
CONFIG threads 4
IN A AS T:[1,256]
IN B AS T:[1,256]
M = MUL(A, B)
S = ADD(A, B)
D = DIV(A, B)
G = GELU(A)
U = SILU(A)
SM = SOFTMAX(A)
";
    let mut f = Feeds::new();
    let a: Vec<f64> = (0..256).map(|i| ((i % 17) as f64 - 8.0) / 8.0).collect();
    let b: Vec<f64> = (0..256).map(|i| ((i % 13) as f64 + 1.0) / 8.0).collect();
    f.insert("A".into(), Value::Triple(arr(&[1, 256], &a)));
    f.insert("B".into(), Value::Triple(arr(&[1, 256], &b)));
    let expected = jotnar::run_text(listing, &AsmOptions::new("."), &f).expect("interpreter");
    let outputs = ["M", "S", "D", "G", "U", "SM"];
    let opts = CompileOptions {
        target: Target::NonFpu,
        outputs: outputs.iter().map(|s| s.to_string()).collect(),
        asm: AsmOptions::new("."),
        use_fp16: false,
    };
    let art = compile_program(listing, &opts, f.clone()).expect("compile threaded elementwise");
    assert!(
        art.source.matches("#pragma omp parallel for").count() >= 6,
        "expected omp on elementwise and softmax:\n{}",
        art.source
    );
    let dir = tempfile::tempdir().unwrap();
    let exe = build(&art.source, dir.path(), "nft2ew", Target::NonFpu).expect("build");
    let mut argv: Vec<String> = Vec::new();
    for name in ["A", "B"] {
        let t = match f.get(name).unwrap() {
            Value::Triple(t) => t,
            _ => unreachable!(),
        };
        argv.extend(write_planes(dir.path(), name, t));
    }
    for name in outputs {
        for comp in ["s", "e", "m", "z"] {
            argv.push(
                dir.path()
                    .join(format!("{name}_{comp}.bin"))
                    .to_string_lossy()
                    .into_owned(),
            );
        }
    }
    assert!(Command::new(&exe).args(&argv).status().unwrap().success());
    for name in outputs {
        let got = read_planes(dir.path(), name, &[1, 256]);
        let want = match expected.get(name).unwrap() {
            Value::Triple(t) => t,
            _ => unreachable!(),
        };
        assert_eq!(&got.s, &want.s, "{name} sign");
        assert_eq!(&got.e, &want.e, "{name} exponent");
        assert_eq!(
            got.m.as_ref().expect("T2 output must keep the mantissa"),
            want.m
                .as_ref()
                .expect("T2 reference must keep the mantissa"),
            "{name} mantissa"
        );
        assert_eq!(&got.z, &want.z, "{name} zero");
    }
}

#[test]
fn shape_only_t2_payload_compiles() {
    // Emitting a T2 model used to require the full plane data even though
    // compile_program only reads shapes. Canonical-zero T2 streams are enough;
    // no data is fabricated from the payload.
    let listing = "CONFIG t2 24\nIN A AS T:[2,2]\nOUT = ADD(A, A)\n";
    let payload = feeds_from_json_shapes(&json!({
        "streams": {"A": {"kind": "T2", "shape": [2, 2]}}
    }))
    .expect("shape-only T2");
    let opts = CompileOptions {
        target: Target::NonFpu,
        outputs: vec!["OUT".into()],
        asm: AsmOptions::new("."),
        use_fp16: false,
    };
    let art = compile_program(listing, &opts, payload).expect("compile from shapes");
    assert!(art.source.contains("nf_t2_add"), "T2 emitter did not run");
}

fn triple_ref<'a>(feeds: &'a Feeds, name: &str) -> &'a Triple {
    match feeds.get(name).unwrap() {
        Value::Triple(t) => t,
        other => panic!("expected Triple for {name}, got {other:?}"),
    }
}

fn same_planes(a: &Triple, b: &Triple) -> bool {
    a.s == b.s && a.e == b.e && a.m == b.m && a.z == b.z
}

#[test]
fn bridge_f_clamp_is_explicit_in_t2() {
    // The effective bridge is max(bridge_f, M, 24). At or below the clamp the
    // knob is inert; above it the fixed bridge changes and T2 results change.
    let listing =
        "CONFIG t2 24\nCONFIG bridge_f 24\nIN A AS T:[2]\nIN B AS T:[2]\nOUT = ADD(A, B)\n";
    let mut f = Feeds::new();
    f.insert("A".into(), Value::Triple(arr(&[2], &[0.5, 1.0])));
    f.insert("B".into(), Value::Triple(arr(&[2], &[0.25, 0.5])));
    let narrow = listing.replace("CONFIG bridge_f 24", "CONFIG bridge_f 18");
    let high = listing.replace("CONFIG bridge_f 24", "CONFIG bridge_f 40");
    let wide = jotnar::run_text(listing, &AsmOptions::new("."), &f).expect("wide");
    let narrow = jotnar::run_text(&narrow, &AsmOptions::new("."), &f).expect("narrow");
    let high = jotnar::run_text(&high, &AsmOptions::new("."), &f).expect("high");
    assert!(
        same_planes(triple_ref(&wide, "OUT"), triple_ref(&narrow, "OUT")),
        "bridge_f 18 vs 24 must be inert (both clamp to 24)"
    );
    assert!(
        !same_planes(triple_ref(&wide, "OUT"), triple_ref(&high, "OUT")),
        "bridge_f 40 must change the T2 result"
    );
}

#[test]
fn concat_axis_zero_matches_interpreter() {
    // Axis 0 with differing rows: the T2 reference and the C/NonFpu emitter
    // must agree on the [3,3] result, including the mantissa plane.
    let listing = "CONFIG t2 24\nIN A AS T:[2,3]\nIN B AS T:[1,3]\nC = CONCAT(A, B, 0)\n";
    let mut f = Feeds::new();
    f.insert(
        "A".into(),
        Value::Triple(arr(&[2, 3], &[0.5, -1.25, 2.0, -0.75, 3.5, 0.125])),
    );
    f.insert("B".into(), Value::Triple(arr(&[1, 3], &[0.25, 0.75, -1.5])));
    let expected = jotnar::run_text(listing, &AsmOptions::new("."), &f).expect("interpreter");
    let opts = CompileOptions {
        target: Target::NonFpu,
        outputs: vec!["C".into()],
        asm: AsmOptions::new("."),
        use_fp16: false,
    };
    let art = compile_program(listing, &opts, f.clone()).expect("compile axis 0");
    let dir = tempfile::tempdir().unwrap();
    let exe = build(&art.source, dir.path(), "nft2c0", Target::NonFpu).expect("build");
    let mut argv: Vec<String> = Vec::new();
    for name in ["A", "B"] {
        let t = match f.get(name).unwrap() {
            Value::Triple(t) => t,
            _ => unreachable!(),
        };
        argv.extend(write_planes(dir.path(), name, t));
    }
    for comp in ["s", "e", "m", "z"] {
        argv.push(
            dir.path()
                .join(format!("C_{comp}.bin"))
                .to_string_lossy()
                .into_owned(),
        );
    }
    assert!(Command::new(&exe).args(&argv).status().unwrap().success());
    let got = read_planes(dir.path(), "C", &[3, 3]);
    let want = match expected.get("C").unwrap() {
        Value::Triple(t) => t,
        _ => unreachable!(),
    };
    assert_eq!(&got.s, &want.s, "sign");
    assert_eq!(&got.e, &want.e, "exponent");
    assert_eq!(
        got.m.as_ref().expect("T2 output must keep the mantissa"),
        want.m
            .as_ref()
            .expect("T2 reference must keep the mantissa"),
        "mantissa"
    );
    assert_eq!(&got.z, &want.z, "zero");
}
