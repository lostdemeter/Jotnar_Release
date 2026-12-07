//! `jotnar-fit`: fit a listing's parameter streams with Jotnar's own
//! reverse-mode gradients. Adam is applied on the host over the payload; the
//! forward pass, the loss and every gradient come from the interpreter.
//!
//! Usage:
//!   jotnar-fit --listing loop.asm --train train.json --val val.json \
//!              --params W1,B1,W2,B2,W3,B3 --steps 300 --lr 0.002 --out DIR

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use jotnar::asm::AsmOptions;
use jotnar::payload;
use jotnar::value::Value;
use ndarray::{ArrayD, Zip};

type Feeds = BTreeMap<String, Value>;

fn arg(name: &str) -> Option<String> {
    let a: Vec<String> = std::env::args().collect();
    a.iter()
        .position(|x| x == name)
        .and_then(|i| a.get(i + 1))
        .cloned()
}

fn f64s(v: &Value) -> Option<&ArrayD<f64>> {
    match v {
        Value::F64(a) => Some(a),
        _ => None,
    }
}

fn with_params(mut base: Feeds, trained: &Feeds, params: &[String]) -> Feeds {
    for p in params {
        if let Some(v) = trained.get(p) {
            base.insert(p.clone(), v.clone());
        }
    }
    base
}

fn loss(text: &str, opts: &AsmOptions, feeds: &Feeds) -> f64 {
    let out = jotnar::run_text(text, opts, feeds).expect("forward");
    let n = match feeds.get("T") {
        Some(Value::F64(t)) => t.len() as f64,
        _ => 1.0,
    };
    match out.get("L") {
        Some(Value::F64(l)) => l.iter().sum::<f64>() / n,
        other => panic!("no L: {other:?}"),
    }
}

struct Adam {
    m: BTreeMap<String, ArrayD<f64>>,
    v: BTreeMap<String, ArrayD<f64>>,
    t: usize,
    lr: f64,
}

impl Adam {
    fn new(lr: f64) -> Self {
        Adam {
            m: BTreeMap::new(),
            v: BTreeMap::new(),
            t: 0,
            lr,
        }
    }

    fn step(&mut self, payload: &mut Feeds, g: &BTreeMap<String, Value>) {
        self.t += 1;
        let b1 = 0.9f64;
        let b2 = 0.999f64;
        let t = self.t as f64;
        let mh = 1.0 - b1.powf(t);
        let vh = 1.0 - b2.powf(t);
        for (name, gv) in g {
            let ga = match f64s(gv) {
                Some(a) => a,
                None => continue,
            };
            let m = self
                .m
                .entry(name.clone())
                .or_insert_with(|| ArrayD::zeros(ga.raw_dim()));
            let v = self
                .v
                .entry(name.clone())
                .or_insert_with(|| ArrayD::zeros(ga.raw_dim()));
            Zip::from(&mut *m)
                .and(ga)
                .for_each(|m, g| *m = b1 * *m + (1.0 - b1) * g);
            Zip::from(&mut *v)
                .and(ga)
                .for_each(|v, g| *v = b2 * *v + (1.0 - b2) * g * g);
            if let Some(Value::F64(p)) = payload.get_mut(name) {
                Zip::from(p).and(&*m).and(&*v).for_each(|p, m, v| {
                    *p -= self.lr * (m / mh) / ((v / vh).sqrt() + 1e-8);
                });
            }
        }
    }
}

/// Build Feeds from a directory of 4-byte LE f32 files named after the
/// listing's IN streams; shapes come from a shapes payload.
fn load_dir(dir: &str, shapes_path: &str, listing: &str) -> Feeds {
    use ndarray::ArrayD;
    let mut base = payload::read_payload_shapes(Path::new(shapes_path)).expect("shapes");
    let ins: Vec<String> = listing
        .lines()
        .filter_map(|l| l.strip_prefix("IN "))
        .map(|r| r.split_whitespace().next().unwrap_or("").to_string())
        .collect();
    for name in ins {
        let raw = std::fs::read(format!("{dir}/{name}.f32"))
            .unwrap_or_else(|e| panic!("{dir}/{name}.f32: {e}"));
        let data: Vec<f64> = raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f64)
            .collect();
        let shape = match base.get(&name) {
            Some(Value::F64(a)) => a.shape().to_vec(),
            Some(Value::Shape(_, s)) => s.clone(),
            other => panic!("shape for {name}: {other:?}"),
        };
        let a = ArrayD::from_shape_vec(ndarray::IxDyn(&shape), data).expect("shape/data");
        base.insert(name, Value::F64(a));
    }
    base
}

fn main() {
    let listing = arg("--listing").expect("--listing");
    let trainp = arg("--train").unwrap_or_default();
    let valp = arg("--val").unwrap_or_default();
    let params: Vec<String> = arg("--params")
        .expect("--params")
        .split(',')
        .map(|s| s.trim().to_string())
        .collect();
    let steps: usize = arg("--steps")
        .unwrap_or_else(|| "300".into())
        .parse()
        .unwrap();
    let lr: f64 = arg("--lr")
        .unwrap_or_else(|| "0.002".into())
        .parse()
        .unwrap();
    let outdir = arg("--out").unwrap_or_else(|| ".".into());

    let text = std::fs::read_to_string(&listing).expect("read listing");
    let opts = AsmOptions::new(PathBuf::from("."));
    let mut train = if arg("--inputs").is_some() {
        load_dir(
            &arg("--inputs").unwrap(),
            &arg("--shapes").expect("--shapes"),
            &text,
        )
    } else {
        payload::read_payload(Path::new(&trainp)).expect("train payload")
    };
    let val = if arg("--val-inputs").is_some() {
        load_dir(
            &arg("--val-inputs").unwrap(),
            &arg("--shapes").expect("--shapes"),
            &text,
        )
    } else {
        payload::read_payload(Path::new(&valp)).expect("val payload")
    };

    let val_now = |train: &Feeds, val: &Feeds, params: &[String]| {
        loss(&text, &opts, &with_params(val.clone(), train, params))
    };
    println!(
        "step 0  train {:.6}  val {:.6}",
        loss(&text, &opts, &train),
        val_now(&train, &val, &params)
    );
    let mut opt = Adam::new(lr);
    for step in 1..=steps {
        let g = jotnar::grad::grad(&text, &opts, &train, "L", &params).expect("grad");
        opt.step(&mut train, &g);
        if step % 25 == 0 || step == steps {
            println!(
                "step {step}  train {:.6}  val {:.6}",
                loss(&text, &opts, &train),
                val_now(&train, &val, &params)
            );
        }
    }

    std::fs::create_dir_all(&outdir).ok();
    for name in &params {
        if let Some(Value::F64(a)) = train.get(name) {
            let mut b = Vec::with_capacity(a.len() * 4);
            for v in a.iter() {
                b.extend_from_slice(&(*v as f32).to_le_bytes());
            }
            std::fs::write(format!("{outdir}/{name}.f32"), b).expect("write");
        }
    }
    println!("saved {} parameter streams to {outdir}", params.len());
}
