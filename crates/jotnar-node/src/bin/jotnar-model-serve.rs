//! Long-lived controller-side model serving loop.
//!
//! The server owns the causal checkpoint, tokenizer bytes, per-session K/V
//! histories, masks, decode policy, and an interactive fleet lease. It builds
//! content-addressed workload bundles and runs prefill/decode through the
//! generic `jotnar-workload` bundle/executor layer; executors still see one
//! listing plus payloads.
//!
//! Protocol: one JSON object per stdin line, one JSON response per stdout line.
//!
//!   {"op":"generate","session":"s1","prompt_hex":"...","decode":2}
//!   {"op":"generate","session":"s1","decode":2}
//!   {"op":"health"}
//!   {"op":"shutdown"}
//!
//! The cache is append-only to the checkpoint's max context. At the boundary
//! the server evicts by re-prefilling the last `context - 1` tokens and marks
//! the response `evicted`; it never pretends a sliding window is free.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::fs;
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{json, Value as Json};
use sha2::{Digest, Sha256};

use jotnar_node_tools::fleet::{
    controller_hostname, Fleet, JobClass, LeaseGuard, LeaseSpec, Reservation,
};
use jotnar_node_tools::workload::{
    run_bundle, ArtifactRef, Bundle, ExecutorEndpoint, FleetConfig, GpuStage, LoadedBundle,
    RunConfig, StageExecutor, StageRef, StageSpec,
};

const DEFAULT_CUDA: &str = "192.168.1.116:9997";
const DEFAULT_HIP: &str = "192.168.1.195:9997";
const BUNDLE_SCHEMA: &str = "jotnar.workload/1";

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn hex_decode(text: &str) -> Result<Vec<u8>, String> {
    if text.len() % 2 != 0 {
        return Err("hex string has an odd length".to_string());
    }
    let mut out = Vec::with_capacity(text.len() / 2);
    for pair in text.as_bytes().chunks(2) {
        let hi = (pair[0] as char)
            .to_digit(16)
            .ok_or_else(|| "bad hex digit".to_string())?;
        let lo = (pair[1] as char)
            .to_digit(16)
            .ok_or_else(|| "bad hex digit".to_string())?;
        out.push(((hi << 4) | lo) as u8);
    }
    Ok(out)
}

fn hex_encode(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        out.push_str(&format!("{byte:02x}"));
    }
    out
}

fn hex_encode_f32(values: &[f32]) -> String {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    hex_encode(&bytes)
}

#[derive(Clone, Debug)]
struct Tensor {
    shape: Vec<usize>,
    data: Vec<f32>,
}

impl Tensor {
    fn dim(&self, index: usize) -> usize {
        self.shape.get(index).copied().unwrap_or(1)
    }
}

struct Checkpoint {
    dir: PathBuf,
    config: Json,
    tensors: HashMap<String, Tensor>,
}

impl Checkpoint {
    fn load(dir: &Path) -> Result<Self, String> {
        let manifest_path = dir.join("manifest.json");
        let manifest: Json = serde_json::from_slice(
            &fs::read(&manifest_path)
                .map_err(|e| format!("read {}: {e}", manifest_path.display()))?,
        )
        .map_err(|e| format!("parse {}: {e}", manifest_path.display()))?;
        if manifest.get("schema").and_then(|x| x.as_str()) != Some("jotnar.model.checkpoint/1") {
            return Err("checkpoint schema is not jotnar.model.checkpoint/1".to_string());
        }
        let format = manifest
            .get("format")
            .cloned()
            .unwrap_or(json!({"version": 1, "dtype": "F32"}));
        if format.get("version").and_then(|x| x.as_u64()).unwrap_or(1) != 1 {
            return Err("checkpoint format version is not 1".to_string());
        }
        if format
            .get("dtype")
            .and_then(|x| x.as_str())
            .unwrap_or("F32")
            != "F32"
        {
            return Err("checkpoint dtype is not F32".to_string());
        }
        let config = manifest
            .get("config")
            .cloned()
            .ok_or("checkpoint has no config")?;
        let mut tensors = HashMap::new();
        let entries = manifest
            .get("tensors")
            .and_then(|x| x.as_object())
            .ok_or("checkpoint has no tensors")?;
        for (name, entry) in entries {
            let rel = entry
                .get("path")
                .and_then(|x| x.as_str())
                .ok_or_else(|| format!("tensor {name:?} has no path"))?;
            let dtype = entry.get("dtype").and_then(|x| x.as_str()).unwrap_or("F32");
            if dtype != "F32" {
                return Err(format!("tensor {name:?} is {dtype}, not F32"));
            }
            let path = dir.join(rel);
            let bytes = fs::read(&path).map_err(|e| format!("read {}: {e}", path.display()))?;
            let want = entry
                .get("sha256")
                .and_then(|x| x.as_str())
                .ok_or_else(|| format!("tensor {name:?} has no sha256"))?;
            let got = format!("{:x}", Sha256::digest(&bytes));
            if got != want {
                return Err(format!("tensor {name:?} hash mismatch"));
            }
            let shape: Vec<usize> = entry
                .get("shape")
                .and_then(|x| x.as_array())
                .ok_or_else(|| format!("tensor {name:?} has no shape"))?
                .iter()
                .map(|x| x.as_u64().unwrap_or(0) as usize)
                .collect();
            let expected: usize = shape.iter().product();
            if bytes.len() != expected * 4 {
                return Err(format!("tensor {name:?} has the wrong byte count"));
            }
            let data = bytes
                .chunks_exact(4)
                .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
                .collect();
            tensors.insert(name.clone(), Tensor { shape, data });
        }
        Ok(Self {
            dir: dir.to_path_buf(),
            config,
            tensors,
        })
    }

    fn blocks(&self) -> usize {
        self.config
            .get("blocks")
            .and_then(|x| x.as_u64())
            .unwrap_or(0) as usize
    }

    fn context(&self) -> usize {
        self.config
            .get("context")
            .and_then(|x| x.as_u64())
            .unwrap_or(0) as usize
    }

    fn d_model(&self) -> usize {
        self.config
            .get("d_model")
            .and_then(|x| x.as_u64())
            .unwrap_or(0) as usize
    }

    fn vocab(&self) -> usize {
        self.config
            .get("vocab")
            .and_then(|x| x.as_u64())
            .unwrap_or(0) as usize
    }

    fn causal(&self) -> bool {
        self.config
            .get("causal")
            .and_then(|x| x.as_bool())
            .unwrap_or(false)
    }

    fn tensor(&self, name: &str) -> Result<&Tensor, String> {
        self.tensors
            .get(name)
            .ok_or_else(|| format!("missing tensor {name:?}"))
    }

    fn block_tensor(&self, block: usize, name: &str) -> Result<&Tensor, String> {
        self.tensor(&format!("block{block}.{name}"))
    }
}

fn encode_x(checkpoint: &Checkpoint, tokens: &[u8]) -> Result<Vec<f32>, String> {
    let d = checkpoint.d_model();
    let embedding = checkpoint.tensor("embedding")?;
    let position = checkpoint.tensor("position_embedding")?;
    if embedding.dim(1) != d || position.dim(1) != d {
        return Err("embedding/position width does not match d_model".to_string());
    }
    let mut out = vec![0.0f32; tokens.len() * d];
    for (row, token) in tokens.iter().enumerate() {
        let token = *token as usize;
        for col in 0..d {
            out[row * d + col] = embedding.data[token * d + col] + position.data[row * d + col];
        }
    }
    Ok(out)
}

fn encode_token(checkpoint: &Checkpoint, token: u8, position: usize) -> Result<Vec<f32>, String> {
    let d = checkpoint.d_model();
    let embedding = checkpoint.tensor("embedding")?;
    let pos = checkpoint.tensor("position_embedding")?;
    if position >= pos.dim(0) {
        return Err(format!("position {position} exceeds the context"));
    }
    let mut out = vec![0.0f32; d];
    for col in 0..d {
        out[col] = embedding.data[token as usize * d + col] + pos.data[position * d + col];
    }
    Ok(out)
}

fn causal_mask(rows: usize) -> Vec<f32> {
    let mut mask = vec![0.0f32; rows * rows];
    for row in 0..rows {
        for col in 0..rows {
            if col > row {
                mask[row * rows + col] = -1.0e9;
            }
        }
    }
    mask
}

fn step_mask(history_len: usize, context: usize) -> Vec<f32> {
    let mut mask = vec![-1.0e9f32; context];
    for value in mask.iter_mut().take(history_len) {
        *value = 0.0;
    }
    mask[context - 1] = 0.0;
    mask
}

fn payload(arrays: &[(&str, &[f32], Vec<usize>)]) -> Vec<u8> {
    let mut streams = serde_json::Map::new();
    for (name, data, shape) in arrays {
        streams.insert(
            (*name).to_string(),
            json!({"kind": "F32", "shape": shape, "data": data}),
        );
    }
    serde_json::to_vec(&json!({"streams": streams})).unwrap_or_default()
}

fn add_artifact(builder: &mut BundleBuilder, name: &str, bytes: &[u8]) -> String {
    let digest = format!("{:x}", Sha256::digest(bytes));
    let rel = format!("blobs/{digest}");
    let path = builder.dir.join(&rel);
    if !path.exists() {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).ok();
        }
        fs::write(&path, bytes).ok();
    }
    builder.artifacts.insert(
        name.to_string(),
        ArtifactRef {
            sha256: digest,
            bytes: bytes.len() as u64,
            path: rel,
        },
    );
    name.to_string()
}

fn ref_artifact(name: &str) -> StageRef {
    StageRef {
        artifact: Some(name.to_string()),
        stage: None,
        output: None,
        stream: None,
    }
}

fn ref_stage(stage: &str, output: &str, stream: &str) -> StageRef {
    StageRef {
        artifact: None,
        stage: Some(stage.to_string()),
        output: Some(output.to_string()),
        stream: Some(stream.to_string()),
    }
}

fn add_stage(
    builder: &mut BundleBuilder,
    name: &str,
    listing: &str,
    payloads: Vec<StageRef>,
    outputs: Vec<&str>,
    depends_on: Vec<&str>,
) {
    builder.stages.push(StageSpec {
        name: name.to_string(),
        depends_on: depends_on.into_iter().map(String::from).collect(),
        executor: StageExecutor {
            kind: "gpu".to_string(),
            target: Some("any".to_string()),
        },
        command: Vec::new(),
        inputs: BTreeMap::new(),
        outputs: outputs.into_iter().map(String::from).collect(),
        timeout_ms: Some(120_000),
        gpu: Some(GpuStage {
            listing: ref_artifact(listing),
            descriptor: None,
            payloads,
            frames: 1,
            count: 1,
        }),
    });
}

struct BundleBuilder {
    dir: PathBuf,
    artifacts: BTreeMap<String, ArtifactRef>,
    stages: Vec<StageSpec>,
}

impl BundleBuilder {
    fn new(dir: PathBuf) -> Result<Self, String> {
        if dir.exists() {
            fs::remove_dir_all(&dir).map_err(|e| format!("clear {}: {e}", dir.display()))?;
        }
        fs::create_dir_all(&dir).map_err(|e| format!("create {}: {e}", dir.display()))?;
        Ok(Self {
            dir,
            artifacts: BTreeMap::new(),
            stages: Vec::new(),
        })
    }

    fn finish(self, name: &str, description: &str) -> Result<PathBuf, String> {
        let bundle = Bundle {
            schema: BUNDLE_SCHEMA.to_string(),
            name: name.to_string(),
            version: "1".to_string(),
            description: description.to_string(),
            artifacts: self.artifacts,
            stages: self.stages,
        };
        let path = self.dir.join("bundle.json");
        fs::write(
            &path,
            serde_json::to_vec_pretty(&bundle).map_err(|e| e.to_string())?,
        )
        .map_err(|e| format!("write {}: {e}", path.display()))?;
        Ok(path)
    }
}

struct Server {
    checkpoint: Checkpoint,
    listing_dir: PathBuf,
    cuda: String,
    hip: String,
    token: Option<String>,
    placement: String,
    job_class: String,
    reservation: Reservation,
    work_dir: PathBuf,
    receipt: Option<fs::File>,
    fleet_dir: Option<PathBuf>,
    leases: Vec<LeaseGuard>,
    host_lease: Option<LeaseGuard>,
    lease_ms: u64,
    max_sessions: usize,
    sessions: HashMap<String, Session>,
    order: VecDeque<String>,
    next_tag: u64,
}

struct Session {
    seq: Vec<u8>,
    kh0: Vec<f32>,
    vh0: Vec<f32>,
    kh1: Vec<f32>,
    vh1: Vec<f32>,
    history_len: usize,
}

struct Prefill {
    last_logits: Vec<f32>,
    kh0: Vec<f32>,
    vh0: Vec<f32>,
    kh1: Vec<f32>,
    vh1: Vec<f32>,
}

struct Step {
    logits: Vec<f32>,
    knew0: Vec<f32>,
    vnew0: Vec<f32>,
    knew1: Vec<f32>,
    vnew1: Vec<f32>,
}

type Places = BTreeMap<String, String>;

impl Server {
    fn places(&self, stages: &[&str]) -> Places {
        let mut places = Places::new();
        for stage in stages {
            let addr = match self.placement.as_str() {
                "single-hip" | "hip" => self.hip.clone(),
                "single-cuda" | "cuda" => self.cuda.clone(),
                _ => {
                    if stage.contains("mlp") || stage == &"block-1" || stage == &"kv-project-1" {
                        self.hip.clone()
                    } else {
                        self.cuda.clone()
                    }
                }
            };
            places.insert((*stage).to_string(), addr);
        }
        places
    }

    fn run(&self, bundle_dir: &Path, ledger: &Path, places: Places) -> Result<Json, String> {
        if ledger.exists() {
            fs::remove_dir_all(ledger).map_err(|e| format!("clear {}: {e}", ledger.display()))?;
        }
        let loaded = LoadedBundle::load(bundle_dir)?;
        let lease_ids: BTreeMap<String, String> = self
            .leases
            .iter()
            .map(|lease| (lease.lease().target.clone(), lease.lease().id.clone()))
            .collect();
        let fleet = self.fleet_dir.as_ref().map(|dir| FleetConfig {
            dir: dir.clone(),
            capacity: 2,
            max_wait_ms: 1,
            lease_ms: self.lease_ms,
            reservation: self.reservation,
            external_leases: true,
            lease_ids,
        });
        let cfg = RunConfig {
            program: None,
            executors: vec![
                ExecutorEndpoint {
                    addr: self.cuda.clone(),
                    capability: json!({"kind": "gpu", "target": "cuda"}),
                },
                ExecutorEndpoint {
                    addr: self.hip.clone(),
                    capability: json!({"kind": "gpu", "target": "hip"}),
                },
            ],
            placement: places,
            token: self.token.clone(),
            force: false,
            timeout_ms: Some(120_000),
            compare: Vec::new(),
            fleet,
            fleet_class: self.job_class.clone(),
            no_warm: false,
        };
        run_bundle(&loaded, ledger, &cfg)
    }

    fn output(
        &self,
        ledger: &Path,
        stage: &str,
        name: &str,
        count: usize,
    ) -> Result<Vec<f32>, String> {
        let path = ledger.join("stages").join(stage).join(name);
        let bytes = fs::read(&path).map_err(|e| format!("read {}: {e}", path.display()))?;
        if bytes.len() != count * 4 {
            return Err(format!(
                "{} is {} bytes, expected {}",
                path.display(),
                bytes.len(),
                count * 4
            ));
        }
        Ok(bytes
            .chunks_exact(4)
            .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect())
    }

    fn prefill_arrays(
        &self,
        x: &[f32],
        rows: usize,
    ) -> Result<Vec<(&'static str, Vec<f32>, Vec<usize>)>, String> {
        let d = self.checkpoint.d_model();
        let mask = causal_mask(rows);
        let mut out: Vec<(&'static str, Vec<f32>, Vec<usize>)> = Vec::new();
        let wq = self.checkpoint.block_tensor(0, "WQ")?.data.clone();
        let wk = self.checkpoint.block_tensor(0, "WK")?.data.clone();
        let wv = self.checkpoint.block_tensor(0, "WV")?.data.clone();
        let wo = self.checkpoint.block_tensor(0, "WO")?.data.clone();
        let r1 = self.checkpoint.block_tensor(0, "R1")?.data.clone();
        let r2 = self.checkpoint.block_tensor(0, "R2")?.data.clone();
        out.push(("X", x.to_vec(), vec![rows, d]));
        out.push(("WQ", wq, vec![d, d]));
        out.push(("WK", wk, vec![d, d]));
        out.push(("WV", wv, vec![d, d]));
        out.push(("WO", wo, vec![d, d]));
        out.push(("R1", r1, vec![d]));
        out.push(("R2", r2, vec![d]));
        out.push(("MASK", mask, vec![rows, rows]));
        Ok(out)
    }

    fn prefill(&mut self, prompt: &[u8]) -> Result<Prefill, String> {
        let context = self.checkpoint.context();
        let d = self.checkpoint.d_model();
        let vocab = self.checkpoint.vocab();
        let rows = prompt.len();
        if rows == 0 || rows > context - 1 {
            return Err(format!(
                "prompt must be 1..={} tokens for a cache prefill",
                context - 1
            ));
        }
        let x = encode_x(&self.checkpoint, prompt)?;
        let tag = self.next_tag;
        self.next_tag += 1;
        let bundle_dir = self.work_dir.join(format!("prefill-{tag:04}"));
        let ledger = self.work_dir.join(format!("prefill-{tag:04}-run"));
        let mut builder = BundleBuilder::new(bundle_dir.clone())?;
        let attn_listing = add_artifact(
            &mut builder,
            "attn4-causal-listing",
            &fs::read(self.listing_dir.join("attn4-causal.asm"))
                .map_err(|e| format!("read attn listing: {e}"))?,
        );
        let mlp_listing = add_artifact(
            &mut builder,
            "mlp-listing",
            &fs::read(self.listing_dir.join("mlp.asm")).map_err(|e| format!("read mlp: {e}"))?,
        );
        let head_listing = add_artifact(
            &mut builder,
            "head-listing",
            &fs::read(self.listing_dir.join("head.asm")).map_err(|e| format!("read head: {e}"))?,
        );
        let kv_listing = add_artifact(
            &mut builder,
            "kv-listing",
            &fs::read(self.listing_dir.join("kv-project.asm"))
                .map_err(|e| format!("read kv listing: {e}"))?,
        );

        let mask = causal_mask(rows);
        // Block 0 attention payload.
        let mut arrays = self.prefill_arrays(&x, rows)?;
        // Replace the block-0 weights (the helper currently uses block 0).
        let attn0: Vec<(&str, &[f32], Vec<usize>)> = arrays
            .iter()
            .map(|(n, d, s)| (*n, d.as_slice(), s.clone()))
            .collect();
        let attn0 = add_artifact(&mut builder, "attn-0", &payload(&attn0));
        // Block 0 MLP.
        let d_model = d;
        let inter = self.checkpoint.block_tensor(0, "W1")?.dim(1);
        let mlp0: Vec<(&str, &[f32], Vec<usize>)> = vec![
            (
                "W1",
                self.checkpoint.block_tensor(0, "W1")?.data.as_slice(),
                vec![d_model, inter],
            ),
            (
                "WUP",
                self.checkpoint.block_tensor(0, "WUP")?.data.as_slice(),
                vec![d_model, inter],
            ),
            (
                "W2",
                self.checkpoint.block_tensor(0, "W2")?.data.as_slice(),
                vec![inter, d_model],
            ),
        ];
        let mlp0 = add_artifact(&mut builder, "mlp-0", &payload(&mlp0));
        // Block 0 K/V projection.
        let kv0: Vec<(&str, &[f32], Vec<usize>)> = vec![
            ("X", x.as_slice(), vec![rows, d_model]),
            (
                "WK",
                self.checkpoint.block_tensor(0, "WK")?.data.as_slice(),
                vec![d_model, d_model],
            ),
            (
                "WV",
                self.checkpoint.block_tensor(0, "WV")?.data.as_slice(),
                vec![d_model, d_model],
            ),
            (
                "R1",
                self.checkpoint.block_tensor(0, "R1")?.data.as_slice(),
                vec![d_model],
            ),
        ];
        let kv0 = add_artifact(&mut builder, "kv-0", &payload(&kv0));
        // Block 1 attention payload (X comes from mlp-0).
        let attn1: Vec<(&str, &[f32], Vec<usize>)> = vec![
            (
                "WQ",
                self.checkpoint.block_tensor(1, "WQ")?.data.as_slice(),
                vec![d_model, d_model],
            ),
            (
                "WK",
                self.checkpoint.block_tensor(1, "WK")?.data.as_slice(),
                vec![d_model, d_model],
            ),
            (
                "WV",
                self.checkpoint.block_tensor(1, "WV")?.data.as_slice(),
                vec![d_model, d_model],
            ),
            (
                "WO",
                self.checkpoint.block_tensor(1, "WO")?.data.as_slice(),
                vec![d_model, d_model],
            ),
            (
                "R1",
                self.checkpoint.block_tensor(1, "R1")?.data.as_slice(),
                vec![d_model],
            ),
            (
                "R2",
                self.checkpoint.block_tensor(1, "R2")?.data.as_slice(),
                vec![d_model],
            ),
            ("MASK", mask.as_slice(), vec![rows, rows]),
        ];
        let attn1 = add_artifact(&mut builder, "attn-1", &payload(&attn1));
        // Block 1 MLP.
        let mlp1: Vec<(&str, &[f32], Vec<usize>)> = vec![
            (
                "W1",
                self.checkpoint.block_tensor(1, "W1")?.data.as_slice(),
                vec![d_model, inter],
            ),
            (
                "WUP",
                self.checkpoint.block_tensor(1, "WUP")?.data.as_slice(),
                vec![d_model, inter],
            ),
            (
                "W2",
                self.checkpoint.block_tensor(1, "W2")?.data.as_slice(),
                vec![inter, d_model],
            ),
        ];
        let mlp1 = add_artifact(&mut builder, "mlp-1", &payload(&mlp1));
        // Block 1 K/V projection (X comes from mlp-0).
        let kv1: Vec<(&str, &[f32], Vec<usize>)> = vec![
            (
                "WK",
                self.checkpoint.block_tensor(1, "WK")?.data.as_slice(),
                vec![d_model, d_model],
            ),
            (
                "WV",
                self.checkpoint.block_tensor(1, "WV")?.data.as_slice(),
                vec![d_model, d_model],
            ),
            (
                "R1",
                self.checkpoint.block_tensor(1, "R1")?.data.as_slice(),
                vec![d_model],
            ),
        ];
        let kv1 = add_artifact(&mut builder, "kv-1", &payload(&kv1));
        // Head.
        let head: Vec<(&str, &[f32], Vec<usize>)> = vec![
            (
                "R",
                self.checkpoint.tensor("final_norm")?.data.as_slice(),
                vec![d_model],
            ),
            (
                "HEAD",
                self.checkpoint.tensor("head")?.data.as_slice(),
                vec![d_model, vocab],
            ),
        ];
        let head = add_artifact(&mut builder, "head", &payload(&head));

        add_stage(
            &mut builder,
            "attn-0",
            &attn_listing,
            vec![ref_artifact(&attn0)],
            vec!["N2", "RES"],
            vec![],
        );
        add_stage(
            &mut builder,
            "mlp-0",
            &mlp_listing,
            vec![
                ref_artifact(&mlp0),
                ref_stage("attn-0", "N2", "N2"),
                ref_stage("attn-0", "RES", "RES"),
            ],
            vec!["OUT"],
            vec!["attn-0"],
        );
        add_stage(
            &mut builder,
            "kv-project-0",
            &kv_listing,
            vec![ref_artifact(&kv0)],
            vec!["K", "V"],
            vec![],
        );
        add_stage(
            &mut builder,
            "attn-1",
            &attn_listing,
            vec![ref_artifact(&attn1), ref_stage("mlp-0", "OUT", "X")],
            vec!["N2", "RES"],
            vec!["mlp-0"],
        );
        add_stage(
            &mut builder,
            "mlp-1",
            &mlp_listing,
            vec![
                ref_artifact(&mlp1),
                ref_stage("attn-1", "N2", "N2"),
                ref_stage("attn-1", "RES", "RES"),
            ],
            vec!["OUT"],
            vec!["attn-1"],
        );
        add_stage(
            &mut builder,
            "kv-project-1",
            &kv_listing,
            vec![ref_artifact(&kv1), ref_stage("mlp-0", "OUT", "X")],
            vec!["K", "V"],
            vec!["mlp-0"],
        );
        add_stage(
            &mut builder,
            "head",
            &head_listing,
            vec![ref_artifact(&head), ref_stage("mlp-1", "OUT", "X")],
            vec!["LOGITS"],
            vec!["mlp-1"],
        );
        let places = self.places(&[
            "attn-0",
            "mlp-0",
            "kv-project-0",
            "attn-1",
            "mlp-1",
            "kv-project-1",
            "head",
        ]);
        let bundle = builder.finish("model-prefill", "causal checkpoint prefill")?;
        let _ = self.run(&bundle, &ledger, places)?;

        let logits = self.output(&ledger, "head", "LOGITS", rows * vocab)?;
        let last_logits = logits[(rows - 1) * vocab..rows * vocab].to_vec();
        let k0 = self.output(&ledger, "kv-project-0", "K", rows * d)?;
        let v0 = self.output(&ledger, "kv-project-0", "V", rows * d)?;
        let k1 = self.output(&ledger, "kv-project-1", "K", rows * d)?;
        let v1 = self.output(&ledger, "kv-project-1", "V", rows * d)?;
        let history_rows = context - 1;
        let mut kh0 = vec![0.0f32; history_rows * d];
        let mut vh0 = vec![0.0f32; history_rows * d];
        let mut kh1 = vec![0.0f32; history_rows * d];
        let mut vh1 = vec![0.0f32; history_rows * d];
        kh0[..rows * d].copy_from_slice(&k0);
        vh0[..rows * d].copy_from_slice(&v0);
        kh1[..rows * d].copy_from_slice(&k1);
        vh1[..rows * d].copy_from_slice(&v1);
        Ok(Prefill {
            last_logits,
            kh0,
            vh0,
            kh1,
            vh1,
        })
    }

    fn step(&mut self, session: &Session, x: &[f32], history_len: usize) -> Result<Step, String> {
        let context = self.checkpoint.context();
        let d = self.checkpoint.d_model();
        let vocab = self.checkpoint.vocab();
        let tag = self.next_tag;
        self.next_tag += 1;
        let bundle_dir = self.work_dir.join(format!("step-{tag:04}"));
        let ledger = self.work_dir.join(format!("step-{tag:04}-run"));
        let mut builder = BundleBuilder::new(bundle_dir.clone())?;
        let block_listing = add_artifact(
            &mut builder,
            "block-listing",
            &fs::read(self.listing_dir.join("block-kv.asm"))
                .map_err(|e| format!("read block listing: {e}"))?,
        );
        let head_listing = add_artifact(
            &mut builder,
            "head-listing",
            &fs::read(self.listing_dir.join("head.asm")).map_err(|e| format!("read head: {e}"))?,
        );
        let mask = step_mask(history_len, context);
        let block0: Vec<(&str, &[f32], Vec<usize>)> = vec![
            ("X", x, vec![1, d]),
            ("KH", session.kh0.as_slice(), vec![context - 1, d]),
            ("VH", session.vh0.as_slice(), vec![context - 1, d]),
            ("MASK", mask.as_slice(), vec![1, context]),
            (
                "WQ",
                self.checkpoint.block_tensor(0, "WQ")?.data.as_slice(),
                vec![d, d],
            ),
            (
                "WK",
                self.checkpoint.block_tensor(0, "WK")?.data.as_slice(),
                vec![d, d],
            ),
            (
                "WV",
                self.checkpoint.block_tensor(0, "WV")?.data.as_slice(),
                vec![d, d],
            ),
            (
                "WO",
                self.checkpoint.block_tensor(0, "WO")?.data.as_slice(),
                vec![d, d],
            ),
            (
                "W1",
                self.checkpoint.block_tensor(0, "W1")?.data.as_slice(),
                vec![d, self.checkpoint.block_tensor(0, "W1")?.dim(1)],
            ),
            (
                "WUP",
                self.checkpoint.block_tensor(0, "WUP")?.data.as_slice(),
                vec![d, self.checkpoint.block_tensor(0, "WUP")?.dim(1)],
            ),
            (
                "W2",
                self.checkpoint.block_tensor(0, "W2")?.data.as_slice(),
                vec![self.checkpoint.block_tensor(0, "W2")?.dim(0), d],
            ),
            (
                "R1",
                self.checkpoint.block_tensor(0, "R1")?.data.as_slice(),
                vec![d],
            ),
            (
                "R2",
                self.checkpoint.block_tensor(0, "R2")?.data.as_slice(),
                vec![d],
            ),
        ];
        let block0 = add_artifact(&mut builder, "block-0", &payload(&block0));
        let block1: Vec<(&str, &[f32], Vec<usize>)> = vec![
            ("KH", session.kh1.as_slice(), vec![context - 1, d]),
            ("VH", session.vh1.as_slice(), vec![context - 1, d]),
            ("MASK", mask.as_slice(), vec![1, context]),
            (
                "WQ",
                self.checkpoint.block_tensor(1, "WQ")?.data.as_slice(),
                vec![d, d],
            ),
            (
                "WK",
                self.checkpoint.block_tensor(1, "WK")?.data.as_slice(),
                vec![d, d],
            ),
            (
                "WV",
                self.checkpoint.block_tensor(1, "WV")?.data.as_slice(),
                vec![d, d],
            ),
            (
                "WO",
                self.checkpoint.block_tensor(1, "WO")?.data.as_slice(),
                vec![d, d],
            ),
            (
                "W1",
                self.checkpoint.block_tensor(1, "W1")?.data.as_slice(),
                vec![d, self.checkpoint.block_tensor(1, "W1")?.dim(1)],
            ),
            (
                "WUP",
                self.checkpoint.block_tensor(1, "WUP")?.data.as_slice(),
                vec![d, self.checkpoint.block_tensor(1, "WUP")?.dim(1)],
            ),
            (
                "W2",
                self.checkpoint.block_tensor(1, "W2")?.data.as_slice(),
                vec![self.checkpoint.block_tensor(1, "W2")?.dim(0), d],
            ),
            (
                "R1",
                self.checkpoint.block_tensor(1, "R1")?.data.as_slice(),
                vec![d],
            ),
            (
                "R2",
                self.checkpoint.block_tensor(1, "R2")?.data.as_slice(),
                vec![d],
            ),
        ];
        let block1 = add_artifact(&mut builder, "block-1", &payload(&block1));
        let head: Vec<(&str, &[f32], Vec<usize>)> = vec![
            (
                "R",
                self.checkpoint.tensor("final_norm")?.data.as_slice(),
                vec![d],
            ),
            (
                "HEAD",
                self.checkpoint.tensor("head")?.data.as_slice(),
                vec![d, vocab],
            ),
        ];
        let head = add_artifact(&mut builder, "head", &payload(&head));

        add_stage(
            &mut builder,
            "block-0",
            &block_listing,
            vec![ref_artifact(&block0)],
            vec!["KNEW", "VNEW", "N2", "RES", "OUT"],
            vec![],
        );
        add_stage(
            &mut builder,
            "block-1",
            &block_listing,
            vec![ref_artifact(&block1), ref_stage("block-0", "OUT", "X")],
            vec!["KNEW", "VNEW", "N2", "RES", "OUT"],
            vec!["block-0"],
        );
        add_stage(
            &mut builder,
            "head",
            &head_listing,
            vec![ref_artifact(&head), ref_stage("block-1", "OUT", "X")],
            vec!["LOGITS"],
            vec!["block-1"],
        );
        let places = self.places(&["block-0", "block-1", "head"]);
        let bundle = builder.finish("model-step", "causal cached decode step")?;
        let _ = self.run(&bundle, &ledger, places)?;
        Ok(Step {
            logits: self.output(&ledger, "head", "LOGITS", vocab)?,
            knew0: self.output(&ledger, "block-0", "KNEW", d)?,
            vnew0: self.output(&ledger, "block-0", "VNEW", d)?,
            knew1: self.output(&ledger, "block-1", "KNEW", d)?,
            vnew1: self.output(&ledger, "block-1", "VNEW", d)?,
        })
    }

    fn evict(
        &mut self,
        session: &mut Session,
        decoded: &mut Vec<u8>,
        steps: &mut Vec<Json>,
        events: &mut Vec<Json>,
    ) -> Result<(), String> {
        let context = self.checkpoint.context();
        let keep = context.saturating_sub(2).max(1);
        let start = session.seq.len().saturating_sub(keep);
        let prompt = session.seq[start..].to_vec();
        let prompt_hex = hex_encode(&prompt);
        let prefill = self.prefill(&prompt)?;
        let first = argmax(&prefill.last_logits);
        session.seq = prompt;
        session.seq.push(first as u8);
        session.kh0 = prefill.kh0;
        session.vh0 = prefill.vh0;
        session.kh1 = prefill.kh1;
        session.vh1 = prefill.vh1;
        session.history_len = keep;
        decoded.push(first as u8);
        steps.push(json!({"step": steps.len(), "source": "evict-prefill", "argmax": first}));
        events.push(json!({
            "kind": "evict",
            "prompt_hex": prompt_hex,
            "argmax": first,
        }));
        Ok(())
    }

    fn generate(
        &mut self,
        session_id: &str,
        prompt: Option<&[u8]>,
        decode: usize,
    ) -> Result<Json, String> {
        let context = self.checkpoint.context();
        if decode == 0 {
            return Err("decode must be >= 1".to_string());
        }
        let is_new = prompt.is_some() || !self.sessions.contains_key(session_id);
        let mut evicted = false;
        let mut steps: Vec<Json> = Vec::new();
        let mut events: Vec<Json> = Vec::new();
        let mut decoded: Vec<u8> = Vec::new();
        if is_new {
            let prompt = prompt.ok_or("new session needs prompt_hex")?;
            if prompt.len() + decode > context {
                return Err(format!(
                    "prompt {} + decode {} exceeds context {}",
                    prompt.len(),
                    decode,
                    context
                ));
            }
            let prefill = self.prefill(prompt)?;
            let first = argmax(&prefill.last_logits);
            let mut session = Session {
                seq: prompt.to_vec(),
                kh0: prefill.kh0,
                vh0: prefill.vh0,
                kh1: prefill.kh1,
                vh1: prefill.vh1,
                history_len: prompt.len(),
            };
            session.seq.push(first as u8);
            decoded.push(first as u8);
            steps.push(json!({"step": 0, "source": "prefill", "argmax": first}));
            events.push(json!({
                "kind": "prefill",
                "prompt_hex": hex_encode(prompt),
                "argmax": first,
            }));
            for _ in 1..decode {
                if session.history_len >= context - 1 {
                    self.evict(&mut session, &mut decoded, &mut steps, &mut events)?;
                    evicted = true;
                    continue;
                }
                self.step_session(&mut session, &mut decoded, &mut steps)?;
            }
            self.remember(session_id, session);
        } else {
            let mut session = self.sessions.remove(session_id).ok_or("session vanished")?;
            for _ in 0..decode {
                if session.history_len >= context - 1 {
                    self.evict(&mut session, &mut decoded, &mut steps, &mut events)?;
                    evicted = true;
                    continue;
                }
                self.step_session(&mut session, &mut decoded, &mut steps)?;
            }
            self.remember(session_id, session);
        }
        let session = self.sessions.get(session_id).ok_or("session vanished")?;
        let lease_ids: Vec<String> = self.leases.iter().map(|l| l.lease().id.clone()).collect();
        let host_lease = self
            .host_lease
            .as_ref()
            .map(|lease| lease.lease().id.clone());
        Ok(json!({
            "op": "result",
            "session": session_id,
            "sequence_hex": hex_encode(&session.seq),
            "generated_hex": hex_encode(&decoded),
            "prefill": is_new,
            "evicted": evicted,
            "history_len": session.history_len,
            "cache_bytes": (session.kh0.len() + session.vh0.len() + session.kh1.len() + session.vh1.len()) * 4,
            "lease_ids": lease_ids,
            "host_lease": host_lease,
            "steps": steps,
            "events": events,
        }))
    }

    fn step_session(
        &mut self,
        session: &mut Session,
        decoded: &mut Vec<u8>,
        steps: &mut Vec<Json>,
    ) -> Result<(), String> {
        let context = self.checkpoint.context();
        let d = self.checkpoint.d_model();
        let last = *session.seq.last().ok_or("empty session")?;
        let x = encode_token(&self.checkpoint, last, session.history_len)?;
        let step = self.step(session, &x, session.history_len)?;
        let token = argmax(&step.logits);
        let history = session.history_len;
        if history < context - 1 {
            session.kh0[history * d..(history + 1) * d].copy_from_slice(&step.knew0);
            session.vh0[history * d..(history + 1) * d].copy_from_slice(&step.vnew0);
            session.kh1[history * d..(history + 1) * d].copy_from_slice(&step.knew1);
            session.vh1[history * d..(history + 1) * d].copy_from_slice(&step.vnew1);
            session.history_len += 1;
        } else {
            // The history is full. The generated token's K/V cannot be
            // appended; the next step evicts and re-prefills instead.
            session.history_len = context;
        }
        session.seq.push(token as u8);
        decoded.push(token as u8);
        steps.push(json!({"step": steps.len(), "source": "cache", "argmax": token, "logits_hex": hex_encode_f32(&step.logits)}));
        let _ = context;
        Ok(())
    }

    fn remember(&mut self, id: &str, session: Session) {
        if self.sessions.len() >= self.max_sessions && !self.sessions.contains_key(id) {
            if let Some(old) = self.order.pop_front() {
                self.sessions.remove(&old);
            }
        }
        self.order.retain(|x| x != id);
        self.order.push_back(id.to_string());
        self.sessions.insert(id.to_string(), session);
    }

    fn renew(&mut self) -> Result<(), String> {
        for lease in &mut self.leases {
            lease.renew(self.lease_ms)?;
        }
        if let Some(lease) = &mut self.host_lease {
            lease.renew(self.lease_ms)?;
        }
        Ok(())
    }

    fn receipt_line(&mut self, value: &Json) {
        if let Some(file) = &mut self.receipt {
            let _ = writeln!(file, "{}", value);
            let _ = file.flush();
        }
    }
}

fn argmax(values: &[f32]) -> usize {
    let mut best = 0usize;
    let mut best_value = f32::NEG_INFINITY;
    for (index, value) in values.iter().enumerate() {
        if *value > best_value {
            best_value = *value;
            best = index;
        }
    }
    best
}

struct Args {
    checkpoint: PathBuf,
    listing_dir: PathBuf,
    cuda: String,
    hip: String,
    token: Option<String>,
    fleet_dir: Option<PathBuf>,
    lease_ms: u64,
    max_sessions: usize,
    work_dir: PathBuf,
    receipt: Option<PathBuf>,
    placement: String,
    job_class: String,
    reservation: String,
    host_cpu_slots: u32,
    host_capacity: u32,
}

fn parse_args() -> Result<Args, String> {
    let mut args = Args {
        checkpoint: PathBuf::from("demos/model-block/trained-causal"),
        listing_dir: PathBuf::from("demos/model-block"),
        cuda: DEFAULT_CUDA.to_string(),
        hip: DEFAULT_HIP.to_string(),
        token: Some("test".to_string()),
        fleet_dir: None,
        lease_ms: 120_000,
        max_sessions: 4,
        work_dir: PathBuf::from(format!(
            "/tmp/opencode/jotnar-model-serve-{}",
            std::process::id()
        )),
        receipt: None,
        placement: "pipeline".to_string(),
        job_class: "batch".to_string(),
        reservation: "shared".to_string(),
        host_cpu_slots: 1,
        host_capacity: 4,
    };
    let raw: Vec<String> = std::env::args().skip(1).collect();
    let mut it = raw.into_iter();
    while let Some(flag) = it.next() {
        let mut value = |name: &str| it.next().ok_or_else(|| format!("{name} needs a value"));
        match flag.as_str() {
            "--checkpoint" => args.checkpoint = PathBuf::from(value("--checkpoint")?),
            "--listing-dir" => args.listing_dir = PathBuf::from(value("--listing-dir")?),
            "--cuda" => args.cuda = value("--cuda")?,
            "--hip" => args.hip = value("--hip")?,
            "--token" => args.token = Some(value("--token")?),
            "--no-token" => args.token = None,
            "--fleet-dir" => args.fleet_dir = Some(PathBuf::from(value("--fleet-dir")?)),
            "--lease-ms" => {
                args.lease_ms = value("--lease-ms")?
                    .parse()
                    .map_err(|_| "--lease-ms must be an integer")?
            }
            "--max-sessions" => {
                args.max_sessions = value("--max-sessions")?
                    .parse()
                    .map_err(|_| "--max-sessions must be an integer")?
            }
            "--work-dir" => args.work_dir = PathBuf::from(value("--work-dir")?),
            "--receipt" => args.receipt = Some(PathBuf::from(value("--receipt")?)),
            "--job-class" => {
                let value = value("--job-class")?;
                if !matches!(value.as_str(), "interactive" | "serving" | "batch") {
                    return Err("--job-class must be interactive, serving, or batch".to_string());
                }
                args.job_class = value;
            }
            "--reservation" => {
                let value = value("--reservation")?;
                if Reservation::parse(&value).is_none() {
                    return Err("--reservation must be shared or exclusive".to_string());
                }
                args.reservation = value;
            }
            "--host-cpu-slots" => {
                args.host_cpu_slots = value("--host-cpu-slots")?
                    .parse()
                    .map_err(|_| "--host-cpu-slots must be an integer")?;
            }
            "--host-capacity" => {
                args.host_capacity = value("--host-capacity")?
                    .parse()
                    .map_err(|_| "--host-capacity must be an integer")?;
            }
            "--placement" => {
                let value = value("--placement")?;
                if !matches!(value.as_str(), "pipeline" | "single-hip" | "single-cuda") {
                    return Err(
                        "--placement must be pipeline, single-hip, or single-cuda".to_string()
                    );
                }
                args.placement = value;
            }
            "--help" | "-h" => {
                println!(
                    "jotnar-model-serve --checkpoint DIR [--cuda ADDR] [--hip ADDR]\n\
                     [--token T] [--fleet-dir DIR] [--lease-ms N] [--max-sessions N]\n\
                     [--work-dir DIR] [--receipt FILE] [--placement pipeline|single-hip|single-cuda]\n\
                     [--job-class interactive|serving|batch] [--reservation shared|exclusive]\n\
                     [--host-cpu-slots N] [--host-capacity N]\n\
                     \n\
                     JSONL stdin: generate/health/shutdown. See the module docs."
                );
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument {other:?}")),
        }
    }
    Ok(args)
}

fn main() -> ExitCode {
    match real_main() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("jotnar-model-serve: {error}");
            ExitCode::FAILURE
        }
    }
}

fn real_main() -> Result<(), String> {
    let args = parse_args()?;
    let checkpoint = Checkpoint::load(&args.checkpoint)?;
    if !checkpoint.causal() {
        return Err("serving needs a causal checkpoint".to_string());
    }
    if checkpoint.blocks() != 2 {
        return Err(format!(
            "serving currently supports the 2-block checkpoint, got {}",
            checkpoint.blocks()
        ));
    }
    fs::create_dir_all(&args.work_dir).map_err(|e| format!("create work dir: {e}"))?;
    let receipt = match &args.receipt {
        Some(path) => Some(fs::File::create(path).map_err(|e| format!("create receipt: {e}"))?),
        None => None,
    };
    let owner = format!("jotnar-model-serve:{}:{}", std::process::id(), now_ms());
    let reservation = Reservation::parse(&args.reservation).unwrap_or(Reservation::Shared);
    let job_class = JobClass::parse(&args.job_class).unwrap_or(JobClass::Batch);
    let lease_targets: &[&str] = match args.placement.as_str() {
        "single-hip" => &["hip"],
        "single-cuda" => &["cuda"],
        _ => &["cuda", "hip"],
    };
    let mut leases = Vec::new();
    let mut host_lease = None;
    if let Some(dir) = &args.fleet_dir {
        let fleet = Fleet::new(dir, &owner, 2, 60_000, args.lease_ms);
        for target in lease_targets {
            leases.push(
                fleet.register_lease(
                    LeaseSpec::new(reservation, job_class, *target, 1, args.lease_ms)
                        .with_note("jotnar-model-serve loop"),
                )?,
            );
        }
        if args.host_cpu_slots > 0 {
            let host = controller_hostname();
            let host_target = format!("host:{host}");
            let host_fleet = Fleet::new(dir, &owner, 2, 60_000, args.lease_ms)
                .with_target_capacity(&host_target, args.host_capacity.max(1));
            host_lease = Some(
                host_fleet.register_lease(
                    LeaseSpec::host(job_class, &host, args.host_cpu_slots, args.lease_ms)
                        .with_note("jotnar-model-serve controller/source/state owner"),
                )?,
            );
        }
    }
    let mut server = Server {
        checkpoint,
        listing_dir: args.listing_dir,
        cuda: args.cuda,
        hip: args.hip,
        token: args.token,
        placement: args.placement,
        job_class: args.job_class,
        reservation,
        work_dir: args.work_dir,
        receipt,
        fleet_dir: args.fleet_dir,
        leases,
        host_lease,
        lease_ms: args.lease_ms,
        max_sessions: args.max_sessions.max(1),
        sessions: HashMap::new(),
        order: VecDeque::new(),
        next_tag: 0,
    };
    let lease_ids: Vec<String> = server.leases.iter().map(|l| l.lease().id.clone()).collect();
    let host_lease = server
        .host_lease
        .as_ref()
        .map(|lease| lease.lease().id.clone());
    println!(
        "{}",
        json!({
            "op": "ready",
            "checkpoint": server.checkpoint.dir.display().to_string(),
            "context": server.checkpoint.context(),
            "d_model": server.checkpoint.d_model(),
            "leases": lease_ids,
            "host_lease": host_lease,
            "reservation": reservation.as_str(),
            "job_class": job_class.as_str(),
        })
    );
    io::stdout().flush().ok();
    let stdin = io::stdin();
    for line in stdin.lock().lines() {
        let line = line.map_err(|e| format!("read stdin: {e}"))?;
        if line.trim().is_empty() {
            continue;
        }
        let request: Json = match serde_json::from_str(&line) {
            Ok(value) => value,
            Err(error) => {
                println!(
                    "{}",
                    json!({"op": "error", "error": format!("bad json: {error}")})
                );
                io::stdout().flush().ok();
                continue;
            }
        };
        let op = request.get("op").and_then(|x| x.as_str()).unwrap_or("");
        let response = match op {
            "generate" => {
                server.renew()?;
                let session_id = request
                    .get("session")
                    .and_then(|x| x.as_str())
                    .unwrap_or("default");
                let prompt = match request.get("prompt_hex").and_then(|x| x.as_str()) {
                    Some(text) => Some(hex_decode(text)?),
                    None => None,
                };
                let decode = request.get("decode").and_then(|x| x.as_u64()).unwrap_or(1) as usize;
                match server.generate(session_id, prompt.as_deref(), decode) {
                    Ok(value) => {
                        server.receipt_line(&value);
                        value
                    }
                    Err(error) => json!({"op": "error", "session": session_id, "error": error}),
                }
            }
            "health" => {
                server.renew()?;
                json!({
                    "op": "health",
                    "ok": true,
                    "sessions": server.sessions.keys().cloned().collect::<Vec<_>>(),
                    "leases": server.leases.iter().map(|l| l.lease().id.clone()).collect::<Vec<_>>(),
                    "host_lease": server.host_lease.as_ref().map(|lease| lease.lease().id.clone()),
                    "reservation": server.reservation.as_str(),
                    "job_class": server.job_class,
                    "work_dir": server.work_dir.display().to_string(),
                })
            }
            "shutdown" => {
                println!("{}", json!({"op": "bye"}));
                io::stdout().flush().ok();
                break;
            }
            other => json!({"op": "error", "error": format!("unknown op {other:?}")}),
        };
        println!("{response}");
        io::stdout().flush().ok();
    }
    Ok(())
}
