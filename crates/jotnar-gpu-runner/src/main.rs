//! Host-side GPU runner for Jotnar.
//!
//! This is deliberately not `jotnar-noded`: the model-blind CPU node stays
//! unchanged. The runner is target-aware, compiles a listing with the existing
//! HIP or CUDA codegen path, runs it on the local GPU, and returns typed stream
//! outputs over the same frame codec.
//!
//! Request:
//!   header: v, id, type=run, target=hip|cuda, outputs=[...], auth?
//!   body:   {"listing": "...", "payload": {"streams": {...}}, "use_fp16": false}
//!
//! Response:
//!   header: type=run-ok, target, runtime_version, compile_ms, build_ms, run_ms
//!   body:   {"outputs": {name: <payload stream>, ...}, "timing": {...}}
//!
//! Messages are one frame per connection. `ping` is available for capability
//! checks.

use std::collections::{HashMap, VecDeque};
use std::fs;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use jotnar::asm::AsmOptions;
use jotnar::codegen::infer::CKind;
use jotnar::codegen::{build_with_page, compile_program, Artifact, CompileOptions, Target};
use jotnar::payload::{
    feeds_from_binary, feeds_from_json, feeds_from_json_shapes, value_to_json, Feeds,
};
use jotnar::protocol::{decode_frame, encode_frame, PROTO_V, RUNTIME_VERSION};
use jotnar::value::{array_from_vec, hash_bytes, Value};
use mdns_sd::{ServiceDaemon, ServiceInfo};
use serde_json::{json, Value as Json};

mod lease;
mod serve;
mod warm;

const DEFAULT_BIND: &str = "127.0.0.1:9997";
const DEFAULT_MAX_FRAME: usize = 64 * 1024 * 1024;
const MAX_BATCH_FRAMES: usize = 64;

#[derive(Clone)]
struct Config {
    bind: String,
    token: Option<String>,
    target: Target,
    max_frame: usize,
    cache_dir: PathBuf,
    build_lock: Arc<Mutex<()>>,
    mdns: bool,
    warm: bool,
    warm_idle: Option<Duration>,
    warm_cache: Arc<Mutex<warm::WarmCache>>,
    sessions: Arc<Mutex<HashMap<String, Arc<serve::SessionSlot>>>>,
    session_seq: Arc<AtomicU64>,
    payload_cache: Arc<Mutex<PayloadCache>>,
    artifact_cache: Arc<Mutex<ArtifactCache>>,
    jobs: Arc<Mutex<JobStore>>,
    gate: Arc<PriorityGate>,
    leases: Arc<Mutex<lease::LeaseTable>>,
    self_addr: String,
    started_ms: u64,
}

/// Bounded, class-aware execution gate.
///
/// The GPU runner executes one job at a time. Interactive jobs (stream frames)
/// are served first; a batch job gets one turn after every `batch_quantum`
/// interactive jobs so an export cannot be starved. Planning still happens in
/// the controller; this only enforces the runner's own execution bound.
struct PriorityGate {
    state: Mutex<GateState>,
    cond: Condvar,
    limit: usize,
    batch_quantum: u64,
}

#[derive(Clone, Debug)]
struct QueuedJob {
    id: String,
    deadline_ms: Option<u64>,
    seq: u64,
}

/// Interactive jobs are ordered by earliest deadline first; jobs without a
/// deadline sort after jobs with one, and insertion order breaks ties.
fn edf_before(a: &QueuedJob, b: &QueuedJob) -> bool {
    match (a.deadline_ms, b.deadline_ms) {
        (Some(x), Some(y)) => (x, a.seq) < (y, b.seq),
        (Some(_), None) => true,
        (None, Some(_)) => false,
        (None, None) => a.seq < b.seq,
    }
}

struct GateState {
    interactive: VecDeque<QueuedJob>,
    serving: VecDeque<QueuedJob>,
    batch: VecDeque<QueuedJob>,
    running: Option<String>,
    served_interactive: u64,
    pending: usize,
    next_seq: u64,
}

#[derive(Clone, Copy, Debug)]
struct QueueView {
    depth: usize,
    interactive: usize,
    serving: usize,
    batch: usize,
}

fn gate_view(state: &GateState) -> QueueView {
    QueueView {
        depth: state.interactive.len() + state.serving.len() + state.batch.len(),
        interactive: state.interactive.len(),
        serving: state.serving.len(),
        batch: state.batch.len(),
    }
}

impl PriorityGate {
    fn new(limit: usize, batch_quantum: u64) -> Self {
        Self {
            state: Mutex::new(GateState {
                interactive: VecDeque::new(),
                serving: VecDeque::new(),
                batch: VecDeque::new(),
                running: None,
                served_interactive: 0,
                pending: 0,
                next_seq: 1,
            }),
            cond: Condvar::new(),
            limit: limit.max(1),
            batch_quantum: batch_quantum.max(1),
        }
    }

    fn try_enqueue(&self, class: &str, job_id: &str) -> Result<QueueView, QueueView> {
        self.try_enqueue_with(class, job_id, None)
    }

    fn try_enqueue_with(
        &self,
        class: &str,
        job_id: &str,
        deadline_ms: Option<u64>,
    ) -> Result<QueueView, QueueView> {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.pending >= self.limit {
            return Err(gate_view(&state));
        }
        let seq = state.next_seq;
        state.next_seq = state.next_seq.wrapping_add(1);
        let job = QueuedJob {
            id: job_id.to_string(),
            deadline_ms,
            seq,
        };
        match class {
            "batch" => state.batch.push_back(job),
            "serving" => state.serving.push_back(job),
            _ => {
                let position = state
                    .interactive
                    .iter()
                    .position(|queued| edf_before(&job, queued))
                    .unwrap_or(state.interactive.len());
                state.interactive.insert(position, job);
            }
        }
        state.pending += 1;
        self.cond.notify_all();
        Ok(gate_view(&state))
    }

    /// Block until this job holds the execution lane.
    fn wait_turn(&self, job_id: &str) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if state.running.as_deref() == Some(job_id) {
                return;
            }
            if state.running.is_none() {
                if pick_next(&mut state, self.batch_quantum).is_some() {
                    self.cond.notify_all();
                    continue;
                }
            }
            state = self.cond.wait(state).unwrap_or_else(|e| e.into_inner());
        }
    }

    fn release(&self, job_id: &str) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.running.as_deref() == Some(job_id) {
            state.running = None;
        }
        state.pending = state.pending.saturating_sub(1);
        self.cond.notify_all();
    }

    fn view(&self) -> (QueueView, u64) {
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        (gate_view(&state), state.served_interactive)
    }
}

/// Pick the next job for the single execution lane.
///
/// Batch work runs in the idle window: it is served only when no interactive
/// job is queued. If interactive work is continuous, the `batch_quantum`
/// fallback forces one batch turn after that many interactive jobs so the
/// export cannot starve.
fn pick_next(state: &mut GateState, batch_quantum: u64) -> Option<String> {
    if state.running.is_some() {
        return None;
    }
    let high_waiting = !state.interactive.is_empty() || !state.serving.is_empty();
    let batch_ready =
        !state.batch.is_empty() && (!high_waiting || state.served_interactive >= batch_quantum);
    let pick_interactive = !state.interactive.is_empty() && !batch_ready;
    let pick_serving = !pick_interactive && !state.serving.is_empty() && !batch_ready;
    let next = if pick_interactive {
        state.interactive.pop_front()
    } else if pick_serving {
        state.serving.pop_front()
    } else if batch_ready {
        state.batch.pop_front()
    } else {
        None
    };
    if let Some(job) = next {
        let id = job.id;
        state.running = Some(id.clone());
        if pick_interactive || pick_serving {
            state.served_interactive += 1;
        } else {
            state.served_interactive = 0;
        }
        Some(id)
    } else {
        None
    }
}

/// Releases the execution lane if the job thread exits, even on a panic.
struct TurnGuard {
    gate: Arc<PriorityGate>,
    job_id: String,
}

impl Drop for TurnGuard {
    fn drop(&mut self) {
        self.gate.release(&self.job_id);
    }
}

fn normalize_class(raw: Option<&str>) -> &'static str {
    match raw {
        Some("batch") | Some("low") | Some("background") => "batch",
        Some("serving") => "serving",
        _ => "interactive",
    }
}

fn class_priority(class: &str) -> u8 {
    match class {
        "interactive" => 2,
        "serving" => 1,
        _ => 0,
    }
}

struct CachedPayload {
    feeds: Arc<Feeds>,
    bytes: usize,
}

struct PayloadCache {
    map: HashMap<String, CachedPayload>,
    order: VecDeque<String>,
    bytes: usize,
    limit: usize,
}

impl PayloadCache {
    fn new(limit: usize) -> Self {
        Self {
            map: HashMap::new(),
            order: VecDeque::new(),
            bytes: 0,
            limit,
        }
    }

    fn put(&mut self, id: String, feeds: Feeds, bytes: usize) -> String {
        if self.map.contains_key(&id) {
            return id;
        }
        self.bytes = self.bytes.saturating_add(bytes);
        self.map.insert(
            id.clone(),
            CachedPayload {
                feeds: Arc::new(feeds),
                bytes,
            },
        );
        self.order.push_back(id.clone());
        while self.bytes > self.limit && self.order.len() > 1 {
            if let Some(old) = self.order.pop_front() {
                if let Some(p) = self.map.remove(&old) {
                    self.bytes = self.bytes.saturating_sub(p.bytes);
                }
            }
        }
        id
    }

    fn get(&self, id: &str) -> Option<Arc<Feeds>> {
        self.map.get(id).map(|p| p.feeds.clone())
    }
}

struct ArtifactCache {
    map: HashMap<String, Arc<Artifact>>,
    order: VecDeque<String>,
    limit: usize,
}

impl ArtifactCache {
    fn new(limit: usize) -> Self {
        Self {
            map: HashMap::new(),
            order: VecDeque::new(),
            limit: limit.max(1),
        }
    }

    fn get(&mut self, key: &str) -> Option<Arc<Artifact>> {
        let value = self.map.get(key).cloned();
        if value.is_some() {
            if let Some(pos) = self.order.iter().position(|k| k == key) {
                self.order.remove(pos);
            }
            self.order.push_back(key.to_string());
        }
        value
    }

    fn put(&mut self, key: String, value: Arc<Artifact>) {
        if self.map.insert(key.clone(), value).is_none() {
            self.order.push_back(key);
        }
        while self.map.len() > self.limit {
            if let Some(old) = self.order.pop_front() {
                self.map.remove(&old);
            }
        }
    }
}

const RETAIN_JOBS: usize = 1024;

struct AsyncJob {
    id: String,
    class: String,
    reservation: Option<String>,
    lease_id: Option<String>,
    deadline_ms: Option<u64>,
    state: String,
    error: Option<String>,
    created_ms: u128,
    started_ms: Option<u128>,
    finished_ms: Option<u128>,
    result_header: Option<Json>,
    result_body: Vec<u8>,
    cancel: Arc<AtomicBool>,
}

struct JobStore {
    jobs: HashMap<String, AsyncJob>,
    order: VecDeque<String>,
    next_id: u64,
    limit: usize,
}

impl JobStore {
    fn new(limit: usize) -> Self {
        Self {
            jobs: HashMap::new(),
            order: VecDeque::new(),
            next_id: 1,
            limit: limit.max(1),
        }
    }

    fn next_id(&mut self) -> String {
        let id = format!("gpu-{}-{}", now_ms(), self.next_id);
        self.next_id = self.next_id.saturating_add(1);
        id
    }

    fn insert(&mut self, job: AsyncJob) {
        let id = job.id.clone();
        self.jobs.insert(id.clone(), job);
        self.order.push_back(id);
        while self.jobs.len() > self.limit {
            let mut removed = false;
            for idx in 0..self.order.len() {
                let key = self.order[idx].clone();
                let evict = self
                    .jobs
                    .get(&key)
                    .map(|j| !matches!(j.state.as_str(), "queued" | "running"))
                    .unwrap_or(true);
                if evict {
                    self.order.remove(idx);
                    self.jobs.remove(&key);
                    removed = true;
                    break;
                }
            }
            if !removed {
                break;
            }
        }
    }
}

fn now_ms() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0)
}

fn usage() -> &'static str {
    "jotnar-gpu-runner — host-side HIP/CUDA job runner\n\
     \n\
     usage:\n\
       jotnar-gpu-runner --target hip|cuda [--bind ADDR] [--token SECRET]\n\
                         [--max-frame BYTES] [--cache-dir DIR] [--mdns]\n\
                         [--queue-limit N] [--batch-quantum N]\n\
                         [--gpu-contexts N] [--cpu-slots N]\n\
                         [--arena-bytes N] [--lease-max-ms N]\n\
                         [--lease-state FILE]\n\
     \n\
     The runner compiles and runs Jotnar listings on the local GPU host. Set\n\
     HIPCC / HIP_ARCH for HIP, or NVCC / CUDA_ARCH for CUDA.\n\
     \n\
     The runner is also the capacity authority for its node: it advertises\n\
     capacity in `health`, grants exclusive/shared leases, and keeps them in\n\
     an atomic state file (`<cache-dir>/leases.json` by default)."
}

fn main() -> std::process::ExitCode {
    match real_main() {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{e}");
            std::process::ExitCode::FAILURE
        }
    }
}

fn is_loopback_bind(bind: &str) -> bool {
    if bind == "localhost" {
        return true;
    }
    if let Ok(ip) = bind.parse::<std::net::IpAddr>() {
        return ip.is_loopback();
    }
    if let Ok(addrs) = std::net::ToSocketAddrs::to_socket_addrs(&bind) {
        let ips: Vec<std::net::IpAddr> = addrs.map(|a| a.ip()).collect();
        if !ips.is_empty() {
            return ips.iter().all(|ip| ip.is_loopback());
        }
    }
    false
}

fn real_main() -> Result<(), String> {
    let mut bind = DEFAULT_BIND.to_string();
    let mut token = None;
    let mut target = None;
    let mut max_frame = DEFAULT_MAX_FRAME;
    let mut cache_dir = std::env::temp_dir().join("jotnar-gpu-runner-cache");
    let mut mdns = false;
    let mut warm = true;
    let mut warm_cache_workers = 8usize;
    let mut warm_idle_ms = 300_000u64;
    let mut payload_cache_bytes = 256 * 1024 * 1024usize;
    let mut artifact_cache_entries = 64usize;
    let mut queue_limit = 64usize;
    let mut batch_quantum = 8u64;
    let mut gpu_contexts = 1u64;
    let mut cpu_slots = 0u64;
    let mut arena_bytes = 0u64;
    let mut lease_max_ms = lease::DEFAULT_MAX_LIFETIME_MS;
    let mut lease_state: Option<PathBuf> = None;
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--bind" => {
                i += 1;
                bind = args.get(i).ok_or("--bind needs an address")?.clone();
            }
            "--token" => {
                i += 1;
                token = Some(args.get(i).ok_or("--token needs a value")?.clone());
            }
            "--max-frame" => {
                i += 1;
                max_frame = args
                    .get(i)
                    .ok_or("--max-frame needs a value")?
                    .parse()
                    .map_err(|e| format!("bad --max-frame: {e}"))?;
            }
            "--target" => {
                i += 1;
                let raw = args.get(i).ok_or("--target needs hip or cuda")?;
                target = Some(match Target::parse(raw) {
                    Ok(Target::Hip) | Ok(Target::Cuda) => Target::parse(raw).unwrap(),
                    _ => return Err("runner target must be hip or cuda".to_string()),
                });
            }
            "--cache-dir" => {
                i += 1;
                cache_dir = PathBuf::from(args.get(i).ok_or("--cache-dir needs a path")?);
            }
            "--mdns" => {
                mdns = true;
            }
            "--no-warm" => {
                warm = false;
            }
            "--warm-cache-workers" => {
                i += 1;
                warm_cache_workers = args
                    .get(i)
                    .ok_or("--warm-cache-workers needs a value")?
                    .parse()
                    .map_err(|e| format!("bad --warm-cache-workers: {e}"))?;
            }
            "--warm-idle-ms" => {
                i += 1;
                warm_idle_ms = args
                    .get(i)
                    .ok_or("--warm-idle-ms needs a value")?
                    .parse()
                    .map_err(|e| format!("bad --warm-idle-ms: {e}"))?;
            }
            "--payload-cache-bytes" => {
                i += 1;
                payload_cache_bytes = args
                    .get(i)
                    .ok_or("--payload-cache-bytes needs a value")?
                    .parse()
                    .map_err(|e| format!("bad --payload-cache-bytes: {e}"))?;
            }
            "--artifact-cache-entries" => {
                i += 1;
                artifact_cache_entries = args
                    .get(i)
                    .ok_or("--artifact-cache-entries needs a value")?
                    .parse()
                    .map_err(|e| format!("bad --artifact-cache-entries: {e}"))?;
            }
            "--queue-limit" => {
                i += 1;
                queue_limit = args
                    .get(i)
                    .ok_or("--queue-limit needs a value")?
                    .parse()
                    .map_err(|e| format!("bad --queue-limit: {e}"))?;
            }
            "--batch-quantum" => {
                i += 1;
                batch_quantum = args
                    .get(i)
                    .ok_or("--batch-quantum needs a value")?
                    .parse()
                    .map_err(|e| format!("bad --batch-quantum: {e}"))?;
            }
            "--gpu-contexts" => {
                i += 1;
                gpu_contexts = args
                    .get(i)
                    .ok_or("--gpu-contexts needs a value")?
                    .parse()
                    .map_err(|e| format!("bad --gpu-contexts: {e}"))?;
            }
            "--cpu-slots" => {
                i += 1;
                cpu_slots = args
                    .get(i)
                    .ok_or("--cpu-slots needs a value")?
                    .parse()
                    .map_err(|e| format!("bad --cpu-slots: {e}"))?;
            }
            "--arena-bytes" => {
                i += 1;
                arena_bytes = args
                    .get(i)
                    .ok_or("--arena-bytes needs a value")?
                    .parse()
                    .map_err(|e| format!("bad --arena-bytes: {e}"))?;
            }
            "--lease-max-ms" => {
                i += 1;
                lease_max_ms = args
                    .get(i)
                    .ok_or("--lease-max-ms needs a value")?
                    .parse()
                    .map_err(|e| format!("bad --lease-max-ms: {e}"))?;
            }
            "--lease-state" => {
                i += 1;
                lease_state = Some(PathBuf::from(
                    args.get(i).ok_or("--lease-state needs a path")?,
                ));
            }
            "-h" | "--help" => return Err(usage().to_string()),
            other => return Err(format!("unknown argument '{other}'\n\n{}", usage())),
        }
        i += 1;
    }
    let target = target.ok_or("--target hip|cuda is required")?;
    if token.as_deref().map(str::trim).is_some_and(str::is_empty) {
        return Err("--token must not be empty".to_string());
    }
    if !is_loopback_bind(&bind) && token.is_none() {
        return Err(format!(
            "refusing non-loopback bind {bind} without --token\n\n{}",
            usage()
        ));
    }
    if gpu_contexts == 0 {
        return Err("--gpu-contexts must be at least 1".to_string());
    }
    if lease_max_ms == 0 {
        return Err("--lease-max-ms must be greater than zero".to_string());
    }
    let mut capacity = lease::Capacity::new(gpu_contexts, cpu_slots, lease_max_ms);
    capacity.arena_bytes = if arena_bytes > 0 {
        arena_bytes
    } else {
        std::env::var("JOTNAR_ARENA_BYTES")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(0)
    };
    let lease_path = lease_state.unwrap_or_else(|| cache_dir.join("leases.json"));
    let lease_table =
        lease::LeaseTable::new(target.as_str().to_string(), capacity, Some(lease_path));
    let lease_count = lease_table.accounting(now_ms() as u64).count;
    let mut cfg = Config {
        bind,
        token,
        target,
        max_frame: max_frame.max(1024),
        cache_dir,
        build_lock: Arc::new(Mutex::new(())),
        mdns,
        warm,
        warm_idle: (warm_idle_ms > 0).then(|| Duration::from_millis(warm_idle_ms)),
        warm_cache: Arc::new(Mutex::new(warm::WarmCache::new(warm_cache_workers))),
        sessions: Arc::new(Mutex::new(HashMap::new())),
        session_seq: Arc::new(AtomicU64::new(1)),
        payload_cache: Arc::new(Mutex::new(PayloadCache::new(payload_cache_bytes.max(1)))),
        artifact_cache: Arc::new(Mutex::new(ArtifactCache::new(artifact_cache_entries))),
        jobs: Arc::new(Mutex::new(JobStore::new(RETAIN_JOBS))),
        gate: Arc::new(PriorityGate::new(queue_limit, batch_quantum)),
        leases: Arc::new(Mutex::new(lease_table)),
        self_addr: String::new(),
        started_ms: now_ms() as u64,
    };
    if cfg.warm {
        if let Some(idle) = cfg.warm_idle {
            let cache = Arc::clone(&cfg.warm_cache);
            let tick = idle
                .min(Duration::from_secs(30))
                .max(Duration::from_millis(100));
            let _ = thread::Builder::new()
                .name("jotnar-warm-reaper".to_string())
                .spawn(move || loop {
                    thread::sleep(tick);
                    let dropped = {
                        let mut cache = cache.lock().unwrap_or_else(|e| e.into_inner());
                        cache.remove_idle(idle, Instant::now())
                    };
                    drop(dropped);
                });
        }
    }
    let listener = TcpListener::bind(&cfg.bind).map_err(|e| format!("bind {}: {e}", cfg.bind))?;
    let port = listener
        .local_addr()
        .map_err(|e| format!("bound address: {e}"))?
        .port();
    let host = cfg
        .bind
        .rsplit_once(':')
        .map(|(h, _)| h)
        .unwrap_or("127.0.0.1");
    let host = match host {
        "0.0.0.0" => "127.0.0.1",
        "[::]" => "[::1]",
        other => other,
    };
    cfg.self_addr = format!("{host}:{port}");
    let _mdns = if cfg.mdns {
        match start_mdns(&cfg, port) {
            Ok(daemon) => {
                eprintln!(
                    "mdns: advertising _jotnar-gpu._tcp on port {port} as {}",
                    cfg.target.as_str()
                );
                Some(daemon)
            }
            Err(e) => {
                eprintln!("mdns unavailable: {e}");
                None
            }
        }
    } else {
        None
    };
    eprintln!(
        "gpu-runner target={} bind={} runtime={}",
        cfg.target.as_str(),
        cfg.bind,
        RUNTIME_VERSION
    );
    eprintln!(
        "gpu-runner capacity: gpu_contexts={} cpu_slots={} max_lifetime_ms={} leases={} state={:?}",
        capacity.gpu_contexts,
        capacity.cpu_slots,
        capacity.max_lifetime_ms,
        lease_count,
        cfg.leases
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .path()
            .map(|p| p.display().to_string())
    );
    for conn in listener.incoming() {
        match conn {
            Ok(stream) => {
                let cfg = cfg.clone();
                thread::spawn(move || {
                    if let Err(e) = handle(stream, &cfg) {
                        eprintln!("gpu-runner request: {e}");
                    }
                });
            }
            Err(e) => eprintln!("gpu-runner accept: {e}"),
        }
    }
    Ok(())
}

fn start_mdns(cfg: &Config, port: u16) -> Result<ServiceDaemon, String> {
    let daemon = ServiceDaemon::new().map_err(|e| e.to_string())?;
    let mut props = HashMap::new();
    props.insert("target".to_string(), cfg.target.as_str().to_string());
    props.insert(
        "arch".to_string(),
        if cfg.target == Target::Hip {
            std::env::var("HIP_ARCH").unwrap_or_default()
        } else {
            std::env::var("CUDA_ARCH").unwrap_or_default()
        },
    );
    props.insert(
        "toolchain".to_string(),
        if cfg.target == Target::Hip {
            "hipcc".to_string()
        } else {
            "nvcc".to_string()
        },
    );
    props.insert(
        "auth".to_string(),
        if cfg.token.is_some() {
            "required".to_string()
        } else {
            "none".to_string()
        },
    );
    props.insert("runtime_version".to_string(), RUNTIME_VERSION.to_string());
    props.insert("pid".to_string(), std::process::id().to_string());
    let host = format!(
        "jotnar-gpu-{}-{}.local.",
        cfg.target.as_str(),
        std::process::id()
    );
    let instance = format!("Jotnar GPU {} {}", cfg.target.as_str(), std::process::id());
    let info = ServiceInfo::new("_jotnar-gpu._tcp.local.", &instance, &host, "", port, props)
        .map_err(|e| e.to_string())?
        .enable_addr_auto();
    daemon.register(info).map_err(|e| e.to_string())?;
    Ok(daemon)
}

fn handle(mut stream: TcpStream, cfg: &Config) -> Result<(), String> {
    let _ = stream.set_nodelay(true);
    loop {
        match handle_one(&mut stream, cfg) {
            Ok(()) => {}
            Err(e)
                if e.contains("failed to fill whole buffer")
                    || e.contains("Connection reset")
                    || e.contains("Broken pipe") =>
            {
                return Ok(())
            }
            Err(e) => return Err(e),
        }
    }
}

fn handle_one(stream: &mut TcpStream, cfg: &Config) -> Result<(), String> {
    let mut len = [0u8; 4];
    stream
        .read_exact(&mut len)
        .map_err(|e| format!("read frame header: {e}"))?;
    let n = u32::from_be_bytes(len) as usize;
    if n > cfg.max_frame {
        return Err(format!("frame {n} exceeds max {}", cfg.max_frame));
    }
    let mut body = vec![0u8; n];
    stream
        .read_exact(&mut body)
        .map_err(|e| format!("read frame body: {e}"))?;
    let mut frame = Vec::with_capacity(4 + n);
    frame.extend_from_slice(&len);
    frame.extend_from_slice(&body);
    let (header, payload) = decode_frame(&frame).map_err(|e| format!("bad frame: {e}"))?;
    let id = header.get("id").cloned().unwrap_or(json!(0));
    if let Some(want) = &cfg.token {
        let got = header.get("auth").and_then(|x| x.as_str()).unwrap_or("");
        if want.trim().is_empty() || got != want.as_str() {
            return send_error(stream, &id, "unauthorized", "bad or missing auth token");
        }
    }
    match header.get("type").and_then(|x| x.as_str()).unwrap_or("") {
        "ping" => {
            let arch = if cfg.target == Target::Hip {
                std::env::var("HIP_ARCH").unwrap_or_default()
            } else {
                std::env::var("CUDA_ARCH").unwrap_or_default()
            };
            let toolchain = if cfg.target == Target::Hip {
                "hipcc"
            } else {
                "nvcc"
            };
            send(
                stream,
                &json!({
                    "v": PROTO_V,
                    "id": id,
                    "type": "pong",
                    "ok": true,
                    "target": cfg.target.as_str(),
                    "toolchain": toolchain,
                    "arch": arch,
                    "runtime_version": RUNTIME_VERSION,
                }),
                &[],
            )
        }
        "health" => {
            if let Err(e) = send_health(stream, cfg, &id) {
                send_error(stream, &id, "health-failed", &e)?;
            }
            Ok(())
        }
        "lease-request" => {
            if let Err(e) = lease_request(stream, cfg, &id, &header) {
                send_error(stream, &id, "lease-request-failed", &e)?;
            }
            Ok(())
        }
        "lease-renew" => {
            if let Err(e) = lease_renew(stream, cfg, &id, &header) {
                send_error(stream, &id, "lease-renew-failed", &e)?;
            }
            Ok(())
        }
        "lease-release" => {
            if let Err(e) = lease_release(stream, cfg, &id, &header) {
                send_error(stream, &id, "lease-release-failed", &e)?;
            }
            Ok(())
        }
        "lease-list" => {
            if let Err(e) = lease_list(stream, cfg, &id) {
                send_error(stream, &id, "lease-list-failed", &e)?;
            }
            Ok(())
        }
        "payload-put" => {
            let pid = format!("{:016x}", hash_bytes(payload));
            let cached = {
                let cache = cfg.payload_cache.lock().unwrap_or_else(|e| e.into_inner());
                cache.get(&pid).is_some()
            };
            if !cached {
                let parsed: Json = match serde_json::from_slice(payload) {
                    Ok(v) => v,
                    Err(e) => return send_error(stream, &id, "bad-payload", &format!("{e}")),
                };
                let feeds = match feeds_from_json(&parsed) {
                    Ok(f) => f,
                    Err(e) => return send_error(stream, &id, "bad-payload", &e.to_string()),
                };
                let mut cache = cfg.payload_cache.lock().unwrap_or_else(|e| e.into_inner());
                cache.put(pid.clone(), feeds, payload.len());
            }
            send(
                stream,
                &json!({
                    "v": PROTO_V,
                    "id": id,
                    "type": "payload-ok",
                    "ok": true,
                    "payload_id": pid,
                    "bytes": payload.len(),
                }),
                &[],
            )
        }
        "submit" => {
            if let Err(e) = submit_job(stream, cfg, &id, &header, payload) {
                send_error(stream, &id, "submit-failed", &e)?;
            }
            Ok(())
        }
        "job-status" => {
            if let Err(e) = job_status(stream, cfg, &id, &header) {
                let code = if e.starts_with("unknown job") {
                    "unknown-job"
                } else {
                    "job-status-failed"
                };
                send_error(stream, &id, code, &e)?;
            }
            Ok(())
        }
        "job-result" => {
            if let Err(e) = job_result(stream, cfg, &id, &header) {
                let code = if e.starts_with("unknown job") {
                    "unknown-job"
                } else {
                    "job-result-failed"
                };
                send_error(stream, &id, code, &e)?;
            }
            Ok(())
        }
        "job-cancel" => {
            if let Err(e) = job_cancel(stream, cfg, &id, &header) {
                let code = if e.starts_with("unknown job") {
                    "unknown-job"
                } else {
                    "job-cancel-failed"
                };
                send_error(stream, &id, code, &e)?;
            }
            Ok(())
        }
        "run" => {
            if let Err(e) = run(stream, cfg, &id, &header, payload) {
                send_error(stream, &id, "run-failed", &e)?;
            }
            Ok(())
        }
        "run-batch" => {
            if let Err(e) = run_batch(stream, cfg, &id, &header, payload) {
                send_error(stream, &id, "run-batch-failed", &e)?;
            }
            Ok(())
        }
        "warm-prepare" => {
            if let Err(e) = warm_prepare(stream, cfg, &id, &header, payload) {
                send_error(stream, &id, "warm-prepare-failed", &e)?;
            }
            Ok(())
        }
        "session-open" => {
            if let Err(e) = session_open(stream, cfg, &id, &header, payload) {
                send_error(stream, &id, "session-open-failed", &e)?;
            }
            Ok(())
        }
        "session-frame" => {
            if let Err(e) = session_frame(stream, cfg, &id, &header, payload) {
                send_error(stream, &id, "session-frame-failed", &e)?;
            }
            Ok(())
        }
        "session-close" => {
            if let Err(e) = session_close(stream, cfg, &id, &header) {
                send_error(stream, &id, "session-close-failed", &e)?;
            }
            Ok(())
        }
        other => send_error(
            stream,
            &id,
            "unknown-type",
            &format!("no such message {other:?}"),
        ),
    }
}

fn send_health(stream: &mut TcpStream, cfg: &Config, id: &Json) -> Result<(), String> {
    let now = now_ms();
    let (queued, running, retained, jobs) = {
        let store = cfg.jobs.lock().unwrap_or_else(|e| e.into_inner());
        let mut jobs = Vec::new();
        for job_id in store.order.iter().rev().take(32) {
            let Some(job) = store.jobs.get(job_id) else {
                continue;
            };
            let elapsed_ms = match (job.started_ms, job.finished_ms) {
                (Some(started), Some(finished)) => Some(finished.saturating_sub(started)),
                (Some(started), None) => Some(now.saturating_sub(started)),
                _ => None,
            };
            let late_ms = match (job.finished_ms, job.deadline_ms) {
                (Some(finished), Some(deadline)) => Some(finished as i64 - deadline as i64),
                _ => None,
            };
            jobs.push(json!({
                "id": job.id,
                "class": job.class,
                "job_class": job.class,
                "priority": class_priority(&job.class),
                "reservation": job.reservation,
                "lease_id": job.lease_id,
                "deadline_ms": job.deadline_ms,
                "late_ms": late_ms,
                "state": job.state,
                "created_ms": job.created_ms as u64,
                "started_ms": job.started_ms.map(|v| v as u64),
                "finished_ms": job.finished_ms.map(|v| v as u64),
                "elapsed_ms": elapsed_ms.map(|v| v as u64),
            }));
        }
        jobs.reverse();
        let queued = store.jobs.values().filter(|j| j.state == "queued").count();
        let running = store.jobs.values().filter(|j| j.state == "running").count();
        (queued, running, store.jobs.len(), jobs)
    };
    let warm_workers = cfg
        .warm_cache
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .len();
    let (sessions, session_arena) = {
        let map = cfg.sessions.lock().unwrap_or_else(|e| e.into_inner());
        (
            map.len(),
            map.values().map(|s| s.arena_bytes).sum::<u64>(),
        )
    };
    let (queue, served_interactive) = cfg.gate.view();
    let arch = if cfg.target == Target::Hip {
        std::env::var("HIP_ARCH").unwrap_or_default()
    } else {
        std::env::var("CUDA_ARCH").unwrap_or_default()
    };
    let toolchain = if cfg.target == Target::Hip {
        "hipcc"
    } else {
        "nvcc"
    };
    let now_u64 = now as u64;
    let (capacity, leases) = {
        let mut table = cfg.leases.lock().unwrap_or_else(|e| e.into_inner());
        table.sweep(now_u64);
        let cap = table.capacity();
        (
            json!({
                "schema": lease::CAPACITY_SCHEMA,
                "gpu_contexts": cap.gpu_contexts,
                "cpu_slots": cap.cpu_slots,
                "arena_bytes": cap.arena_bytes,
                "workers": 1,
                "queue": cfg.gate.limit,
                "max_frame": cfg.max_frame,
                "max_lifetime_ms": cap.max_lifetime_ms,
            }),
            table.summary_json(now_u64),
        )
    };
    send(
        stream,
        &json!({
            "v": PROTO_V,
            "id": id,
            "type": "health-ok",
            "ok": true,
            "schema": "jotnar.executor.health/2",
            "kind": "gpu",
            "node_id": format!("Jotnar GPU {} {}", cfg.target.as_str(), std::process::id()),
            "target": cfg.target.as_str(),
            "arch": arch,
            "toolchain": toolchain,
            "runtime_version": RUNTIME_VERSION,
            "ts_ms": now as u64,
            "uptime_ms": (now as u64).saturating_sub(cfg.started_ms),
            "limits": {
                "workers": 1,
                "queue": cfg.gate.limit,
                "max_frame": cfg.max_frame,
            },
            "capacity": capacity,
            "leases": leases,
            "activity": {
                "queued": queued,
                "running": running,
                "retained": retained,
                "warm_workers": warm_workers,
                "warm_artifacts": warm_workers,
                "sessions": sessions,
                "session_arena_bytes": session_arena,
                "queued_interactive": queue.interactive,
                "queued_serving": queue.serving,
                "queued_batch": queue.batch,
                "served_interactive": served_interactive,
                "batch_quantum": cfg.gate.batch_quantum,
            },
            "jobs": jobs,
        }),
        &[],
    )
}

fn lease_now() -> u64 {
    now_ms() as u64
}

fn parse_lease_request(header: &Json) -> Result<lease::LeaseRequest, lease::LeaseError> {
    let owner = header
        .get("owner")
        .and_then(|x| x.as_str())
        .ok_or_else(|| lease::LeaseError::BadRequest("lease-request needs owner".to_string()))?;
    let raw = header
        .get("reservation")
        .and_then(|x| x.as_str())
        .ok_or_else(|| {
            lease::LeaseError::BadRequest(
                "lease-request needs reservation (exclusive|shared)".to_string(),
            )
        })?;
    let reservation = lease::Reservation::parse(raw).ok_or_else(|| {
        lease::LeaseError::BadRequest(format!("reservation must be exclusive|shared, got {raw:?}"))
    })?;
    Ok(lease::LeaseRequest {
        owner: owner.to_string(),
        target: header
            .get("target")
            .and_then(|x| x.as_str())
            .map(str::to_string),
        reservation,
        gpu_contexts: header.get("gpu_contexts").and_then(Json::as_u64),
        cpu_slots: header.get("cpu_slots").and_then(Json::as_u64),
        arena_bytes: header.get("arena_bytes").and_then(Json::as_u64),
        deadline_ms: header.get("deadline_ms").and_then(Json::as_u64),
        lifetime_ms: header.get("lifetime_ms").and_then(Json::as_u64),
    })
}

fn lease_capacity_json(table: &lease::LeaseTable, now: u64) -> Json {
    let cap = table.capacity();
    let acc = table.accounting(now);
    json!({
        "schema": lease::CAPACITY_SCHEMA,
        "gpu_contexts": cap.gpu_contexts,
        "cpu_slots": cap.cpu_slots,
        "arena_bytes": cap.arena_bytes,
        "reserved_contexts": acc.reserved_contexts,
        "available_contexts": acc.available_contexts,
        "reserved_cpu_slots": acc.reserved_cpu_slots,
        "available_cpu_slots": acc.available_cpu_slots,
    })
}

fn send_lease_error(
    stream: &mut TcpStream,
    id: &Json,
    err: &lease::LeaseError,
) -> Result<(), String> {
    let mut error = json!({"code": err.code(), "msg": err.message()});
    if let Some(holder) = err.holder() {
        error["holder"] = holder;
    }
    send(
        stream,
        &json!({
            "v": PROTO_V,
            "id": id,
            "type": "error",
            "ok": false,
            "error": error,
        }),
        &[],
    )
}

fn lease_grant_json(
    typ: &str,
    id: &Json,
    lease: &lease::Lease,
    capacity: Json,
    summary: Json,
) -> Json {
    let mut out = lease.to_json();
    if let Some(obj) = out.as_object_mut() {
        obj.insert("v".into(), json!(PROTO_V));
        obj.insert("id".into(), id.clone());
        obj.insert("type".into(), json!(typ));
        obj.insert("ok".into(), json!(true));
        obj.insert("capacity".into(), capacity);
        obj.insert("leases".into(), summary);
    }
    out
}

fn lease_request(
    stream: &mut TcpStream,
    cfg: &Config,
    id: &Json,
    header: &Json,
) -> Result<(), String> {
    let req = match parse_lease_request(header) {
        Ok(req) => req,
        Err(e) => return send_lease_error(stream, id, &e),
    };
    let now = lease_now();
    let outcome = {
        let mut table = cfg.leases.lock().unwrap_or_else(|e| e.into_inner());
        table.request(req, now).map(|lease| {
            (
                lease,
                lease_capacity_json(&table, now),
                table.summary_json(now),
            )
        })
    };
    match outcome {
        Ok((lease, capacity, summary)) => send(
            stream,
            &lease_grant_json("lease-granted", id, &lease, capacity, summary),
            &[],
        ),
        Err(e) => send_lease_error(stream, id, &e),
    }
}

fn lease_renew(
    stream: &mut TcpStream,
    cfg: &Config,
    id: &Json,
    header: &Json,
) -> Result<(), String> {
    let Some(lease_id) = header.get("lease_id").and_then(|x| x.as_str()) else {
        return send_error(stream, id, "bad-request", "lease-renew needs lease_id");
    };
    let Some(owner) = header.get("owner").and_then(|x| x.as_str()) else {
        return send_error(stream, id, "bad-request", "lease-renew needs owner");
    };
    let lifetime = header.get("lifetime_ms").and_then(Json::as_u64);
    let now = lease_now();
    let outcome = {
        let mut table = cfg.leases.lock().unwrap_or_else(|e| e.into_inner());
        table.renew(lease_id, owner, lifetime, now).map(|lease| {
            (
                lease,
                lease_capacity_json(&table, now),
                table.summary_json(now),
            )
        })
    };
    match outcome {
        Ok((lease, capacity, summary)) => send(
            stream,
            &lease_grant_json("lease-renewed", id, &lease, capacity, summary),
            &[],
        ),
        Err(e) => send_lease_error(stream, id, &e),
    }
}

fn lease_release(
    stream: &mut TcpStream,
    cfg: &Config,
    id: &Json,
    header: &Json,
) -> Result<(), String> {
    let Some(lease_id) = header.get("lease_id").and_then(|x| x.as_str()) else {
        return send_error(stream, id, "bad-request", "lease-release needs lease_id");
    };
    let Some(owner) = header.get("owner").and_then(|x| x.as_str()) else {
        return send_error(stream, id, "bad-request", "lease-release needs owner");
    };
    let now = lease_now();
    let outcome = {
        let mut table = cfg.leases.lock().unwrap_or_else(|e| e.into_inner());
        table.release(lease_id, owner, now).map(|lease| {
            (
                lease,
                lease_capacity_json(&table, now),
                table.summary_json(now),
            )
        })
    };
    match outcome {
        Ok((lease, capacity, summary)) => {
            let mut reply = lease_grant_json("lease-released", id, &lease, capacity, summary);
            if let Some(obj) = reply.as_object_mut() {
                obj.insert("released_ms".into(), json!(now));
            }
            send(stream, &reply, &[])
        }
        Err(e) => send_lease_error(stream, id, &e),
    }
}

fn lease_list(stream: &mut TcpStream, cfg: &Config, id: &Json) -> Result<(), String> {
    let now = lease_now();
    let (target, capacity, summary, leases) = {
        let mut table = cfg.leases.lock().unwrap_or_else(|e| e.into_inner());
        table.sweep(now);
        (
            table.target().to_string(),
            lease_capacity_json(&table, now),
            table.summary_json(now),
            table
                .list(now)
                .iter()
                .map(lease::Lease::to_json)
                .collect::<Vec<_>>(),
        )
    };
    send(
        stream,
        &json!({
            "v": PROTO_V,
            "id": id,
            "type": "lease-list-ok",
            "ok": true,
            "schema": lease::LEASE_STATE_SCHEMA,
            "target": target,
            "ts_ms": now,
            "capacity": capacity,
            "summary": summary,
            "leases": leases,
        }),
        &[],
    )
}

fn body_head(payload: &[u8], binary: bool) -> Result<Json, String> {
    if binary {
        let pos = payload
            .iter()
            .position(|b| *b == b'\n')
            .ok_or("binary body needs a JSON metadata line")?;
        serde_json::from_slice(&payload[..pos]).map_err(|e| format!("bad metadata line: {e}"))
    } else {
        serde_json::from_slice(payload).map_err(|e| format!("bad body: {e}"))
    }
}

fn submit_job(
    stream: &mut TcpStream,
    cfg: &Config,
    id: &Json,
    header: &Json,
    payload: &[u8],
) -> Result<(), String> {
    let outputs: Vec<String> = header
        .get("outputs")
        .and_then(|x| x.as_array())
        .ok_or("submit needs outputs[]")?
        .iter()
        .map(|x| {
            x.as_str()
                .map(|s| s.to_string())
                .ok_or("outputs must be strings")
        })
        .collect::<Result<_, _>>()?;
    if outputs.is_empty() {
        return send_error(
            stream,
            id,
            "bad-request",
            "submit needs at least one output",
        );
    }
    let frames = header.get("frames").and_then(|x| x.as_u64()).unwrap_or(1) as usize;
    if frames == 0 || frames > MAX_BATCH_FRAMES {
        return send_error(
            stream,
            id,
            "bad-request",
            &format!("submit frames must be 1..={MAX_BATCH_FRAMES}"),
        );
    }
    let binary_payload = header.get("payload_format").and_then(|x| x.as_str()) == Some("binary");
    let body = body_head(payload, binary_payload)?;
    let listing = body
        .get("listing")
        .and_then(|x| x.as_str())
        .ok_or("submit body needs listing")?;
    let _ = listing;
    let typ = if frames > 1 { "run-batch" } else { "run" };
    let mut inner = json!({
        "v": PROTO_V,
        "id": 1,
        "type": typ,
        "target": cfg.target.as_str(),
        "outputs": outputs,
    });
    if binary_payload {
        inner["payload_format"] = json!("binary");
    }
    if frames > 1 {
        inner["frames"] = json!(frames);
    }
    if let Some(pid) = header
        .get("payload_id")
        .or_else(|| body.get("payload_id"))
        .and_then(|x| x.as_str())
    {
        inner["payload_id"] = json!(pid);
    }
    if let Some(fmt) = header.get("output_format").and_then(|x| x.as_str()) {
        inner["output_format"] = json!(fmt);
    }
    if let Some(u8_output) = header.get("output_u8").and_then(|x| x.as_bool()) {
        inner["output_u8"] = json!(u8_output);
    }
    if let Some(warm) = header.get("warm").and_then(|x| x.as_bool()) {
        inner["warm"] = json!(warm);
    }
    if let Some(token) = &cfg.token {
        inner["auth"] = json!(token);
    }
    let inner_body = payload.to_vec();
    let class = normalize_class(
        header
            .get("job_class")
            .and_then(|x| x.as_str())
            .or_else(|| header.get("class").and_then(|x| x.as_str())),
    );
    let reservation = header
        .get("reservation")
        .and_then(|x| x.as_str())
        .map(str::to_string);
    let lease_id = header
        .get("lease_id")
        .and_then(|x| x.as_str())
        .map(str::to_string);
    let deadline_ms = header.get("deadline_ms").and_then(|x| x.as_u64());
    let job_id = {
        let mut store = cfg.jobs.lock().unwrap_or_else(|e| e.into_inner());
        store.next_id()
    };
    let view = match cfg.gate.try_enqueue_with(class, &job_id, deadline_ms) {
        Ok(view) => view,
        Err(view) => {
            return send_error(
                stream,
                id,
                "queue-full",
                &format!(
                    "runner queue is full ({} queued: {} interactive, {} serving, {} batch); retry",
                    view.depth, view.interactive, view.serving, view.batch
                ),
            );
        }
    };
    let cancel = Arc::new(AtomicBool::new(false));
    {
        let mut store = cfg.jobs.lock().unwrap_or_else(|e| e.into_inner());
        store.insert(AsyncJob {
            id: job_id.clone(),
            class: class.to_string(),
            reservation: reservation.clone(),
            lease_id: lease_id.clone(),
            deadline_ms,
            state: "queued".to_string(),
            error: None,
            created_ms: now_ms(),
            started_ms: None,
            finished_ms: None,
            result_header: None,
            result_body: Vec::new(),
            cancel: cancel.clone(),
        });
    }
    let thread_cfg = cfg.clone();
    let thread_inner = inner.clone();
    let thread_id = job_id.clone();
    thread::spawn(move || {
        thread_cfg.gate.wait_turn(&thread_id);
        let _turn = TurnGuard {
            gate: Arc::clone(&thread_cfg.gate),
            job_id: thread_id.clone(),
        };
        if cancel.load(Ordering::SeqCst) {
            finish_job(&thread_cfg, &thread_id, "canceled", None, None, Vec::new());
            return;
        }
        mark_running(&thread_cfg, &thread_id);
        let result = self_request(&thread_cfg, &thread_inner, &inner_body);
        match result {
            Ok((reply, body)) if reply.get("ok").and_then(|x| x.as_bool()) == Some(true) => {
                finish_job(&thread_cfg, &thread_id, "done", None, Some(reply), body);
            }
            Ok((reply, _)) => {
                let err = reply
                    .get("error")
                    .cloned()
                    .map(|e| e.to_string())
                    .unwrap_or_else(|| reply.to_string());
                finish_job(
                    &thread_cfg,
                    &thread_id,
                    "failed",
                    Some(err),
                    None,
                    Vec::new(),
                );
            }
            Err(e) => finish_job(&thread_cfg, &thread_id, "failed", Some(e), None, Vec::new()),
        }
    });

    send(
        stream,
        &json!({
            "v": PROTO_V,
            "id": id,
            "type": "submit-ok",
            "ok": true,
            "job_id": job_id,
            "state": "queued",
            "class": class,
            "job_class": class,
            "priority": class_priority(class),
            "reservation": reservation,
            "lease_id": lease_id,
            "deadline_ms": deadline_ms,
            "queue_depth": view.depth,
            "queued_interactive": view.interactive,
            "queued_serving": view.serving,
            "queued_batch": view.batch,
        }),
        &[],
    )
}

fn mark_running(cfg: &Config, job_id: &str) {
    let mut store = cfg.jobs.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(job) = store.jobs.get_mut(job_id) {
        job.state = "running".to_string();
        job.started_ms = Some(now_ms());
    }
}

fn finish_job(
    cfg: &Config,
    job_id: &str,
    state: &str,
    error: Option<String>,
    header: Option<Json>,
    body: Vec<u8>,
) {
    let mut store = cfg.jobs.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(job) = store.jobs.get_mut(job_id) {
        job.state = state.to_string();
        job.error = error;
        job.finished_ms = Some(now_ms());
        job.result_header = header;
        job.result_body = body;
    }
}

fn self_request(cfg: &Config, header: &Json, body: &[u8]) -> Result<(Json, Vec<u8>), String> {
    let addrs = cfg
        .self_addr
        .to_socket_addrs()
        .map_err(|e| format!("resolve {}: {e}", cfg.self_addr))?;
    let mut last = None;
    let mut stream = None;
    for addr in addrs {
        match TcpStream::connect_timeout(&addr, Duration::from_secs(3)) {
            Ok(s) => {
                stream = Some(s);
                break;
            }
            Err(e) => last = Some(e),
        }
    }
    let mut stream = stream.ok_or_else(|| {
        format!(
            "connect {}: {}",
            cfg.self_addr,
            last.map(|e| e.to_string()).unwrap_or_default()
        )
    })?;
    let _ = stream.set_read_timeout(Some(Duration::from_secs(600)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(600)));
    let frame = encode_frame(header, body).map_err(|e| e.to_string())?;
    stream
        .write_all(&frame)
        .map_err(|e| format!("write: {e}"))?;
    let mut hdr = [0u8; 4];
    stream
        .read_exact(&mut hdr)
        .map_err(|e| format!("read header: {e}"))?;
    let n = u32::from_be_bytes(hdr) as usize;
    if n > 2 * 1024 * 1024 * 1024 {
        return Err("response too large".to_string());
    }
    let mut buf = vec![0u8; n];
    stream
        .read_exact(&mut buf)
        .map_err(|e| format!("read body: {e}"))?;
    let mut full = Vec::with_capacity(4 + n);
    full.extend_from_slice(&hdr);
    full.extend_from_slice(&buf);
    decode_frame(&full)
        .map(|(header, payload)| (header, payload.to_vec()))
        .map_err(|e| e.to_string())
}

fn job_status(
    stream: &mut TcpStream,
    cfg: &Config,
    id: &Json,
    header: &Json,
) -> Result<(), String> {
    let job_id = header
        .get("job_id")
        .and_then(|x| x.as_str())
        .ok_or("job-status needs job_id")?;
    let store = cfg.jobs.lock().unwrap_or_else(|e| e.into_inner());
    let job = store
        .jobs
        .get(job_id)
        .ok_or_else(|| format!("unknown job {job_id:?}"))?;
    send(
        stream,
        &json!({
            "v": PROTO_V,
            "id": id,
            "type": "job-status-ok",
            "ok": true,
            "job": {
                "id": job.id,
                "state": job.state,
                "error": job.error,
                "created_ms": job.created_ms,
                "started_ms": job.started_ms,
                "finished_ms": job.finished_ms,
                "bytes": job.result_body.len(),
            },
        }),
        &[],
    )
}

fn job_result(
    stream: &mut TcpStream,
    cfg: &Config,
    id: &Json,
    header: &Json,
) -> Result<(), String> {
    let job_id = header
        .get("job_id")
        .and_then(|x| x.as_str())
        .ok_or("job-result needs job_id")?;
    let (state, error, reply, body) = {
        let store = cfg.jobs.lock().unwrap_or_else(|e| e.into_inner());
        let job = store
            .jobs
            .get(job_id)
            .ok_or_else(|| format!("unknown job {job_id:?}"))?;
        (
            job.state.clone(),
            job.error.clone(),
            job.result_header.clone(),
            job.result_body.clone(),
        )
    };
    if state != "done" {
        return send_error(
            stream,
            id,
            if state == "failed" {
                "job-failed"
            } else {
                "not-ready"
            },
            &error.unwrap_or_else(|| format!("job is {state}")),
        );
    }
    let mut reply = reply.ok_or("job has no result")?;
    if let Some(o) = reply.as_object_mut() {
        o.insert("id".into(), id.clone());
        o.insert("type".into(), json!("job-result-ok"));
        o.insert("ok".into(), json!(true));
        o.insert("job_id".into(), json!(job_id));
    }
    send(stream, &reply, &body)
}

fn job_cancel(
    stream: &mut TcpStream,
    cfg: &Config,
    id: &Json,
    header: &Json,
) -> Result<(), String> {
    let job_id = header
        .get("job_id")
        .and_then(|x| x.as_str())
        .ok_or("job-cancel needs job_id")?;
    let mut store = cfg.jobs.lock().unwrap_or_else(|e| e.into_inner());
    let job = store
        .jobs
        .get_mut(job_id)
        .ok_or_else(|| format!("unknown job {job_id:?}"))?;
    let previous = job.state.clone();
    let accepted = if previous == "queued" {
        job.cancel.store(true, Ordering::SeqCst);
        job.state = "canceled".to_string();
        job.finished_ms = Some(now_ms());
        true
    } else if previous == "running" {
        job.cancel.store(true, Ordering::SeqCst);
        false
    } else {
        false
    };
    send(
        stream,
        &json!({
            "v": PROTO_V,
            "id": id,
            "type": "job-cancel-ok",
            "ok": true,
            "job_id": job_id,
            "accepted": accepted,
            "previous": previous,
            "state": job.state,
        }),
        &[],
    )
}

fn run(
    stream: &mut TcpStream,
    cfg: &Config,
    id: &Json,
    header: &Json,
    payload: &[u8],
) -> Result<(), String> {
    run_impl(stream, cfg, id, header, payload, 1, false, false, false)
}

fn run_batch(
    stream: &mut TcpStream,
    cfg: &Config,
    id: &Json,
    header: &Json,
    payload: &[u8],
) -> Result<(), String> {
    let frames = header
        .get("frames")
        .and_then(|x| x.as_u64())
        .ok_or("run-batch needs frames")? as usize;
    if frames == 0 || frames > MAX_BATCH_FRAMES {
        return send_error(
            stream,
            id,
            "bad-request",
            &format!("run-batch frames must be 1..={MAX_BATCH_FRAMES}"),
        );
    }
    run_impl(stream, cfg, id, header, payload, frames, true, false, false)
}

fn warm_prepare(
    stream: &mut TcpStream,
    cfg: &Config,
    id: &Json,
    header: &Json,
    payload: &[u8],
) -> Result<(), String> {
    let warmup = header
        .get("warmup")
        .and_then(|x| x.as_bool())
        .unwrap_or(true);
    run_impl(stream, cfg, id, header, payload, 1, false, true, warmup)
}


/// Optional HIP residency plan: {"slots": N, "resident": K}.
fn parse_page(header: &Json) -> Option<(usize, usize)> {
    header
        .get("residency")
        .or_else(|| header.get("page"))
        .and_then(|p| {
            let slots = p.get("slots")?.as_u64()? as usize;
            let resident = p
                .get("resident")
                .and_then(|x| x.as_u64())
                .unwrap_or(0) as usize;
            Some((slots, resident))
        })
}

struct BuildJob {
    artifact: Arc<Artifact>,
    exe: PathBuf,
    key: String,
    compile_ms: u128,
    build_ms: u128,
    cache_hit: bool,
}

/// Compile a listing and build its executable, sharing the artifact and build
/// caches with `run`. `feeds` supplies kinds and shapes for the artifact key;
/// execution decides what bytes or paths each input gets.
fn build_job(
    cfg: &Config,
    listing: &str,
    feeds: &Feeds,
    outputs: &[String],
    use_fp16: bool,
    page: Option<(usize, usize)>,
) -> Result<BuildJob, String> {
    let opts = CompileOptions {
        target: cfg.target,
        outputs: outputs.to_vec(),
        asm: AsmOptions::new("."),
        use_fp16,
    };
    let artifact_key = artifact_key(listing, outputs, feeds, use_fp16, cfg.target, page);
    let cached_art = {
        let mut cache = cfg.artifact_cache.lock().unwrap_or_else(|e| e.into_inner());
        cache.get(&artifact_key)
    };
    let (artifact, compile_ms) = if let Some(artifact) = cached_art {
        (artifact, 0)
    } else {
        let t0 = Instant::now();
        let artifact = Arc::new(
            compile_program(listing, &opts, feeds.clone())
                .map_err(|e| format!("compile: {e}"))?,
        );
        let compile_ms = t0.elapsed().as_millis();
        let mut cache = cfg.artifact_cache.lock().unwrap_or_else(|e| e.into_inner());
        cache.put(artifact_key, artifact.clone());
        (artifact, compile_ms)
    };
    let key = cache_key(&artifact.source, cfg.target, use_fp16, page);
    let cache = cfg.cache_dir.join(&key);
    let exe = cache.join("job");
    let t_build = Instant::now();
    let mut cache_hit = exe.is_file();
    if !cache_hit {
        let _guard = cfg.build_lock.lock().unwrap_or_else(|e| e.into_inner());
        if !exe.is_file() {
            fs::create_dir_all(&cache)
                .map_err(|e| format!("cache dir {}: {e}", cache.display()))?;
            build_with_page(&artifact.source, &cache, "job", cfg.target, page)
                .map_err(|e| format!("build: {e}"))?;
        } else {
            cache_hit = true;
        }
    }
    Ok(BuildJob {
        artifact,
        exe,
        key,
        compile_ms,
        build_ms: t_build.elapsed().as_millis(),
        cache_hit,
    })
}

fn half_inputs(artifact: &Artifact) -> Vec<String> {
    artifact
        .config
        .get("half_inputs")
        .map(|s| {
            s.split(',')
                .filter(|x| !x.is_empty())
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default()
}

fn serve_stream_names(artifact: &Artifact, plural: &str, singular: &str) -> Vec<String> {
    artifact
        .config
        .get(plural)
        .or_else(|| artifact.config.get(singular))
        .map(|s| {
            s.split(',')
                .map(str::trim)
                .filter(|x| !x.is_empty())
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default()
}

fn stream_bytes(artifact: &Artifact, name: &str, half: &[String]) -> Result<usize, String> {
    let info = artifact
        .streams
        .get(name)
        .ok_or_else(|| format!("no stream info for {name:?}"))?;
    let mut elems = 1usize;
    for dim in &info.shape {
        let d = dim.ok_or_else(|| format!("stream {name:?} needs a static shape"))?;
        elems = elems
            .checked_mul(d)
            .ok_or_else(|| format!("stream {name:?} shape overflows"))?;
    }
    let width = match info.kind {
        CKind::F => {
            if half.iter().any(|h| h == name) {
                2
            } else {
                4
            }
        }
        CKind::I => 8,
        CKind::T => return Err(format!("serve sessions do not support T stream {name:?}")),
    };
    Ok(elems * width)
}

fn kind_label(kind: CKind) -> &'static str {
    match kind {
        CKind::F => "F32",
        CKind::I => "I64",
        CKind::T => "T",
    }
}

const MAX_SESSIONS: usize = 4;
const SESSION_IDLE: Duration = Duration::from_secs(600);

/// Drop sessions that have been idle and are not in use. Returns them so the
/// caller can release the children after the map lock is gone.
fn sweep_sessions(cfg: &Config, now: Instant) -> Vec<Arc<serve::SessionSlot>> {
    let mut map = cfg.sessions.lock().unwrap_or_else(|e| e.into_inner());
    let stale: Vec<String> = map
        .iter()
        .filter(|(_, slot)| {
            Arc::strong_count(slot) == 1
                && slot
                    .session
                    .try_lock()
                    .map(|guard| now.saturating_duration_since(guard.last_used) >= SESSION_IDLE)
                    .unwrap_or(false)
        })
        .map(|(key, _)| key.clone())
        .collect();
    stale
        .into_iter()
        .filter_map(|key| map.remove(&key))
        .collect()
}

/// Read the pager's slot count and paged entries back from the built host.
fn paged_entries(hip: &str) -> (usize, Vec<(String, usize)>) {
    let marker = "pg_add(argv[argi++], (void **)&";
    let mut slots = 0usize;
    let mut entries = Vec::new();
    for line in hip.lines() {
        if let Some(rest) = line.trim().strip_prefix("static int pg_slots = ") {
            slots = rest.trim_end_matches(';').trim().parse().unwrap_or(0);
        }
        let Some(pos) = line.find(marker) else {
            continue;
        };
        let rest = &line[pos + marker.len()..];
        let name: String = rest
            .chars()
            .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
            .collect();
        if name.is_empty() {
            continue;
        }
        let after = &rest[name.len()..];
        let gid = after
            .trim_start_matches(|c: char| c == ',' || c.is_whitespace())
            .split(|c: char| c == ')' || c == ',')
            .next()
            .and_then(|x| x.trim().parse::<usize>().ok())
            .unwrap_or(usize::MAX);
        entries.push((name, gid));
    }
    (slots, entries)
}

/// Weight arena for one artifact: every non-serve input, with paged groups
/// replaced by `slots` buffers sized at the largest paged group.
fn weight_arena(
    artifact: &Artifact,
    half: &[String],
    serve_in: &[String],
    hip: &str,
) -> Result<u64, String> {
    let mut total = 0u64;
    for name in &artifact.inputs {
        if serve_in.iter().any(|s| s == name) {
            continue;
        }
        total += stream_bytes(artifact, name, half)? as u64;
    }
    let (slots, entries) = paged_entries(hip);
    if slots == 0 || entries.is_empty() {
        return Ok(total);
    }
    let mut by_group: HashMap<usize, u64> = HashMap::new();
    let mut paged = 0u64;
    for (name, gid) in entries {
        let bytes = stream_bytes(artifact, &name, half)? as u64;
        *by_group.entry(gid).or_insert(0) += bytes;
        paged += bytes;
    }
    let max_group = by_group.values().copied().max().unwrap_or(0);
    Ok(total.saturating_sub(paged) + slots as u64 * max_group)
}

/// Open a serve session: compile (shape-only), bind every input to a path (or a
/// zero filler), and keep the process alive for per-frame requests.
///
/// Body: `{"listing": "...", "payload": {"streams": {kind, shape}},
///         "inputs": {"NAME": "/path/to/file", ...}, "use_fp16": false}`
/// Header: `outputs` must equal the listing's `serve_outputs`.
fn session_open(
    stream: &mut TcpStream,
    cfg: &Config,
    id: &Json,
    header: &Json,
    payload: &[u8],
) -> Result<(), String> {
    drop(sweep_sessions(cfg, Instant::now()));
    {
        let map = cfg.sessions.lock().unwrap_or_else(|e| e.into_inner());
        if map.len() >= MAX_SESSIONS {
            return Err(format!("node already has {MAX_SESSIONS} live sessions"));
        }
    }

    let body = body_head(payload, false)?;
    let listing = body
        .get("listing")
        .and_then(|x| x.as_str())
        .ok_or("session-open body needs listing")?;
    let output_names: Vec<String> = header
        .get("outputs")
        .and_then(|x| x.as_array())
        .ok_or("session-open needs outputs[]")?
        .iter()
        .map(|x| {
            x.as_str()
                .map(|s| s.to_string())
                .ok_or("outputs must be strings")
        })
        .collect::<Result<_, _>>()?;
    if output_names.is_empty() {
        return Err("session-open needs at least one output".to_string());
    }
    let shapes = body
        .get("payload")
        .ok_or("session-open body needs payload shapes")?;
    let feeds = feeds_from_json_shapes(shapes).map_err(|e| e.to_string())?;
    let use_fp16 = body
        .get("use_fp16")
        .and_then(|x| x.as_bool())
        .unwrap_or(false);
    let page = parse_page(header);
    let built = build_job(
        cfg,
        listing,
        &feeds,
        &output_names,
        use_fp16,
        page,
    )?;
    let artifact = built.artifact;

    let serve_in = serve_stream_names(&artifact, "serve_inputs", "serve_input");
    let serve_out = serve_stream_names(&artifact, "serve_outputs", "serve_output");
    if serve_in.is_empty() || serve_out.is_empty() {
        return Err("listing has no serve_inputs/serve_outputs".to_string());
    }
    if output_names != serve_out {
        return Err(format!(
            "outputs {output_names:?} do not match serve_outputs {serve_out:?}"
        ));
    }
    for name in &serve_in {
        if !artifact.inputs.contains(name) {
            return Err(format!("serve input {name:?} is not a declared input"));
        }
    }

    let half = half_inputs(&artifact);

    let hip_path = built.exe.with_extension("hip");
    let hip = fs::read_to_string(&hip_path)
        .map_err(|e| format!("read {}: {e}", hip_path.display()))?;
    let arena = weight_arena(&artifact, &half, &serve_in, &hip)?;

    if let Some(lease_id) = header.get("lease_id").and_then(|x| x.as_str()) {
        let now = now_ms() as u64;
        let table = cfg.leases.lock().unwrap_or_else(|e| e.into_inner());
        let lease = table
            .list(now)
            .into_iter()
            .find(|l| l.id == lease_id)
            .ok_or_else(|| format!("unknown or expired lease {lease_id:?}"))?;
        if lease.target != cfg.target.as_str() {
            return Err(format!(
                "lease target {} does not match runner {}",
                lease.target,
                cfg.target.as_str()
            ));
        }
        if lease.arena_bytes > 0 && arena > lease.arena_bytes {
            return Err(format!(
                "session arena {arena} exceeds lease arena {}",
                lease.arena_bytes
            ));
        }
    }

    let given: HashMap<String, PathBuf> = match body.get("inputs") {
        Some(value) => value
            .as_object()
            .ok_or("session inputs must be an object")?
            .iter()
            .map(|(name, path)| {
                let path = path
                    .as_str()
                    .ok_or_else(|| format!("input {name:?} must be a path string"))?;
                let path = PathBuf::from(path);
                if !path.is_file() {
                    return Err(format!("input {name:?}: {} is not a file", path.display()));
                }
                Ok((name.clone(), path))
            })
            .collect::<Result<_, String>>()?,
        None => HashMap::new(),
    };

    let dir = tempfile::Builder::new()
        .prefix("jotnar-serve-")
        .tempdir()
        .map_err(|e| format!("session tempdir: {e}"))?;
    let mut argv = Vec::with_capacity(artifact.inputs.len());
    for name in &artifact.inputs {
        let expected = stream_bytes(&artifact, name, &half)?;
        if let Some(path) = given.get(name) {
            let meta = fs::metadata(path)
                .map_err(|e| format!("input {name:?}: {}: {e}", path.display()))?;
            if meta.len() != expected as u64 {
                return Err(format!(
                    "input {name:?}: {} is {} bytes, expected {}",
                    path.display(),
                    meta.len(),
                    expected
                ));
            }
            argv.push(path.clone());
        } else if serve_in.contains(name) {
            // The serve loop overwrites these before the first computation;
            // a zero filler only satisfies the startup file read.
            let path = dir.path().join(format!("in_{name}.bin"));
            let file = fs::File::create(&path)
                .map_err(|e| format!("create {}: {e}", path.display()))?;
            file.set_len(expected as u64)
                .map_err(|e| format!("size {}: {e}", path.display()))?;
            argv.push(path);
        } else {
            return Err(format!("input {name:?} needs a path"));
        }
    }

    let mut frame_bytes = 0usize;
    for name in &serve_in {
        frame_bytes += stream_bytes(&artifact, name, &half)?;
    }
    let mut out_bytes = 0usize;
    let mut descriptors = Vec::with_capacity(serve_out.len());
    for name in &serve_out {
        let bytes = stream_bytes(&artifact, name, &half)?;
        out_bytes += bytes;
        let info = artifact
            .streams
            .get(name)
            .ok_or_else(|| format!("no stream info for {name:?}"))?;
        let label = if info.kind == CKind::F && half.iter().any(|h| h == name) {
            "F16"
        } else {
            kind_label(info.kind)
        };
        descriptors.push(json!({
            "name": name,
            "kind": label,
            "shape": info.shape,
            "bytes": bytes,
        }));
    }

    let spec = serve::ServeSpec {
        exe: built.exe.clone(),
        argv,
        frame_bytes,
        out_bytes,
    };
    let cap = {
        let table = cfg.leases.lock().unwrap_or_else(|e| e.into_inner());
        table.capacity().arena_bytes
    };
    let sid = format!(
        "s-{}-{}",
        std::process::id(),
        cfg.session_seq.fetch_add(1, Ordering::Relaxed)
    );
    // Admit and start under one map lock so a refused session never allocates
    // VRAM, and two opens cannot both pass the same budget check.
    let mut map = cfg.sessions.lock().unwrap_or_else(|e| e.into_inner());
    let used: u64 = map.values().map(|s| s.arena_bytes).sum();
    if cap > 0 && used + arena > cap {
        return Err(format!(
            "session arena {arena} + live {used} exceeds node capacity {cap}"
        ));
    }
    let session = serve::ServeSession::start(spec, dir)
        .map_err(|e| format!("session start: {e}"))?;
    map.insert(
        sid.clone(),
        Arc::new(serve::SessionSlot {
            session: Mutex::new(session),
            arena_bytes: arena,
        }),
    );
    drop(map);
    send(
        stream,
        &json!({
            "v": PROTO_V,
            "id": id,
            "type": "session-open-ok",
            "ok": true,
            "session_id": sid,
            "target": cfg.target.as_str(),
            "runtime_version": RUNTIME_VERSION,
            "inputs": serve_in,
            "outputs": descriptors,
            "frame_bytes": frame_bytes,
            "out_bytes": out_bytes,
            "arena_bytes": arena,
            "compile_ms": built.compile_ms,
            "build_ms": built.build_ms,
            "cache_hit": built.cache_hit,
            "executable": built.exe.display().to_string(),
        }),
        &[],
    )
}

/// Exchange one raw frame with a live session. Body = frame bytes; reply payload
/// = the declared serve outputs in order.
fn session_frame(
    stream: &mut TcpStream,
    cfg: &Config,
    id: &Json,
    header: &Json,
    payload: &[u8],
) -> Result<(), String> {
    let Some(sid) = header.get("session_id").and_then(|x| x.as_str()) else {
        return send_error(stream, id, "bad-request", "session-frame needs session_id");
    };
    let entry = {
        let map = cfg.sessions.lock().unwrap_or_else(|e| e.into_inner());
        map.get(sid).cloned()
    };
    let Some(entry) = entry else {
        return send_error(stream, id, "unknown-session", &format!("no session {sid:?}"));
    };
    let outcome = {
        let mut session = entry.session.lock().unwrap_or_else(|e| e.into_inner());
        session.frame(payload)
    };
    match outcome {
        Ok((out, frame_ms)) => send(
            stream,
            &json!({
                "v": PROTO_V,
                "id": id,
                "type": "session-frame-ok",
                "ok": true,
                "session_id": sid,
                "frame_ms": frame_ms,
                "in_bytes": payload.len(),
                "out_bytes": out.len(),
            }),
            &out,
        ),
        Err(e) => {
            drop(entry);
            let removed = {
                let mut map = cfg.sessions.lock().unwrap_or_else(|e| e.into_inner());
                map.remove(sid)
            };
            drop(removed);
            send_error(stream, id, "session-frame-failed", &e)
        }
    }
}

fn session_close(
    stream: &mut TcpStream,
    cfg: &Config,
    id: &Json,
    header: &Json,
) -> Result<(), String> {
    let Some(sid) = header.get("session_id").and_then(|x| x.as_str()) else {
        return send_error(stream, id, "bad-request", "session-close needs session_id");
    };
    let removed = {
        let mut map = cfg.sessions.lock().unwrap_or_else(|e| e.into_inner());
        map.remove(sid)
    };
    let Some(entry) = removed else {
        return send_error(stream, id, "unknown-session", &format!("no session {sid:?}"));
    };
    let closed_ms = {
        let mut session = entry.session.lock().unwrap_or_else(|e| e.into_inner());
        session.close()
    };
    drop(entry);
    send(
        stream,
        &json!({
            "v": PROTO_V,
            "id": id,
            "type": "session-closed",
            "ok": true,
            "session_id": sid,
            "closed_ms": closed_ms,
        }),
        &[],
    )
}

fn run_impl(
    stream: &mut TcpStream,
    cfg: &Config,
    id: &Json,
    header: &Json,
    payload: &[u8],
    frames: usize,
    batch: bool,
    prepare: bool,
    warmup: bool,
) -> Result<(), String> {
    let requested_target = header
        .get("target")
        .and_then(|x| x.as_str())
        .unwrap_or(cfg.target.as_str());
    // Resident execution is the default for eligible artifacts. A request can
    // opt out for a controlled process-per-job comparison; it still uses the
    // same compiled artifact and runner.
    let allow_warm = header.get("warm").and_then(|x| x.as_bool()).unwrap_or(true);
    if requested_target != cfg.target.as_str() {
        return send_error(
            stream,
            id,
            "target-mismatch",
            &format!(
                "runner is {}, request asked for {requested_target}",
                cfg.target.as_str()
            ),
        );
    }
    let outputs: Vec<String> = header
        .get("outputs")
        .and_then(|x| x.as_array())
        .ok_or("run needs outputs[]")?
        .iter()
        .map(|x| {
            x.as_str()
                .map(|s| s.to_string())
                .ok_or("outputs must be strings")
        })
        .collect::<Result<_, _>>()?;
    if outputs.is_empty() {
        return send_error(stream, id, "bad-request", "run needs at least one output");
    }
    let binary_output = header.get("output_format").and_then(|x| x.as_str()) == Some("binary");
    let output_u8 = header
        .get("output_u8")
        .and_then(|x| x.as_bool())
        .unwrap_or(false);
    let binary_payload = header.get("payload_format").and_then(|x| x.as_str()) == Some("binary");
    let body = body_head(payload, binary_payload)?;
    let listing = body
        .get("listing")
        .and_then(|x| x.as_str())
        .ok_or("run body needs listing")?;
    let given: HashMap<String, PathBuf> = match body.get("inputs") {
        Some(value) => value
            .as_object()
            .ok_or("run inputs must be an object")?
            .iter()
            .map(|(name, path)| {
                let path = path
                    .as_str()
                    .ok_or_else(|| format!("input {name:?} must be a path string"))?;
                Ok((name.clone(), PathBuf::from(path)))
            })
            .collect::<Result<_, String>>()?,
        None => HashMap::new(),
    };
    let payload_id = header
        .get("payload_id")
        .or_else(|| body.get("payload_id"))
        .and_then(|x| x.as_str());
    let feeds: Arc<Feeds> = if let Some(pid) = payload_id {
        let cache = cfg.payload_cache.lock().unwrap_or_else(|e| e.into_inner());
        cache
            .get(pid)
            .ok_or_else(|| format!("unknown-payload {pid}"))?
    } else if binary_payload {
        let payload_meta = body
            .get("payload")
            .ok_or("binary run body needs payload metadata")?;
        let pos = payload
            .iter()
            .position(|b| *b == b'\n')
            .ok_or("binary run body needs a metadata line")?;
        Arc::new(feeds_from_binary(payload_meta, &payload[pos + 1..]).map_err(|e| e.to_string())?)
    } else {
        let payload_json = body
            .get("payload")
            .ok_or("run body needs payload or payload_id")?;
        // A shapes-only payload compiles the artifact; execution then needs a
        // path for every input (or a prepare-only request).
        let shape_only = header
            .get("shape_only")
            .and_then(Json::as_bool)
            .unwrap_or(false);
        let feeds = if shape_only {
            feeds_from_json_shapes(payload_json)
        } else {
            feeds_from_json(payload_json)
        };
        Arc::new(feeds.map_err(|e| e.to_string())?)
    };
    let use_fp16 = body
        .get("use_fp16")
        .and_then(|x| x.as_bool())
        .unwrap_or(false);
    let page = parse_page(header);
    let BuildJob {
        artifact,
        exe,
        key,
        compile_ms,
        build_ms,
        cache_hit,
    } = build_job(cfg, listing, feeds.as_ref(), &outputs, use_fp16, page)?;
    let dir = tempfile::Builder::new()
        .prefix("jotnar-gpu-runner-")
        .tempdir()
        .map_err(|e| format!("tempdir: {e}"))?;

    if prepare && !(cfg.warm && allow_warm && artifact.warm_frame) {
        let timing = json!({
            "compile_ms": compile_ms,
            "build_ms": build_ms,
            "worker_start_ms": 0,
            "warmup_ms": 0,
            "warm": false,
            "warmup": false,
            "worker_reused": false,
            "cache_hit": cache_hit,
        });
        return send_prepare(stream, id, cfg, &artifact, &exe, timing);
    }

    if cfg.warm && allow_warm && artifact.warm_frame {
        if !given.is_empty() {
            return Err("path-bound inputs need warm=false or a serve session".to_string());
        }
        let spec = warm::spec_from_artifact(&artifact, &exe, &key, cfg.target)?;
        let cache_key = spec.key.clone();
        let (worker, worker_started) = {
            let mut cache = cfg.warm_cache.lock().unwrap_or_else(|e| e.into_inner());
            cache.get_or_create(&spec)?
        };
        if prepare {
            let mut worker = worker.lock().unwrap_or_else(|e| e.into_inner());
            let worker_start_ms = if worker_started {
                worker.startup_ms()
            } else {
                0
            };
            let mut warmup_ms = 0;
            if warmup {
                let t = Instant::now();
                if let Err(e) = worker.run_frame(&feeds) {
                    drop(worker);
                    let mut cache = cfg.warm_cache.lock().unwrap_or_else(|e| e.into_inner());
                    cache.remove(&cache_key);
                    return Err(e);
                }
                warmup_ms = t.elapsed().as_millis();
            }
            drop(worker);
            let timing = json!({
                "compile_ms": compile_ms,
                "build_ms": build_ms,
                "worker_start_ms": worker_start_ms,
                "warmup_ms": warmup_ms,
                "warm": true,
                "warmup": warmup,
                "worker_reused": !worker_started,
                "cache_hit": cache_hit,
            });
            return send_prepare(stream, id, cfg, &artifact, &exe, timing);
        }
        let mut outputs = Vec::with_capacity(frames);
        let mut frame_ms = Vec::with_capacity(frames);
        let mut worker_start_ms = 0;
        {
            let mut worker = worker.lock().unwrap_or_else(|e| e.into_inner());
            for _ in 0..frames {
                let run = match worker.run_frame(&feeds) {
                    Ok(run) => run,
                    Err(e) => {
                        drop(worker);
                        let mut cache = cfg.warm_cache.lock().unwrap_or_else(|e| e.into_inner());
                        cache.remove(&cache_key);
                        return Err(e);
                    }
                };
                worker_start_ms = run.worker_start_ms;
                frame_ms.push(run.frame_ms);
                outputs.push(run.outputs);
            }
        }
        let run_ms: u128 = frame_ms.iter().sum();
        let timing = json!({
            "compile_ms": compile_ms,
            "build_ms": build_ms,
            "worker_start_ms": worker_start_ms,
            "frame_ms": if batch { json!(frame_ms) } else { json!(frame_ms[0]) },
            "run_ms": run_ms,
            "warm": true,
            "cache_hit": cache_hit,
        });
        if batch {
            return send_run_batch_outputs(
                stream,
                id,
                cfg,
                &artifact,
                outputs,
                timing,
                binary_output,
                output_u8,
            );
        }
        return send_run_outputs(
            stream,
            id,
            cfg,
            &artifact,
            outputs.pop().unwrap(),
            timing,
            binary_output,
            output_u8,
        );
    }

    let half = half_inputs(&artifact);
    let mut argv = Vec::new();
    for name in &artifact.inputs {
        if let Some(path) = given.get(name) {
            let expected = stream_bytes(&artifact, name, &half)? as u64;
            let meta = fs::metadata(path)
                .map_err(|e| format!("input {name:?}: {}: {e}", path.display()))?;
            if meta.len() != expected {
                return Err(format!(
                    "input {name:?}: {} is {} bytes, expected {}",
                    path.display(),
                    meta.len(),
                    expected
                ));
            }
            argv.push(path.clone());
            continue;
        }
        let value = feeds
            .get(name)
            .ok_or_else(|| format!("payload missing input {name:?}"))?;
        if matches!(value, Value::Shape(..)) {
            return Err(format!(
                "input {name:?} needs a path when the payload is shapes-only"
            ));
        }
        let info = artifact
            .streams
            .get(name)
            .ok_or_else(|| format!("no stream info for input {name:?}"))?;
        let path = dir.path().join(format!("in_{name}.bin"));
        write_value(&path, value, info.kind, cfg.target)?;
        argv.push(path);
    }
    let mut output_paths = Vec::new();
    for name in &artifact.outputs {
        let path = dir.path().join(format!("out_{name}.bin"));
        output_paths.push((name.clone(), path.clone()));
        argv.push(path);
    }
    let mut outputs = Vec::with_capacity(frames);
    let mut frame_ms = Vec::with_capacity(frames);
    for _ in 0..frames {
        let t1 = Instant::now();
        let run = Command::new(&exe)
            .args(&argv)
            .output()
            .map_err(|e| format!("run: {e}"))?;
        let run_ms = t1.elapsed().as_millis();
        if !run.status.success() {
            return send_error(
                stream,
                id,
                "run-failed",
                &format!(
                    "exit {:?}: {}",
                    run.status.code(),
                    String::from_utf8_lossy(&run.stderr)
                ),
            );
        }
        let mut values = HashMap::new();
        for (name, path) in &output_paths {
            let info = artifact
                .streams
                .get(name)
                .ok_or_else(|| format!("no stream info for output {name:?}"))?;
            let value = read_value(path, info.kind, cfg.target, &info.shape)?;
            values.insert(name.clone(), value);
        }
        frame_ms.push(run_ms);
        outputs.push(values);
    }
    let run_ms: u128 = frame_ms.iter().sum();
    let timing = json!({
        "compile_ms": compile_ms,
        "build_ms": build_ms,
        "frame_ms": if batch { json!(frame_ms) } else { json!(frame_ms[0]) },
        "run_ms": run_ms,
        "warm": false,
        "cache_hit": cache_hit,
    });
    if batch {
        return send_run_batch_outputs(
            stream,
            id,
            cfg,
            &artifact,
            outputs,
            timing,
            binary_output,
            output_u8,
        );
    }
    send_run_outputs(
        stream,
        id,
        cfg,
        &artifact,
        outputs.pop().unwrap(),
        timing,
        binary_output,
        output_u8,
    )
}

fn artifact_key(
    listing: &str,
    outputs: &[String],
    feeds: &Feeds,
    use_fp16: bool,
    target: Target,
    page: Option<(usize, usize)>,
) -> String {
    let mut key = format!(
        "{:016x}|{}|{}",
        hash_bytes(listing.as_bytes()),
        use_fp16,
        target.as_str()
    );
    for o in outputs {
        key.push('|');
        key.push_str(o);
    }
    if let Some((s, r)) = page {
        key.push_str(&format!("|page:{}:{}", s, r));
    }
    for (name, value) in feeds {
        key.push_str(&format!("|{}:{:?}:{:?}", name, value.kind(), value.shape()));
    }
    key
}

fn cache_key(
    source: &str,
    target: Target,
    use_fp16: bool,
    page: Option<(usize, usize)>,
) -> String {
    let arch = if target == Target::Hip {
        std::env::var("HIP_ARCH").unwrap_or_default()
    } else {
        std::env::var("CUDA_ARCH").unwrap_or_default()
    };
    let page_tag = match page {
        Some((s, r)) => format!("page-{s}-{r}"),
        None => "page-none".to_string(),
    };
    format!(
        "{:016x}-{}-{}-{}-{}",
        jotnar::value::hash_bytes(source.as_bytes()),
        target.as_str(),
        arch,
        if use_fp16 { 1 } else { 0 },
        page_tag
    )
}

fn send_prepare(
    stream: &mut TcpStream,
    id: &Json,
    cfg: &Config,
    artifact: &Artifact,
    exe: &std::path::Path,
    timing: Json,
) -> Result<(), String> {
    let field = |k: &str| timing.get(k).cloned().unwrap_or(Json::Null);
    let header = json!({
        "v": PROTO_V,
        "id": id,
        "type": "warm-prepare-ok",
        "ok": true,
        "target": cfg.target.as_str(),
        "runtime_version": RUNTIME_VERSION,
        "outputs": artifact.outputs,
        "executable": exe.display().to_string(),
        "warm": field("warm"),
        "worker_start_ms": field("worker_start_ms"),
        "warmup_ms": field("warmup_ms"),
        "warmup": field("warmup"),
        "worker_reused": field("worker_reused"),
        "compile_ms": field("compile_ms"),
        "build_ms": field("build_ms"),
        "cache_hit": field("cache_hit"),
    });
    send(stream, &header, &[])
}

fn send_run_batch_outputs(
    stream: &mut TcpStream,
    id: &Json,
    cfg: &Config,
    artifact: &Artifact,
    frames: Vec<HashMap<String, Value>>,
    timing: Json,
    binary: bool,
    u8_output: bool,
) -> Result<(), String> {
    let field = |k: &str| timing.get(k).cloned().unwrap_or(Json::Null);
    let static_shapes = artifact.outputs.iter().all(|n| {
        artifact
            .streams
            .get(n)
            .map(|s| s.shape.iter().all(|d| d.is_some()))
            .unwrap_or(false)
    });
    if binary && static_shapes {
        let mut descriptors = Vec::new();
        let mut body = Vec::new();
        for (frame, values) in frames.iter().enumerate() {
            for name in &artifact.outputs {
                let value = values
                    .get(name)
                    .ok_or_else(|| format!("missing output {name:?} in frame {frame}"))?;
                let info = artifact
                    .streams
                    .get(name)
                    .ok_or_else(|| format!("no stream info for output {name:?}"))?;
                let (bytes, kind) = if u8_output {
                    (encode_value_u8(value)?, "U8")
                } else {
                    let bytes = encode_value(value, info.kind, cfg.target)?;
                    let kind = match info.kind {
                        CKind::F if matches!(cfg.target, Target::Cuda | Target::Hip) => "F32",
                        CKind::F => "F64",
                        CKind::I => "I64",
                        CKind::T => "T",
                    };
                    (bytes, kind)
                };
                let off = body.len();
                body.extend_from_slice(&bytes);
                let shape: Vec<usize> = info.shape.iter().map(|d| d.unwrap()).collect();
                descriptors.push(json!({
                    "frame": frame,
                    "name": name,
                    "kind": kind,
                    "shape": shape,
                    "off": off,
                    "bytes": bytes.len(),
                }));
            }
        }
        let header = json!({
            "v": PROTO_V,
            "id": id,
            "type": "run-batch-ok",
            "ok": true,
            "target": cfg.target.as_str(),
            "runtime_version": RUNTIME_VERSION,
            "output_format": "binary",
            "frames": frames.len(),
            "outputs": descriptors,
            "compile_ms": field("compile_ms"),
            "build_ms": field("build_ms"),
            "worker_start_ms": field("worker_start_ms"),
            "frame_ms": field("frame_ms"),
            "run_ms": field("run_ms"),
            "warm": field("warm"),
            "cache_hit": field("cache_hit"),
        });
        return send(stream, &header, &body);
    }

    let mut out = Vec::with_capacity(frames.len());
    for values in &frames {
        let mut frame = serde_json::Map::new();
        for name in &artifact.outputs {
            let value = values
                .get(name)
                .ok_or_else(|| format!("missing output {name:?}"))?;
            frame.insert(
                name.clone(),
                value_to_json(value).map_err(|e| e.to_string())?,
            );
        }
        out.push(json!({"outputs": frame}));
    }
    let body = json!({"frames": out, "timing": timing});
    let header = json!({
        "v": PROTO_V,
        "id": id,
        "type": "run-batch-ok",
        "ok": true,
        "target": cfg.target.as_str(),
        "runtime_version": RUNTIME_VERSION,
        "frames": frames.len(),
        "compile_ms": field("compile_ms"),
        "build_ms": field("build_ms"),
        "worker_start_ms": field("worker_start_ms"),
        "frame_ms": field("frame_ms"),
        "run_ms": field("run_ms"),
        "warm": field("warm"),
        "cache_hit": field("cache_hit"),
    });
    send(stream, &header, body.to_string().as_bytes())
}

fn send_run_outputs(
    stream: &mut TcpStream,
    id: &Json,
    cfg: &Config,
    artifact: &Artifact,
    values: HashMap<String, Value>,
    timing: Json,
    binary: bool,
    u8_output: bool,
) -> Result<(), String> {
    let field = |k: &str| timing.get(k).cloned().unwrap_or(Json::Null);
    let static_shapes = artifact.outputs.iter().all(|n| {
        artifact
            .streams
            .get(n)
            .map(|s| s.shape.iter().all(|d| d.is_some()))
            .unwrap_or(false)
    });
    if binary && static_shapes {
        let mut descriptors = Vec::new();
        let mut body = Vec::new();
        for name in &artifact.outputs {
            let value = values
                .get(name)
                .ok_or_else(|| format!("missing output {name:?}"))?;
            let info = artifact
                .streams
                .get(name)
                .ok_or_else(|| format!("no stream info for output {name:?}"))?;
            let (bytes, kind) = if u8_output {
                (encode_value_u8(value)?, "U8")
            } else {
                let bytes = encode_value(value, info.kind, cfg.target)?;
                let kind = match info.kind {
                    CKind::F if matches!(cfg.target, Target::Cuda | Target::Hip) => "F32",
                    CKind::F => "F64",
                    CKind::I => "I64",
                    CKind::T => "T",
                };
                (bytes, kind)
            };
            let off = body.len();
            body.extend_from_slice(&bytes);
            let shape: Vec<usize> = info.shape.iter().map(|d| d.unwrap()).collect();
            descriptors.push(json!({
                "name": name,
                "kind": kind,
                "shape": shape,
                "off": off,
                "bytes": bytes.len(),
            }));
        }
        let header = json!({
            "v": PROTO_V,
            "id": id,
            "type": "run-ok",
            "ok": true,
            "target": cfg.target.as_str(),
            "runtime_version": RUNTIME_VERSION,
            "output_format": "binary",
            "outputs": descriptors,
            "compile_ms": field("compile_ms"),
            "build_ms": field("build_ms"),
            "worker_start_ms": field("worker_start_ms"),
            "frame_ms": field("frame_ms"),
            "run_ms": field("run_ms"),
            "warm": field("warm"),
            "cache_hit": field("cache_hit"),
        });
        return send(stream, &header, &body);
    }

    let mut out = serde_json::Map::new();
    for name in &artifact.outputs {
        let value = values
            .get(name)
            .ok_or_else(|| format!("missing output {name:?}"))?;
        out.insert(
            name.clone(),
            value_to_json(value).map_err(|e| e.to_string())?,
        );
    }
    let body = json!({"outputs": out, "timing": timing});
    let header = json!({
        "v": PROTO_V,
        "id": id,
        "type": "run-ok",
        "ok": true,
        "target": cfg.target.as_str(),
        "runtime_version": RUNTIME_VERSION,
        "compile_ms": field("compile_ms"),
        "build_ms": field("build_ms"),
        "worker_start_ms": field("worker_start_ms"),
        "frame_ms": field("frame_ms"),
        "run_ms": field("run_ms"),
        "warm": field("warm"),
        "cache_hit": field("cache_hit"),
    });
    send(stream, &header, body.to_string().as_bytes())
}

fn encode_value(value: &Value, kind: CKind, target: Target) -> Result<Vec<u8>, String> {
    let mut bytes = Vec::new();
    match kind {
        CKind::F => {
            if matches!(target, Target::Cuda | Target::Hip) {
                let a = value.as_f32("runner input").map_err(|e| e.to_string())?;
                for x in a.iter() {
                    bytes.extend_from_slice(&x.to_le_bytes());
                }
            } else {
                let a = value.as_f64("runner input").map_err(|e| e.to_string())?;
                for x in a.iter() {
                    bytes.extend_from_slice(&x.to_le_bytes());
                }
            }
        }
        CKind::I => {
            let a = value.as_i64("runner input").map_err(|e| e.to_string())?;
            for x in a.iter() {
                bytes.extend_from_slice(&x.to_le_bytes());
            }
        }
        CKind::T => return Err("T streams are not supported by the GPU runner".to_string()),
    }
    Ok(bytes)
}

fn encode_value_u8(value: &Value) -> Result<Vec<u8>, String> {
    let bytes = match value {
        Value::F32(a) => a
            .iter()
            .map(|v| v.round().clamp(0.0, 255.0) as u8)
            .collect::<Vec<_>>(),
        Value::F64(a) => a
            .iter()
            .map(|v| v.round().clamp(0.0, 255.0) as u8)
            .collect::<Vec<_>>(),
        Value::I64(a) => a
            .iter()
            .map(|v| (*v).clamp(0, 255) as u8)
            .collect::<Vec<_>>(),
        Value::U8(a) => a.iter().copied().collect::<Vec<_>>(),
        Value::Bool(a) => a.iter().map(|v| u8::from(*v)).collect::<Vec<_>>(),
        _ => return Err("u8 output conversion needs a numeric stream".to_string()),
    };
    Ok(bytes)
}

fn write_value(path: &Path, value: &Value, kind: CKind, target: Target) -> Result<(), String> {
    let bytes = encode_value(value, kind, target)?;
    fs::write(path, bytes).map_err(|e| format!("write {}: {e}", path.display()))
}

fn decode_value(
    bytes: &[u8],
    kind: CKind,
    target: Target,
    shape: &[Option<usize>],
) -> Result<Value, String> {
    let shape: Vec<usize> = shape
        .iter()
        .map(|x| x.ok_or_else(|| "dynamic output shape is not supported".to_string()))
        .collect::<Result<_, _>>()?;
    let n = shape.iter().product::<usize>();
    match kind {
        CKind::F => {
            if matches!(target, Target::Cuda | Target::Hip) {
                let data = bytes
                    .chunks_exact(4)
                    .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                    .collect::<Vec<_>>();
                if data.len() != n {
                    return Err(format!("output has {} floats, expected {n}", data.len()));
                }
                let arr = array_from_vec(&shape, data).map_err(|e| e.to_string())?;
                Ok(Value::F32(arr))
            } else {
                let data = bytes
                    .chunks_exact(8)
                    .map(|b| f64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]))
                    .collect::<Vec<_>>();
                if data.len() != n {
                    return Err(format!("output has {} doubles, expected {n}", data.len()));
                }
                let arr = array_from_vec(&shape, data).map_err(|e| e.to_string())?;
                Ok(Value::F64(arr))
            }
        }
        CKind::I => {
            let data = bytes
                .chunks_exact(8)
                .map(|b| i64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]))
                .collect::<Vec<_>>();
            if data.len() != n {
                return Err(format!("output has {} ints, expected {n}", data.len()));
            }
            let arr = array_from_vec(&shape, data).map_err(|e| e.to_string())?;
            Ok(Value::I64(arr))
        }
        CKind::T => Err("T streams are not supported by the GPU runner".to_string()),
    }
}

fn read_value(
    path: &Path,
    kind: CKind,
    target: Target,
    shape: &[Option<usize>],
) -> Result<Value, String> {
    let bytes = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    decode_value(&bytes, kind, target, shape)
}

fn send(stream: &mut TcpStream, header: &Json, payload: &[u8]) -> Result<(), String> {
    let frame = encode_frame(header, payload).map_err(|e| e.to_string())?;
    stream
        .write_all(&frame)
        .map_err(|e| format!("write response: {e}"))
}

fn send_error(stream: &mut TcpStream, id: &Json, code: &str, msg: &str) -> Result<(), String> {
    send(
        stream,
        &json!({
            "v": PROTO_V,
            "id": id,
            "type": "error",
            "ok": false,
            "error": {"code": code, "msg": msg},
        }),
        &[],
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn value_file_roundtrip() {
        let dir = tempfile::tempdir().unwrap();

        let p = dir.path().join("ints.bin");
        let v = Value::I64(array_from_vec(&[2, 2], vec![1, 2, 3, 4]).unwrap());
        write_value(&p, &v, CKind::I, Target::Cuda).unwrap();
        let r = read_value(&p, CKind::I, Target::Cuda, &[Some(2), Some(2)]).unwrap();
        assert_eq!(
            r.as_i64("test")
                .unwrap()
                .iter()
                .copied()
                .collect::<Vec<_>>(),
            vec![1, 2, 3, 4]
        );

        let p = dir.path().join("floats.bin");
        let v = Value::F64(array_from_vec(&[2], vec![1.5, 2.5]).unwrap());
        write_value(&p, &v, CKind::F, Target::Cuda).unwrap();
        let r = read_value(&p, CKind::F, Target::Cuda, &[Some(2)]).unwrap();
        assert_eq!(
            r.as_f64("test")
                .unwrap()
                .iter()
                .copied()
                .collect::<Vec<_>>(),
            vec![1.5, 2.5]
        );
    }
}

#[cfg(test)]
mod bind_tests {
    use super::is_loopback_bind;

    #[test]
    fn loopback_bind_guard() {
        assert!(is_loopback_bind("127.0.0.1:9997"));
        assert!(is_loopback_bind("localhost:9997"));
        assert!(is_loopback_bind("[::1]:9997"));
        assert!(!is_loopback_bind("0.0.0.0:9997"));
        assert!(!is_loopback_bind("[::]:9997"));
    }
}

#[test]
fn payload_cache_reuses_and_evicts() {
    let mut cache = PayloadCache::new(8);
    let feeds = Feeds::new();
    assert!(cache.get("a").is_none());
    cache.put("a".to_string(), feeds.clone(), 4);
    assert!(cache.get("a").is_some());
    cache.put("a".to_string(), feeds.clone(), 4);
    cache.put("b".to_string(), feeds, 8);
    assert!(cache.get("a").is_none());
    assert!(cache.get("b").is_some());
}

#[cfg(test)]
mod artifact_cache_tests {
    use super::ArtifactCache;
    use std::sync::Arc;

    fn artifact(name: &str) -> Arc<jotnar::codegen::Artifact> {
        Arc::new(jotnar::codegen::Artifact {
            source: name.to_string(),
            streams: Default::default(),
            inputs: Vec::new(),
            outputs: Vec::new(),
            source_inputs: Vec::new(),
            source_outputs: Vec::new(),
            config: jotnar::ir::Config::default(),
            n_argv: 0,
            warm_frame: false,
        })
    }

    #[test]
    fn artifact_cache_evicts_lru() {
        let mut cache = ArtifactCache::new(2);
        cache.put("a".into(), artifact("a"));
        cache.put("b".into(), artifact("b"));
        assert!(cache.get("a").is_some());
        cache.put("c".into(), artifact("c"));
        assert!(cache.get("b").is_none());
        assert!(cache.get("a").is_some());
        assert!(cache.get("c").is_some());
    }
}

#[cfg(test)]
mod job_store_tests {
    use super::*;

    fn job(id: &str, state: &str) -> AsyncJob {
        AsyncJob {
            id: id.to_string(),
            class: "interactive".to_string(),
            reservation: None,
            lease_id: None,
            deadline_ms: None,
            state: state.to_string(),
            error: None,
            created_ms: 0,
            started_ms: None,
            finished_ms: None,
            result_header: None,
            result_body: Vec::new(),
            cancel: Arc::new(AtomicBool::new(false)),
        }
    }

    #[test]
    fn job_store_evicts_completed_but_keeps_active() {
        let mut store = JobStore::new(2);
        store.insert(job("run", "running"));
        store.insert(job("done-a", "done"));
        store.insert(job("done-b", "done"));
        assert!(store.jobs.contains_key("run"));
        assert!(!store.jobs.contains_key("done-a"));
        assert!(store.jobs.contains_key("done-b"));
    }

    #[test]
    fn priority_gate_serves_interactive_then_a_batch_turn() {
        let gate = PriorityGate::new(16, 2);
        for id in ["b1", "b2"] {
            gate.try_enqueue("batch", id).unwrap();
        }
        for id in ["i1", "i2", "i3", "i4"] {
            gate.try_enqueue("interactive", id).unwrap();
        }
        let mut order = Vec::new();
        loop {
            let next = {
                let mut state = gate.state.lock().unwrap_or_else(|e| e.into_inner());
                pick_next(&mut state, 2)
            };
            let Some(id) = next else {
                break;
            };
            order.push(id.clone());
            gate.release(&id);
        }
        assert_eq!(order, ["i1", "i2", "b1", "i3", "i4", "b2"]);
    }

    #[test]
    fn priority_gate_batch_waits_for_the_idle_window() {
        let gate = PriorityGate::new(16, 10);
        gate.try_enqueue("batch", "b1").unwrap();
        gate.try_enqueue("interactive", "i1").unwrap();
        gate.try_enqueue("interactive", "i2").unwrap();
        let mut order = Vec::new();
        loop {
            let next = {
                let mut state = gate.state.lock().unwrap_or_else(|e| e.into_inner());
                pick_next(&mut state, 10)
            };
            let Some(id) = next else {
                break;
            };
            order.push(id.clone());
            gate.release(&id);
        }
        assert_eq!(order, ["i1", "i2", "b1"]);
    }

    #[test]
    fn priority_gate_serves_serving_between_interactive_and_batch() {
        let gate = PriorityGate::new(16, 10);
        gate.try_enqueue("batch", "b1").unwrap();
        gate.try_enqueue("serving", "s1").unwrap();
        gate.try_enqueue("interactive", "i1").unwrap();
        gate.try_enqueue("serving", "s2").unwrap();
        gate.try_enqueue("interactive", "i2").unwrap();
        let mut order = Vec::new();
        loop {
            let next = {
                let mut state = gate.state.lock().unwrap_or_else(|e| e.into_inner());
                pick_next(&mut state, 10)
            };
            let Some(id) = next else {
                break;
            };
            order.push(id.clone());
            gate.release(&id);
        }
        assert_eq!(order, ["i1", "i2", "s1", "s2", "b1"]);
    }

    #[test]
    fn priority_gate_batch_quantum_counts_serving() {
        let gate = PriorityGate::new(16, 2);
        gate.try_enqueue("batch", "b1").unwrap();
        gate.try_enqueue("serving", "s1").unwrap();
        gate.try_enqueue("serving", "s2").unwrap();
        let mut order = Vec::new();
        loop {
            let next = {
                let mut state = gate.state.lock().unwrap_or_else(|e| e.into_inner());
                pick_next(&mut state, 2)
            };
            let Some(id) = next else {
                break;
            };
            order.push(id.clone());
            gate.release(&id);
        }
        assert_eq!(order, ["s1", "s2", "b1"]);
    }

    #[test]
    fn priority_gate_orders_interactive_by_earliest_deadline() {
        let gate = PriorityGate::new(16, 100);
        gate.try_enqueue_with("interactive", "later", Some(2_000))
            .unwrap();
        gate.try_enqueue_with("interactive", "none", None).unwrap();
        gate.try_enqueue_with("interactive", "earlier", Some(1_000))
            .unwrap();
        gate.try_enqueue_with("interactive", "middle", Some(1_500))
            .unwrap();
        let mut order = Vec::new();
        loop {
            let next = {
                let mut state = gate.state.lock().unwrap_or_else(|e| e.into_inner());
                pick_next(&mut state, 100)
            };
            let Some(id) = next else {
                break;
            };
            order.push(id.clone());
            gate.release(&id);
        }
        assert_eq!(order, ["earlier", "middle", "later", "none"]);
    }

    #[test]
    fn priority_gate_deadline_ties_keep_fifo() {
        let gate = PriorityGate::new(16, 100);
        for id in ["first", "second", "third"] {
            gate.try_enqueue_with("interactive", id, Some(1_000))
                .unwrap();
        }
        let mut order = Vec::new();
        loop {
            let next = {
                let mut state = gate.state.lock().unwrap_or_else(|e| e.into_inner());
                pick_next(&mut state, 100)
            };
            let Some(id) = next else {
                break;
            };
            order.push(id.clone());
            gate.release(&id);
        }
        assert_eq!(order, ["first", "second", "third"]);
    }

    fn session_artifact() -> Artifact {
        let mut streams = HashMap::new();
        streams.insert(
            "W".to_string(),
            jotnar::codegen::infer::StreamInfo::f(vec![Some(8), Some(4)]),
        );
        streams.insert(
            "X".to_string(),
            jotnar::codegen::infer::StreamInfo::f(vec![Some(1), Some(3)]),
        );
        streams.insert(
            "POS".to_string(),
            jotnar::codegen::infer::StreamInfo::i(vec![Some(1)]),
        );
        Artifact {
            source: String::new(),
            streams,
            inputs: vec!["X".to_string(), "W".to_string(), "POS".to_string()],
            outputs: Vec::new(),
            source_inputs: Vec::new(),
            source_outputs: Vec::new(),
            config: jotnar::ir::Config::new(),
            n_argv: 4,
            warm_frame: false,
        }
    }

    #[test]
    fn session_stream_sizes_respect_half_inputs() {
        let artifact = session_artifact();
        let half = vec!["W".to_string()];
        assert_eq!(stream_bytes(&artifact, "W", &half).unwrap(), 8 * 4 * 2);
        assert_eq!(stream_bytes(&artifact, "X", &half).unwrap(), 3 * 4);
        assert_eq!(stream_bytes(&artifact, "POS", &half).unwrap(), 8);
        assert_eq!(stream_bytes(&artifact, "W", &[]).unwrap(), 8 * 4 * 4);
        assert!(stream_bytes(&artifact, "MISSING", &[]).is_err());
    }

    #[test]
    fn weight_arena_replaces_paged_groups_with_slots() {
        let names = [("L0_A", 100usize), ("L1_A", 200), ("L2_A", 300), ("H", 10)];
        let mut streams = HashMap::new();
        for (name, elems) in names {
            streams.insert(
                name.to_string(),
                jotnar::codegen::infer::StreamInfo::f(vec![Some(elems)]),
            );
        }
        let artifact = Artifact {
            source: String::new(),
            streams,
            inputs: vec![
                "L0_A".to_string(),
                "L1_A".to_string(),
                "L2_A".to_string(),
                "H".to_string(),
            ],
            outputs: Vec::new(),
            source_inputs: Vec::new(),
            source_outputs: Vec::new(),
            config: jotnar::ir::Config::new(),
            n_argv: 5,
            warm_frame: false,
        };
        let hip = concat!(
            "static int pg_slots = 1;\n",
            "  if (pg_add(argv[argi++], (void **)&L1_A, 1) != 0) return 3;\n",
            "  if (pg_add(argv[argi++], (void **)&L2_A, 2) != 0) return 3;\n",
        );
        // 400 + 800 + 1200 + 40 total; paged 2000; resident 440; one 1200 slot.
        assert_eq!(weight_arena(&artifact, &[], &[], hip).unwrap(), 1640);
        assert_eq!(weight_arena(&artifact, &[], &[], "").unwrap(), 2440);
        let half = vec!["L2_A".to_string()];
        // L2 halves to 600: total 1840, paged 1400, resident 440, 800 slot.
        assert_eq!(weight_arena(&artifact, &half, &[], hip).unwrap(), 1240);
    }

    #[test]
    fn serve_names_read_both_config_spellings() {
        let mut artifact = session_artifact();
        artifact.config.insert("serve_inputs", "X, POS ,LEN");
        assert_eq!(
            serve_stream_names(&artifact, "serve_inputs", "serve_input"),
            ["X", "POS", "LEN"]
        );
        let mut single = session_artifact();
        single.config.insert("serve_output", "TOK");
        assert_eq!(
            serve_stream_names(&single, "serve_outputs", "serve_output"),
            ["TOK"]
        );
    }

    #[test]
    fn normalize_class_keeps_old_headers_and_adds_serving() {
        assert_eq!(normalize_class(Some("batch")), "batch");
        assert_eq!(normalize_class(Some("low")), "batch");
        assert_eq!(normalize_class(Some("background")), "batch");
        assert_eq!(normalize_class(Some("serving")), "serving");
        assert_eq!(normalize_class(None), "interactive");
        assert_eq!(class_priority("interactive"), 2);
        assert_eq!(class_priority("serving"), 1);
        assert_eq!(class_priority("batch"), 0);
    }

    #[test]
    fn priority_gate_bounds_the_queue_and_reports_depth() {
        let gate = PriorityGate::new(2, 4);
        let first = gate.try_enqueue("interactive", "i1").unwrap();
        assert_eq!(first.depth, 1);
        let second = gate.try_enqueue("batch", "b1").unwrap();
        assert_eq!((second.depth, second.interactive, second.batch), (2, 1, 1));
        let rejected = gate.try_enqueue("batch", "b2").unwrap_err();
        assert_eq!(rejected.depth, 2);
    }
}

#[cfg(test)]
mod async_job_tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::{TcpListener, TcpStream};

    fn test_config(dir: &Path) -> Config {
        Config {
            bind: "127.0.0.1:0".to_string(),
            token: None,
            target: Target::Cuda,
            max_frame: DEFAULT_MAX_FRAME,
            cache_dir: dir.to_path_buf(),
            build_lock: Arc::new(Mutex::new(())),
            mdns: false,
            warm: false,
            warm_idle: None,
            warm_cache: Arc::new(Mutex::new(warm::WarmCache::new(1))),
            sessions: Arc::new(Mutex::new(HashMap::new())),
            session_seq: Arc::new(AtomicU64::new(1)),
            payload_cache: Arc::new(Mutex::new(PayloadCache::new(1024))),
            artifact_cache: Arc::new(Mutex::new(ArtifactCache::new(2))),
            jobs: Arc::new(Mutex::new(JobStore::new(4))),
            gate: Arc::new(PriorityGate::new(4, 8)),
            leases: Arc::new(Mutex::new(lease::LeaseTable::new(
                "cuda".to_string(),
                lease::Capacity::new(1, 0, lease::DEFAULT_MAX_LIFETIME_MS),
                None,
            ))),
            self_addr: "127.0.0.1:0".to_string(),
            started_ms: now_ms() as u64,
        }
    }

    fn read_frame(stream: &mut TcpStream) -> (Json, Vec<u8>) {
        let mut hdr = [0u8; 4];
        stream.read_exact(&mut hdr).unwrap();
        let n = u32::from_be_bytes(hdr) as usize;
        let mut body = vec![0u8; n];
        stream.read_exact(&mut body).unwrap();
        let mut full = Vec::with_capacity(4 + n);
        full.extend_from_slice(&hdr);
        full.extend_from_slice(&body);
        let (header, payload) = decode_frame(&full).unwrap();
        (header, payload.to_vec())
    }

    #[test]
    fn missing_async_jobs_return_unknown_job_frames() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = test_config(dir.path());
        for typ in ["job-status", "job-result", "job-cancel"] {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap();
            let mut client = TcpStream::connect(addr).unwrap();
            let (server, _) = listener.accept().unwrap();
            let thread_cfg = cfg.clone();
            let handler = std::thread::spawn(move || handle(server, &thread_cfg));
            let frame = encode_frame(
                &json!({"v": PROTO_V, "id": 1, "type": typ, "job_id": "missing"}),
                &[],
            )
            .unwrap();
            client.write_all(&frame).unwrap();
            let (reply, _) = read_frame(&mut client);
            drop(client);
            handler.join().unwrap().unwrap();
            assert_eq!(reply["type"], "error", "{typ}: {reply}");
            assert_eq!(reply["error"]["code"], "unknown-job", "{typ}: {reply}");
        }
    }

    fn call(stream: &mut TcpStream, header: Json) -> Json {
        let frame = encode_frame(&header, &[]).unwrap();
        stream.write_all(&frame).unwrap();
        let (reply, _) = read_frame(stream);
        reply
    }

    #[test]
    fn lease_protocol_grants_lists_and_releases() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = test_config(dir.path());
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let mut client = TcpStream::connect(addr).unwrap();
        let (server, _) = listener.accept().unwrap();
        let thread_cfg = cfg.clone();
        let handler = std::thread::spawn(move || handle(server, &thread_cfg));

        let grant = call(
            &mut client,
            json!({
                "v": PROTO_V, "id": 1, "type": "lease-request",
                "owner": "gate", "target": "cuda", "reservation": "shared",
                "gpu_contexts": 1, "cpu_slots": 0, "lifetime_ms": 60000,
            }),
        );
        assert_eq!(grant["type"], "lease-granted", "{grant}");
        assert_eq!(grant["ok"], true);
        assert_eq!(grant["owner"], "gate");
        assert_eq!(grant["target"], "cuda");
        assert_eq!(grant["reservation"], "shared");
        assert_eq!(grant["gpu_contexts"], 1);
        assert_eq!(grant["capacity"]["available_contexts"], 0);
        let lease_id = grant["lease_id"].as_str().unwrap().to_string();
        assert!(lease_id.starts_with("n-cuda-"));
        assert_eq!(lease_id.trim_start_matches("n-cuda-").len(), 32);

        let denied = call(
            &mut client,
            json!({
                "v": PROTO_V, "id": 2, "type": "lease-request",
                "owner": "other", "target": "cuda", "reservation": "shared",
                "gpu_contexts": 1, "lifetime_ms": 60000,
            }),
        );
        assert_eq!(denied["type"], "error", "{denied}");
        assert_eq!(denied["error"]["code"], "capacity", "{denied}");
        assert_eq!(denied["error"]["holder"]["lease_id"], lease_id);

        let list = call(
            &mut client,
            json!({"v": PROTO_V, "id": 3, "type": "lease-list"}),
        );
        assert_eq!(list["type"], "lease-list-ok", "{list}");
        assert_eq!(list["summary"]["count"], 1);
        assert_eq!(list["leases"].as_array().unwrap().len(), 1);

        let mismatch = call(
            &mut client,
            json!({
                "v": PROTO_V, "id": 4, "type": "lease-release",
                "lease_id": lease_id, "owner": "other",
            }),
        );
        assert_eq!(mismatch["error"]["code"], "owner-mismatch", "{mismatch}");

        let released = call(
            &mut client,
            json!({
                "v": PROTO_V, "id": 5, "type": "lease-release",
                "lease_id": lease_id, "owner": "gate",
            }),
        );
        assert_eq!(released["type"], "lease-released", "{released}");
        assert_eq!(released["capacity"]["available_contexts"], 1);

        let after = call(
            &mut client,
            json!({"v": PROTO_V, "id": 6, "type": "lease-list"}),
        );
        assert_eq!(after["summary"]["count"], 0);
        assert_eq!(after["capacity"]["available_contexts"], 1);

        drop(client);
        handler.join().unwrap().unwrap();
    }
}
