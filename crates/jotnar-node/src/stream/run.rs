//! Stream run loop, GPU tile submission, and executor plumbing.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use serde_json::{json, Value as Json};

use crate::doom_pipeline::percentile;
use crate::executor::{validate_binary_result, Executor, RemoteExecutor};
use crate::fleet::{controller_hostname, Fleet, JobClass, LeaseGuard, LeaseSpec, Reservation};

use super::*;
#[derive(Clone, Debug)]
pub struct GpuEndpoint {
    pub target: String,
    pub addr: String,
    pub capability: Json,
    pub token: Option<String>,
}

impl GpuEndpoint {
    pub fn new(target: &str, addr: &str, token: Option<String>) -> Self {
        Self {
            target: target.to_string(),
            addr: addr.to_string(),
            capability: json!({"kind": "gpu", "target": target, "addr": addr}),
            token,
        }
    }
}

/// A bounded reachability probe before registering a lease. A lease on a dead
/// endpoint is meaningless; the reserved-slot policy depends on not claiming a
/// target another workload holds exclusively. The stream still fails over to
/// the endpoint at run time if it comes back.
fn endpoint_reachable(addr: &str, timeout: Duration) -> bool {
    use std::net::ToSocketAddrs;
    let Ok(addrs) = addr.to_socket_addrs() else {
        return false;
    };
    addrs
        .into_iter()
        .any(|addr| std::net::TcpStream::connect_timeout(&addr, timeout).is_ok())
}

pub struct StreamRunConfig {
    pub frame_limit: Option<u64>,
    /// Frames processed through the full tile path before the measured run.
    /// They are not written to the sink, receipt, or latency samples.
    pub warmup_frames: u64,
    pub all_first_target: bool,
    pub reference_dir: Option<PathBuf>,
    pub fleet_dir: Option<PathBuf>,
    pub lease_ms: u64,
    /// How the controller's lease consumes a target: shared (default) or
    /// exclusive (target-wide).
    pub fleet_reservation: Reservation,
    /// Runner priority class for this stream's tile jobs.
    pub fleet_job_class: JobClass,
    /// Controller-host CPU slots to reserve. 0 disables the host lease.
    pub fleet_host_cpu_slots: u32,
    /// Declared host target capacity; several controllers can share it.
    pub fleet_host_capacity: u32,
    pub timeout_ms: u64,
    /// Per-request read/write deadline for submit/status/result. Keeps a
    /// blackholed target from holding a frame for the 60 s client default.
    pub request_timeout_ms: u64,
    /// After a target fails over, skip it for this many measured frames before
    /// probing it again. 0 disables quarantine.
    pub quarantine_frames: u64,
    /// Warm each tile shape on its fallback target before the measured loop.
    /// This pays compilation once, so a blackholed target fails over without a
    /// multi-second first-use compile.
    pub warm_fallbacks: bool,
    /// Write every source frame the controller consumed as `frame_%06d.rgb`
    /// into this directory. Used to prove exactness on live camera data by
    /// replaying the captured source.
    pub record_source: Option<PathBuf>,
}

impl Default for StreamRunConfig {
    fn default() -> Self {
        Self {
            frame_limit: None,
            warmup_frames: 0,
            all_first_target: false,
            reference_dir: None,
            fleet_dir: None,
            lease_ms: 3_000,
            fleet_reservation: Reservation::Shared,
            fleet_job_class: JobClass::Interactive,
            fleet_host_cpu_slots: 1,
            fleet_host_capacity: 4,
            timeout_ms: 10_000,
            request_timeout_ms: 1_000,
            quarantine_frames: 4,
            warm_fallbacks: false,
            record_source: None,
        }
    }
}

pub struct TileResult {
    pub(crate) row: usize,
    pub(crate) col: usize,
    pub(crate) target: String,
    pub(crate) addr: String,
    pub(crate) job_id: String,
    pub(crate) submit_ms: u64,
    pub(crate) submit_call_ms: u64,
    pub(crate) status_ms: u64,
    pub(crate) result_ms: u64,
    pub(crate) worker_ms: Option<u64>,
    pub(crate) done_ms: u64,
    pub(crate) deadline_ms: Option<u64>,
    pub(crate) late_ms: Option<i64>,
    pub(crate) sha256: String,
    pub(crate) bytes: usize,
    pub(crate) data: Vec<u8>,
}

pub(crate) fn run_tile_with_failover(
    planned: Arc<RemoteExecutor>,
    planned_target: String,
    planned_addr: String,
    fallbacks: Vec<(GpuEndpoint, Arc<RemoteExecutor>)>,
    listing: String,
    tile: TileInput,
    timeout_ms: u64,
    request_timeout_ms: u64,
    skip_planned: bool,
    job_class: JobClass,
    reservation: Reservation,
    lease_ids: BTreeMap<String, String>,
    deadline_ms: Option<u64>,
) -> Result<(TileResult, u32, Option<String>, Vec<Json>), String> {
    let mut errors = Vec::new();
    let mut attempts = 0u32;
    let request_timeout = Duration::from_millis(request_timeout_ms.max(1));
    if skip_planned {
        errors.push(json!({
            "target": planned_target,
            "addr": planned_addr,
            "error": "quarantined after an earlier failure",
        }));
    } else {
        attempts += 1;
        match run_tile(
            planned,
            planned_target.clone(),
            planned_addr.clone(),
            listing.clone(),
            tile.clone(),
            timeout_ms,
            request_timeout,
            job_class,
            reservation,
            lease_ids.get(&planned_target).cloned(),
            deadline_ms,
        ) {
            Ok(result) => return Ok((result, attempts, None, errors)),
            Err(e) => errors.push(json!({
                "target": planned_target,
                "addr": planned_addr,
                "error": e,
            })),
        }
    }
    for (fallback, executor) in fallbacks {
        attempts += 1;
        match run_tile(
            executor,
            fallback.target.clone(),
            fallback.addr.clone(),
            listing.clone(),
            tile.clone(),
            timeout_ms,
            request_timeout,
            job_class,
            reservation,
            lease_ids.get(&fallback.target).cloned(),
            deadline_ms,
        ) {
            Ok(result) => {
                return Ok((result, attempts, Some(planned_target), errors));
            }
            Err(e) => errors.push(json!({
                "target": fallback.target,
                "addr": fallback.addr,
                "error": e,
            })),
        }
    }
    Err(format!(
        "all targets failed for tile {}:{}: {}",
        tile.row,
        tile.col,
        serde_json::to_string(&errors).unwrap_or_default()
    ))
}

fn build_binary_body(listing: &str, tile: &TileInput) -> Result<Vec<u8>, String> {
    let bytes = tile
        .width
        .checked_mul(tile.height)
        .and_then(|n| n.checked_mul(3))
        .and_then(|n| n.checked_mul(4))
        .ok_or("tile payload size overflows")?;
    let meta = json!({
        "listing": listing,
        "payload": {
            "streams": {
                "X": {
                    "kind": "F32",
                    "shape": [tile.height, tile.width, 3],
                    "off": 0,
                    "bytes": bytes,
                }
            }
        }
    });
    let mut body = serde_json::to_vec(&meta).map_err(|e| e.to_string())?;
    body.push(b'\n');
    body.reserve(bytes);
    for value in &tile.data {
        body.extend_from_slice(&(*value as f32).to_le_bytes());
    }
    Ok(body)
}

/// Probe helper: a calibration tile is interactive stream work with no lease
/// header. The measured tile path uses `run_tile` with the full job metadata.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_tile_default(
    executor: Arc<RemoteExecutor>,
    target: String,
    addr: String,
    listing: String,
    tile: TileInput,
    timeout_ms: u64,
    request_timeout: Duration,
) -> Result<TileResult, String> {
    run_tile(
        executor,
        target,
        addr,
        listing,
        tile,
        timeout_ms,
        request_timeout,
        JobClass::Interactive,
        Reservation::Shared,
        None,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_tile(
    executor: Arc<RemoteExecutor>,
    target: String,
    addr: String,
    listing: String,
    tile: TileInput,
    timeout_ms: u64,
    request_timeout: Duration,
    job_class: JobClass,
    reservation: Reservation,
    lease_id: Option<String>,
    deadline_ms: Option<u64>,
) -> Result<TileResult, String> {
    let submit_ms = now_ms();
    let body = build_binary_body(&listing, &tile)?;
    let mut header = json!({
        "type": "submit",
        "class": job_class.as_str(),
        "job_class": job_class.as_str(),
        "reservation": reservation.as_str(),
        "outputs": ["OUT"],
        "frames": 1,
        "output_format": "binary",
        "payload_format": "binary",
        "output_u8": true,
    });
    if let Some(lease_id) = lease_id {
        header["lease_id"] = json!(lease_id);
    }
    if let Some(deadline_ms) = deadline_ms {
        header["deadline_ms"] = json!(deadline_ms);
    }
    let submit_started = Instant::now();
    let mut submitted = None;
    for attempt in 0..2 {
        match executor.submit_with_timeout(&header, &body, request_timeout) {
            Ok(value) => {
                submitted = Some(value);
                break;
            }
            Err((code, msg))
                if attempt == 0
                    && (code == "job-unavailable" || code == "job-invalid")
                    && !msg.contains("timed out")
                    && !msg.contains("os error 11")
                    && !msg.contains("WouldBlock") =>
            {
                // A persistent session can be reset between frames. Retrying a
                // submit can duplicate a job whose ack was lost; the first
                // result is ignored, so correctness is unchanged. A request
                // timeout is already the bounded blackhole signal: fail over
                // instead of paying the deadline twice.
                continue;
            }
            Err((code, msg)) => {
                return Err(format!("submit {addr}: {code}: {msg}"));
            }
        }
    }
    let submitted = submitted.ok_or_else(|| format!("submit {addr} failed after retry"))?;
    let submit_call_ms = submit_started.elapsed().as_millis() as u64;
    let job_id = submitted
        .get("job_id")
        .and_then(|x| x.as_str())
        .ok_or_else(|| format!("submit returned no job_id: {submitted}"))?
        .to_string();
    let deadline = Instant::now() + Duration::from_millis(timeout_ms);
    let status_started = Instant::now();
    loop {
        let status = executor
            .status_with_timeout(&job_id, request_timeout)
            .map_err(|(code, msg)| format!("status {addr}: {code}: {msg}"))?;
        let state = status
            .get("job")
            .and_then(|j| j.get("state"))
            .and_then(|x| x.as_str())
            .unwrap_or("");
        match state {
            "done" => break,
            "failed" | "canceled" => {
                return Err(format!("job {job_id} ended in {state}: {status}"));
            }
            _ if Instant::now() >= deadline => {
                let _ = executor.cancel(&job_id);
                return Err(format!("job {job_id} timed out after {timeout_ms} ms"));
            }
            _ => thread::sleep(Duration::from_millis(1)),
        }
    }
    let status_ms = status_started.elapsed().as_millis() as u64;
    let result_started = Instant::now();
    let (header, body) = executor
        .result_with_timeout(&job_id, request_timeout)
        .map_err(|(code, msg)| format!("result {addr}: {code}: {msg}"))?;
    let result_ms = result_started.elapsed().as_millis() as u64;
    validate_binary_result(&header, &body)?;
    let out = header
        .get("outputs")
        .and_then(|x| x.as_array())
        .and_then(|a| a.first())
        .ok_or("result has no output descriptor")?;
    let shape = out
        .get("shape")
        .and_then(|x| x.as_array())
        .ok_or("result output has no shape")?;
    let got: Vec<u64> = shape
        .iter()
        .map(|x| x.as_u64())
        .collect::<Option<Vec<_>>>()
        .ok_or("result output shape is not integer")?;
    let expected = [tile.output_height() as u64, tile.output_width() as u64, 3];
    if got != expected {
        return Err(format!("tile output shape {got:?}, expected {expected:?}"));
    }
    let bytes = out.get("bytes").and_then(|x| x.as_u64()).unwrap_or(0) as usize;
    let worker_ms = header
        .get("frame_ms")
        .and_then(|x| x.as_u64())
        .or_else(|| header.get("run_ms").and_then(|x| x.as_u64()));
    let done_ms = now_ms();
    let late_ms = deadline_ms.map(|deadline| done_ms as i64 - deadline as i64);
    Ok(TileResult {
        row: tile.row,
        col: tile.col,
        target,
        addr,
        job_id,
        submit_ms,
        submit_call_ms,
        status_ms,
        result_ms,
        worker_ms,
        done_ms,
        deadline_ms,
        late_ms,
        sha256: sha256_hex(&body),
        bytes,
        data: body,
    })
}

/// Controller-side column split calibration.
///
/// The policy is deliberately outside the executor: it only measures the tiles
/// the controller already knows how to submit. It runs on the first real source
/// frame, before the measured loop, and never changes the frame sequence.

pub fn run_stream(
    descriptor: &StreamDescriptor,
    descriptor_sha256: &str,
    endpoints: &[GpuEndpoint],
    cfg: &StreamRunConfig,
) -> Result<Json, String> {
    let (source, sink) = default_adapters(descriptor)?;
    run_stream_with(descriptor, descriptor_sha256, endpoints, cfg, source, sink)
}

fn default_adapters(
    descriptor: &StreamDescriptor,
) -> Result<(Box<dyn FrameSource>, Box<dyn FrameSink>), String> {
    let wall_w = descriptor.source.width * 2;
    let wall_h = descriptor.source.height * 2;
    let source: Box<dyn FrameSource> = match descriptor.source.kind.as_str() {
        "frames" => Box::new(FrameDirSource::new(
            descriptor
                .source
                .dir
                .as_deref()
                .ok_or("frames source needs dir")?,
            descriptor.source.width,
            descriptor.source.height,
        )?),
        "camera" => Box::new(CameraSource::new(
            descriptor
                .source
                .device
                .as_deref()
                .ok_or("camera source needs device")?,
            descriptor.source.width,
            descriptor.source.height,
            // The camera produces frames at its capture rate; the stream clock
            // paces consumption. Producing at the stream clock instead makes
            // every read wait for the next capture and charges that wait to
            // the frame.
            descriptor.source.capture_fps.unwrap_or(30),
            descriptor.source.capture_width.unwrap_or(1280),
            descriptor.source.capture_height.unwrap_or(720),
            descriptor.source.capture_fps.unwrap_or(30),
        )?),
        other => return Err(format!("unknown source kind {other:?}")),
    };
    let sink: Box<dyn FrameSink> = match descriptor.sink.kind.as_str() {
        "frames" => {
            let mut sink = FrameDirSink::new(
                descriptor
                    .sink
                    .dir
                    .as_deref()
                    .ok_or("frames sink needs dir")?,
                wall_w,
                wall_h,
            )?;
            if descriptor.sink.hud {
                sink = sink.with_hud(descriptor.clock.fps);
            }
            Box::new(sink)
        }
        "tcp" => Box::new(TcpFrameSink::new(
            descriptor
                .sink
                .listen
                .as_deref()
                .ok_or("tcp sink needs listen")?,
            wall_w,
            wall_h,
            descriptor.sink.hud,
            descriptor.clock.fps,
        )?),
        "null" => Box::new(NullSink),
        other => return Err(format!("unknown sink kind {other:?}")),
    };
    Ok((source, sink))
}

pub fn run_stream_with(
    descriptor: &StreamDescriptor,
    descriptor_sha256: &str,
    endpoints: &[GpuEndpoint],
    cfg: &StreamRunConfig,
    mut source: Box<dyn FrameSource>,
    mut sink: Box<dyn FrameSink>,
) -> Result<Json, String> {
    descriptor.validate()?;
    if endpoints.is_empty() {
        return Err("stream needs at least one GPU endpoint".to_string());
    }
    let mut placement = Vec::new();
    if descriptor.placement.is_empty() {
        for i in 0..endpoints.len() {
            placement.push(i);
        }
    } else {
        for (target, weight) in &descriptor.placement {
            let idx = endpoints
                .iter()
                .position(|e| &e.target == target)
                .ok_or_else(|| format!("placement target {target:?} has no endpoint"))?;
            for _ in 0..*weight {
                placement.push(idx);
            }
        }
    }
    if placement.is_empty() {
        return Err("stream placement is empty".to_string());
    }
    let listing = fs::read_to_string(&descriptor.stage.listing)
        .map_err(|e| format!("read listing {}: {e}", descriptor.stage.listing.display()))?;
    let listing_sha256 = sha256_hex(listing.as_bytes());
    let claim = match &descriptor.stage.descriptor {
        Some(path) => Some(load_stage_claim(path, &listing_sha256, descriptor)?),
        None => None,
    };
    let (tiles, grid) = match &descriptor.tiles {
        Some(tiles) => (
            tiles.clone(),
            json!({
                "derived": false,
                "tiles": tiles,
            }),
        ),
        None => {
            let claim = claim
                .as_ref()
                .ok_or("tiles omitted but the stage has no descriptor claim to derive from")?;
            let derived = derive_tile_grid(
                &claim.partitionable,
                descriptor.source.width,
                descriptor.source.height,
                placement.len(),
            )?;
            (
                derived.tiles.clone(),
                json!({
                    "derived": true,
                    "slots": derived.slots,
                    "source": [descriptor.source.width, descriptor.source.height],
                    "tiles": derived.tiles,
                    "claim": claim.partitionable.clone(),
                    "reason": derived.reason,
                }),
            )
        }
    };
    if let Some(claim) = &claim {
        validate_partition_claim(&claim.partitionable, descriptor, &tiles)?;
    }
    let claim_summary = claim
        .as_ref()
        .map(|claim| claim.summary.clone())
        .unwrap_or(Json::Null);
    let tile_count = if descriptor.split.is_some() {
        2
    } else {
        tiles.rows * tiles.cols
    };
    let planned_targets: Vec<usize> = if cfg.all_first_target {
        vec![0; tile_count]
    } else {
        (0..tile_count)
            .map(|i| placement[i % placement.len()])
            .collect()
    };
    let mut pools: Vec<Vec<Arc<RemoteExecutor>>> = Vec::with_capacity(endpoints.len());
    for (idx, endpoint) in endpoints.iter().enumerate() {
        let count = planned_targets
            .iter()
            .filter(|target| **target == idx)
            .count()
            .max(1);
        pools.push(
            (0..count)
                .map(|_| {
                    Arc::new(RemoteExecutor::new(
                        endpoint.capability.clone(),
                        endpoint.addr.clone(),
                        endpoint.token.clone(),
                    ))
                })
                .collect(),
        );
    }
    // One persistent session per endpoint for fallback attempts. Reusing it
    // keeps the first failover from paying a new handshake every frame.
    let fallback_pools: Vec<Arc<RemoteExecutor>> = endpoints
        .iter()
        .map(|endpoint| {
            Arc::new(RemoteExecutor::new(
                endpoint.capability.clone(),
                endpoint.addr.clone(),
                endpoint.token.clone(),
            ))
        })
        .collect();
    // The tiled stage is a 2x upscale per tile, so the wall is 2x the source
    // in each dimension.
    let wall_w = descriptor.source.width * 2;
    let wall_h = descriptor.source.height * 2;
    let receipt_dir = descriptor
        .receipt
        .as_ref()
        .and_then(|r| r.dir.clone())
        .unwrap_or_else(|| {
            descriptor
                .sink
                .dir
                .clone()
                .unwrap_or_else(|| PathBuf::from("."))
        });
    fs::create_dir_all(&receipt_dir)
        .map_err(|e| format!("create receipt dir {}: {e}", receipt_dir.display()))?;
    let receipt_path = receipt_dir.join("frames.jsonl");
    let mut receipt = fs::File::create(&receipt_path)
        .map_err(|e| format!("create {}: {e}", receipt_path.display()))?;
    if let Some(dir) = &cfg.record_source {
        fs::create_dir_all(dir)
            .map_err(|e| format!("create source record dir {}: {e}", dir.display()))?;
    }

    let mut leases: Vec<LeaseGuard> = Vec::new();
    let mut host_lease: Option<LeaseGuard> = None;
    let mut lease_ids: BTreeMap<String, String> = BTreeMap::new();
    let mut lease_skips: Vec<Json> = Vec::new();
    if let Some(dir) = &cfg.fleet_dir {
        let fleet = Fleet::new(
            dir,
            format!("jotnar-stream:{}", std::process::id()),
            1,
            1,
            cfg.lease_ms,
        );
        for endpoint in endpoints {
            if !endpoint_reachable(&endpoint.addr, Duration::from_millis(500)) {
                lease_skips.push(json!({
                    "target": endpoint.target,
                    "addr": endpoint.addr,
                    "reason": "unreachable",
                }));
                continue;
            }
            let spec = LeaseSpec::new(
                cfg.fleet_reservation,
                cfg.fleet_job_class,
                &endpoint.target,
                1,
                cfg.lease_ms,
            )
            .with_note("jotnar-stream interactive wall");
            let guard = fleet.register_lease(spec)?;
            lease_ids.insert(endpoint.target.clone(), guard.lease().id.clone());
            leases.push(guard);
        }
        if cfg.fleet_host_cpu_slots > 0 {
            let host = controller_hostname();
            let target = format!("host:{host}");
            let host_fleet = Fleet::new(
                dir,
                format!("jotnar-stream:{}", std::process::id()),
                1,
                1,
                cfg.lease_ms,
            )
            .with_target_capacity(&target, cfg.fleet_host_capacity);
            host_lease = Some(
                host_fleet.register_lease(
                    LeaseSpec::host(
                        cfg.fleet_job_class,
                        &host,
                        cfg.fleet_host_cpu_slots,
                        cfg.lease_ms,
                    )
                    .with_note("jotnar-stream controller/source/state owner"),
                )?,
            );
        }
    }

    let frame_budget = descriptor.clock.deadline_ms;
    let period = Duration::from_millis((1000 / descriptor.clock.fps.max(1)) as u64);
    let limit = cfg.frame_limit.unwrap_or(u64::MAX);
    let mut work_ms = Vec::new();
    let mut matches = 0u64;
    let mut mismatches = 0u64;
    let mut failover_count = 0u64;
    let mut recovery_count = 0u64;
    let mut source_index = 0u64;
    let mut measured = 0u64;
    let started = Instant::now();
    let mut paused = Duration::ZERO;
    let split_policy = descriptor.calibration.as_ref().map(SplitPolicy::new);
    let mut active_split = descriptor.split.clone();
    let mut calibration_pending = split_policy.is_some();
    let mut calibration = Json::Null;
    let mut prev_failed: BTreeSet<String> = BTreeSet::new();
    let mut down_until: BTreeMap<String, u64> = BTreeMap::new();
    let mut warm_fallbacks_pending =
        cfg.warm_fallbacks && descriptor.split.is_some() && endpoints.len() > 1;
    let tile_cols = |split: &Option<ColumnSplit>, col: usize| -> usize {
        match split {
            Some(split) if col == 0 => split.left_cols,
            Some(split) => split.right_cols,
            None => descriptor.source.width / tiles.cols,
        }
    };
    let result_index = |split: &Option<ColumnSplit>, row: usize, col: usize| -> usize {
        if split.is_some() {
            col
        } else {
            row * tiles.cols + col
        }
    };
    loop {
        let mut frame_start = Instant::now();
        for lease in &mut leases {
            lease.renew(cfg.lease_ms)?;
        }
        if let Some(lease) = &mut host_lease {
            lease.renew(cfg.lease_ms)?;
        }
        let Some(frame) = source.next_frame(source_index)? else {
            break;
        };
        if let Some(dir) = &cfg.record_source {
            let path = dir.join(format!("frame_{source_index:06}.rgb"));
            fs::write(&path, &frame.data)
                .map_err(|e| format!("write source record {}: {e}", path.display()))?;
        }
        source_index += 1;
        if calibration_pending {
            if let Some(policy) = split_policy.as_ref() {
                if let Some(declared) = active_split.clone() {
                    let outcome = policy.calibrate(
                        &frame,
                        &declared,
                        &planned_targets,
                        &pools,
                        endpoints,
                        &listing,
                        cfg.timeout_ms,
                        cfg.request_timeout_ms,
                    );
                    calibration = outcome.report;
                    if outcome.ok {
                        // The calibrated split is still a partition claim; a
                        // policy must not pick a shape the compiler rejected.
                        let mut candidate = descriptor.clone();
                        candidate.split = Some(outcome.split.clone());
                        let partitionable = claim
                            .as_ref()
                            .map(|claim| claim.partitionable.clone())
                            .unwrap_or(Json::Null);
                        match validate_partition_claim(&partitionable, &candidate, &tiles) {
                            Ok(()) => active_split = Some(outcome.split),
                            Err(e) => {
                                calibration["ok"] = json!(false);
                                calibration["stage"] = json!("claim");
                                calibration["error"] = json!(e);
                            }
                        }
                    }
                }
            }
            calibration_pending = false;
            // Calibration is setup, not part of this frame's pipeline work.
            frame_start = Instant::now();
            for lease in &mut leases {
                lease.renew(cfg.lease_ms)?;
            }
        }
        if warm_fallbacks_pending {
            let warm_tiles = if let Some(split) = &active_split {
                column_tiles(&frame, split)?
            } else {
                tile_frame(&frame, &tiles)?
            };
            let request_timeout = Duration::from_millis(cfg.request_timeout_ms.max(1));
            for (i, tile) in warm_tiles.into_iter().enumerate() {
                let planned = *planned_targets
                    .get(i)
                    .ok_or_else(|| format!("tile {i} has no planned target"))?;
                for (idx, endpoint) in endpoints.iter().enumerate() {
                    if idx == planned {
                        continue;
                    }
                    let executor = fallback_pools[idx].clone();
                    // A cold fallback compiles here, before the measured loop.
                    let _ = run_tile(
                        executor,
                        endpoint.target.clone(),
                        endpoint.addr.clone(),
                        listing.clone(),
                        tile.clone(),
                        cfg.timeout_ms,
                        request_timeout,
                        cfg.fleet_job_class,
                        cfg.fleet_reservation,
                        lease_ids.get(&endpoint.target).cloned(),
                        Some(now_ms().saturating_add(frame_budget)),
                    );
                }
            }
            warm_fallbacks_pending = false;
            frame_start = Instant::now();
            for lease in &mut leases {
                lease.renew(cfg.lease_ms)?;
            }
            if let Some(lease) = &mut host_lease {
                lease.renew(cfg.lease_ms)?;
            }
        }
        let frame_deadline_ms = now_ms().saturating_add(frame_budget);
        let tile_inputs = if let Some(split) = &active_split {
            column_tiles(&frame, split)?
        } else {
            tile_frame(&frame, &tiles)?
        };
        let mut results = Vec::with_capacity(tile_inputs.len());
        let mut tile_meta: BTreeMap<(usize, usize), (u32, Option<String>, Vec<Json>)> =
            BTreeMap::new();
        let mut handles = Vec::with_capacity(tile_inputs.len());
        let mut used = vec![0usize; endpoints.len()];
        for (i, tile) in tile_inputs.into_iter().enumerate() {
            let planned = *planned_targets
                .get(i)
                .ok_or_else(|| format!("tile {i} has no planned target"))?;
            let slot = used[planned];
            used[planned] += 1;
            let executor = pools
                .get(planned)
                .and_then(|pool| pool.get(slot))
                .cloned()
                .ok_or_else(|| format!("no executor slot {slot} for target {planned}"))?;
            let target = endpoints[planned].target.clone();
            let addr = endpoints[planned].addr.clone();
            let skip_planned = cfg.quarantine_frames > 0
                && down_until
                    .get(&target)
                    .is_some_and(|until| measured < *until);
            let fallbacks: Vec<(GpuEndpoint, Arc<RemoteExecutor>)> = endpoints
                .iter()
                .enumerate()
                .filter(|(idx, _)| *idx != planned)
                .map(|(idx, endpoint)| (endpoint.clone(), fallback_pools[idx].clone()))
                .collect();
            let listing = listing.clone();
            let timeout = cfg.timeout_ms;
            let request_timeout = cfg.request_timeout_ms;
            let job_class = cfg.fleet_job_class;
            let reservation = cfg.fleet_reservation;
            let tile_lease_ids = lease_ids.clone();
            let tile_deadline_ms = frame_deadline_ms;
            handles.push(thread::spawn(move || {
                run_tile_with_failover(
                    executor,
                    target,
                    addr,
                    fallbacks,
                    listing,
                    tile,
                    timeout,
                    request_timeout,
                    skip_planned,
                    job_class,
                    reservation,
                    tile_lease_ids,
                    Some(tile_deadline_ms),
                )
            }));
        }
        for handle in handles {
            match handle.join() {
                Ok(Ok((result, attempts, failover_from, errors))) => {
                    tile_meta.insert((result.row, result.col), (attempts, failover_from, errors));
                    results.push(result);
                }
                Ok(Err(e)) => return Err(e),
                Err(_) => return Err("tile thread panicked".to_string()),
            }
        }
        results.sort_by_key(|r| (r.row, r.col));
        let composited = if let Some(split) = &active_split {
            stitch_columns(split, &results)?
        } else {
            composite(
                descriptor.source.width,
                descriptor.source.height,
                &tiles,
                &results,
            )?
        };
        if source_index <= cfg.warmup_frames {
            continue;
        }
        // A planned target that failed over this frame; a target that failed
        // last frame but not now has rejoined.
        let failed: BTreeSet<String> = tile_meta
            .values()
            .filter_map(|meta| meta.1.clone())
            .collect();
        let recovered: Vec<String> = prev_failed.difference(&failed).cloned().collect();
        prev_failed = failed.clone();
        if cfg.quarantine_frames > 0 {
            // Only a real failed attempt extends the quarantine. A skipped
            // frame also carries `failover_from`, so keying off that alone
            // would keep the target quarantined forever.
            for (attempts, failover_from, _) in tile_meta.values() {
                if *attempts > 1 {
                    if let Some(target) = failover_from {
                        down_until.insert(target.clone(), measured + cfg.quarantine_frames);
                    }
                }
            }
            for target in &recovered {
                down_until.remove(target);
            }
        }
        let frame_failovers = tile_meta.values().filter(|m| m.1.is_some()).count() as u64;
        failover_count += frame_failovers;
        recovery_count += recovered.len() as u64;

        let work = frame_start.elapsed().as_millis() as u64;
        work_ms.push(work);
        let p50_ms = percentile(&work_ms, 50);
        let p95_ms = percentile(&work_ms, 95);
        let p99_ms = percentile(&work_ms, 99);
        let split_meta = active_split.as_ref().map(SplitMeta::from_split);
        let failed_targets: Vec<String> = failed.iter().cloned().collect();
        let mut note_parts = Vec::new();
        if !recovered.is_empty() {
            note_parts.push(format!("recovered {}", recovered.join("+")));
        }
        if !failed_targets.is_empty() {
            note_parts.push(format!("failover {}", failed_targets.join("+")));
        }
        if note_parts.is_empty() {
            note_parts.push("all targets healthy".to_string());
        }
        let note = note_parts.join("; ");

        let tile_metas: Vec<TileMeta> = results
            .iter()
            .map(|r| {
                let (attempts, failover_from, _) = tile_meta
                    .get(&(r.row, r.col))
                    .cloned()
                    .unwrap_or((1, None, Vec::new()));
                let idx = result_index(&active_split, r.row, r.col);
                let planned_target = planned_targets
                    .get(idx)
                    .and_then(|target| endpoints.get(*target))
                    .map(|endpoint| endpoint.target.clone())
                    .unwrap_or_default();
                TileMeta {
                    row: r.row,
                    col: r.col,
                    target: r.target.clone(),
                    addr: r.addr.clone(),
                    planned_target,
                    cols: tile_cols(&active_split, r.col),
                    latency_ms: r.done_ms.saturating_sub(r.submit_ms),
                    worker_ms: r.worker_ms,
                    submit_call_ms: r.submit_call_ms,
                    status_ms: r.status_ms,
                    result_ms: r.result_ms,
                    attempts,
                    failover_from,
                    job_id: r.job_id.clone(),
                    ok: true,
                }
            })
            .collect();
        let mut placement: BTreeMap<String, (usize, usize)> = BTreeMap::new();
        for tile in &tile_metas {
            let entry = placement
                .entry(tile.planned_target.clone())
                .or_insert((0, 0));
            entry.0 += 1;
            entry.1 += tile.cols;
        }
        let placement: Vec<Json> = placement
            .into_iter()
            .map(|(target, (tiles, cols))| json!({"target": target, "tiles": tiles, "cols": cols}))
            .collect();

        let meta = FrameMeta {
            index: measured,
            work_ms: work,
            budget_ms: frame_budget,
            deadline_ok: work <= frame_budget,
            mode: if active_split.is_some() {
                "columns".to_string()
            } else {
                "tile-grid".to_string()
            },
            p50_ms,
            p95_ms,
            p99_ms,
            split: split_meta.clone(),
            failovers: failover_count,
            recoveries: recovery_count,
            failed_targets: failed_targets.clone(),
            recovered_targets: recovered.clone(),
            note: note.clone(),
            tiles: tile_metas.clone(),
        };
        let wall = Frame::rgb(measured, wall_w, wall_h, composited)?;
        sink.write_meta(&wall, &meta)?;

        let expected_path = cfg
            .reference_dir
            .as_ref()
            .map(|dir| dir.join(format!("frame_{:06}.rgb", measured)));
        let mut verdict = Json::Null;
        if let Some(path) = expected_path {
            let want =
                fs::read(&path).map_err(|e| format!("read reference {}: {e}", path.display()))?;
            let matched = want == wall.data;
            if matched {
                matches += 1;
            } else {
                mismatches += 1;
            }
            verdict = json!({
                "reference": path.display().to_string(),
                "reference_sha256": sha256_hex(&want),
                "match": matched,
            });
        }

        let line = json!({
            "index": measured,
            "ts_ms": frame.ts_ms,
            "started_ms": now_ms().saturating_sub(work),
            "work_ms": work,
            "deadline_ms": frame_budget,
            "deadline_ok": work <= frame_budget,
            "frame_deadline_ms": frame_deadline_ms,
            "late_ms": work as i64 - frame_budget as i64,
            "mode": meta.mode,
            "split": split_meta,
            "placement": placement,
            "p50_ms": p50_ms,
            "p95_ms": p95_ms,
            "p99_ms": p99_ms,
            "failovers": failover_count,
            "recoveries": recovery_count,
            "failed_targets": failed_targets,
            "recovered_targets": recovered,
            "note": note,
            "wall_sha256": wall.sha256(),
            "wall_bytes": wall.data.len(),
            "verdict": verdict,
            "tiles": results.iter().map(|r| json!({
                "row": r.row,
                "col": r.col,
                "target": r.target,
                "addr": r.addr,
                "job_id": r.job_id,
                "submit_ms": r.submit_ms,
                "submit_call_ms": r.submit_call_ms,
                "status_ms": r.status_ms,
                "result_ms": r.result_ms,
                "worker_ms": r.worker_ms,
                "done_ms": r.done_ms,
                "deadline_ms": r.deadline_ms,
                "late_ms": r.late_ms,
                "sha256": r.sha256,
                "bytes": r.bytes,
                "cols": tile_cols(&active_split, r.col),
                "attempts": tile_meta.get(&(r.row, r.col)).map(|m| m.0).unwrap_or(1),
                "failover_from": tile_meta.get(&(r.row, r.col)).and_then(|m| m.1.clone()),
                "errors": tile_meta.get(&(r.row, r.col)).map(|m| m.2.clone()).unwrap_or_default(),
            })).collect::<Vec<_>>(),
        });
        use std::io::Write;
        writeln!(receipt, "{}", line).map_err(|e| format!("write receipt: {e}"))?;
        measured += 1;
        if measured >= limit {
            break;
        }

        // Pace to the stream clock. The measured `work_ms` excludes this sleep.
        let elapsed = frame_start.elapsed();
        if elapsed < period {
            let sleep = period - elapsed;
            thread::sleep(sleep);
            paused += sleep;
        }
    }
    drop(receipt);

    let over_budget = work_ms.iter().filter(|w| **w > frame_budget).count() as u64;
    let summary = json!({
        "schema": STREAM_RECEIPT_SCHEMA,
        "ok": mismatches == 0 && over_budget == 0,
        "stream": descriptor.name,
        "descriptor_sha256": descriptor_sha256,
        "listing": descriptor.stage.listing.display().to_string(),
        "listing_sha256": listing_sha256,
        "source": source.describe(),
        "sink": sink.describe(),
        "clock": descriptor.clock,
        "tiles": &tiles,
        "grid": grid,
        "mode": if active_split.is_some() {
            "columns"
        } else {
            "tile-grid"
        },
        "split": active_split.as_ref().map(SplitMeta::from_split),
        "calibration": calibration,
        "placement": descriptor.placement,
        "determinism": descriptor.determinism,
        "stage_descriptor": claim_summary,
        "controller": {
            "process": format!("jotnar-stream:{}", std::process::id()),
            "source_owner": "controller",
            "state_owner": "controller",
        },
        "frames": measured,
        "wall_ms": started.elapsed().as_millis() as u64,
        "paused_ms": paused.as_millis() as u64,
        "latency_ms": {
            "p50": percentile(&work_ms, 50),
            "p95": percentile(&work_ms, 95),
            "p99": percentile(&work_ms, 99),
            "max": work_ms.iter().copied().max().unwrap_or(0),
            "over_budget": over_budget,
        },
        "failovers": failover_count,
        "recoveries": recovery_count,
        "exactness": match cfg.reference_dir {
            Some(_) => json!({"matches": matches, "mismatches": mismatches}),
            None => Json::Null,
        },
        "leases": leases.iter().map(|l| l.lease()).collect::<Vec<_>>(),
        "fleet": {
            "enabled": cfg.fleet_dir.is_some(),
            "reservation": cfg.fleet_reservation.as_str(),
            "job_class": cfg.fleet_job_class.as_str(),
            "lease_ids": lease_ids,
            "host_lease": host_lease.as_ref().map(|lease| lease.lease()),
            "skips": lease_skips,
        },
        "receipt": receipt_path.display().to_string(),
    });
    let summary_path = receipt_dir.join("summary.json");
    fs::write(
        &summary_path,
        serde_json::to_vec_pretty(&summary).map_err(|e| e.to_string())?,
    )
    .map_err(|e| format!("write {}: {e}", summary_path.display()))?;
    Ok(summary)
}
