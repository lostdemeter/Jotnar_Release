//! Controller-side fleet leases and admission.
//!
//! This module is the smallest shared object that lets independent controller
//! processes and the DOOM coordinator agree on who has reserved capacity. It
//! is deliberately not a scheduler, a daemon, or a VM abstraction:
//!
//! - a **lease** is a JSON file with an owner, class, target, slot count, and
//!   an expiry; the owner must renew it;
//! - a **batch admission** is a short expiring reservation taken for one stage,
//!   so a killed client cannot hold a slot forever;
//! - a **waiter** is a queued request ordered by its original request time.
//!
//! Enforcement is advisory: the controller refuses to over-admit; the executor
//! queue still accepts whatever it is given. The receipt records that fact.
//!
//! All timestamps are Unix milliseconds. The fleet directory must be on shared
//! storage visible to every participant; the trusted-LAN assumption is the
//! same one the token already makes.

use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value as Json};

pub const LEASE_SCHEMA: &str = "jotnar.lease/2";
pub const LEASE_SCHEMA_V1: &str = "jotnar.lease/1";
pub const ADMISSION_SCHEMA: &str = "jotnar.fleet.admission/1";
pub const WAITER_SCHEMA: &str = "jotnar.fleet.waiter/1";
pub const ADMISSION_RECORD_SCHEMA: &str = "jotnar.fleet.admission_record/2";

/// How a lease consumes the target: `exclusive` reserves the whole target,
/// `shared` consumes `gpu_contexts` from the declared capacity.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Reservation {
    Exclusive,
    Shared,
}

impl Reservation {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw {
            "exclusive" => Some(Self::Exclusive),
            "shared" => Some(Self::Shared),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Exclusive => "exclusive",
            Self::Shared => "shared",
        }
    }
}

/// Runner priority class, independent of the reservation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum JobClass {
    Interactive,
    Serving,
    Batch,
}

impl JobClass {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw {
            "interactive" => Some(Self::Interactive),
            "serving" => Some(Self::Serving),
            "batch" | "low" | "background" => Some(Self::Batch),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Interactive => "interactive",
            Self::Serving => "serving",
            Self::Batch => "batch",
        }
    }
}

/// Placement hints recorded by the fleet; the controller still decides.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Affinity {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub prefer: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub avoid: Vec<String>,
}

/// A controller reservation on one executor target.
///
/// `jotnar.lease/2` separates the reservation (`exclusive|shared`) from the
/// job priority (`job_class`). A `/1` file is read with defaults:
/// `reservation=shared`, `job_class=class`, `gpu_contexts=slots`, no deadline,
/// and empty affinity. Capacity is the controller's declaration, so an
/// interactive `/1` lease is shared with its slot count, not exclusive.
#[derive(Clone, Debug, Serialize)]
pub struct Lease {
    pub schema: String,
    pub id: String,
    pub owner: String,
    pub reservation: Reservation,
    pub job_class: JobClass,
    pub target: String,
    pub gpu_contexts: u32,
    #[serde(default)]
    pub cpu_slots: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub deadline_ms: Option<u64>,
    #[serde(default)]
    pub affinity: Affinity,
    pub created_ms: u64,
    pub renewed_ms: u64,
    pub expires_ms: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pid: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

#[derive(Deserialize)]
struct LeaseWire {
    #[serde(default)]
    schema: Option<String>,
    id: String,
    owner: String,
    #[serde(default)]
    reservation: Option<String>,
    #[serde(default)]
    job_class: Option<String>,
    #[serde(default)]
    class: Option<String>,
    target: String,
    #[serde(default)]
    gpu_contexts: Option<u32>,
    #[serde(default)]
    slots: Option<u32>,
    #[serde(default)]
    cpu_slots: u32,
    #[serde(default)]
    deadline_ms: Option<u64>,
    #[serde(default)]
    affinity: Affinity,
    created_ms: u64,
    renewed_ms: u64,
    expires_ms: u64,
    #[serde(default)]
    pid: Option<u32>,
    #[serde(default)]
    note: Option<String>,
}

impl<'de> Deserialize<'de> for Lease {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let wire = LeaseWire::deserialize(deserializer)?;
        let reservation = wire
            .reservation
            .as_deref()
            .and_then(Reservation::parse)
            .unwrap_or(Reservation::Shared);
        let job_class = wire
            .job_class
            .as_deref()
            .or(wire.class.as_deref())
            .and_then(JobClass::parse)
            .unwrap_or(JobClass::Batch);
        Ok(Lease {
            schema: wire.schema.unwrap_or_else(|| LEASE_SCHEMA.to_string()),
            id: wire.id,
            owner: wire.owner,
            reservation,
            job_class,
            target: wire.target,
            gpu_contexts: wire.gpu_contexts.or(wire.slots).unwrap_or(1),
            cpu_slots: wire.cpu_slots,
            deadline_ms: wire.deadline_ms,
            affinity: wire.affinity,
            created_ms: wire.created_ms,
            renewed_ms: wire.renewed_ms,
            expires_ms: wire.expires_ms,
            pid: wire.pid,
            note: wire.note,
        })
    }
}

/// The evidence for one stage's admission decision.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AdmissionRecord {
    pub schema: String,
    pub target: String,
    pub owner: String,
    pub class: String,
    #[serde(default)]
    pub reservation: String,
    #[serde(default)]
    pub job_class: String,
    pub decision: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub admission_id: Option<String>,
    pub waited_ms: u64,
    pub attempts: u32,
    pub deferrals: u32,
    pub reason: String,
    pub capacity: u32,
    pub interactive_slots: u32,
    #[serde(default)]
    pub reserved_contexts: u32,
    #[serde(default)]
    pub exclusive: bool,
    pub in_flight_batch: u32,
    #[serde(default)]
    pub gpu_contexts: u32,
    #[serde(default)]
    pub cpu_slots: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub deadline_ms: Option<u64>,
    #[serde(default)]
    pub lease_ids: Vec<String>,
    #[serde(default)]
    pub interactive_leases: Vec<Lease>,
    #[serde(default)]
    pub exclusive_leases: Vec<Lease>,
}

impl AdmissionRecord {
    pub fn json(&self) -> Json {
        serde_json::to_value(self).unwrap_or_else(|_| json!({}))
    }
}

/// A held batch admission. Dropping it releases the slot.
#[derive(Debug)]
pub struct AdmissionGuard {
    record: AdmissionRecord,
    path: PathBuf,
}

impl AdmissionGuard {
    pub fn record(&self) -> &AdmissionRecord {
        &self.record
    }
}

impl Drop for AdmissionGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

/// A renewal-capable lease held by this process.
#[derive(Debug)]
pub struct LeaseGuard {
    dir: PathBuf,
    lease: Lease,
    revoked: bool,
}

impl LeaseGuard {
    pub fn lease(&self) -> &Lease {
        &self.lease
    }

    /// Renew the lease and push its expiry out. Returns an error instead of
    /// panicking so a coordinator can record a renewal failure.
    pub fn renew(&mut self, lifetime_ms: u64) -> Result<(), String> {
        let now = now_ms();
        self.lease.renewed_ms = now;
        self.lease.expires_ms = now.saturating_add(lifetime_ms.max(1));
        write_json_atomic(&lease_path(&self.dir, &self.lease.id), &self.lease)
    }

    pub fn revoke(&mut self) {
        if !self.revoked {
            let _ = fs::remove_file(lease_path(&self.dir, &self.lease.id));
            self.revoked = true;
        }
    }
}

impl Drop for LeaseGuard {
    fn drop(&mut self) {
        self.revoke();
    }
}

#[derive(Debug)]
pub enum AdmissionError {
    Rejected(AdmissionRecord),
    Io(String),
}

impl AdmissionError {
    pub fn record(&self) -> Option<&AdmissionRecord> {
        match self {
            AdmissionError::Rejected(record) => Some(record),
            AdmissionError::Io(_) => None,
        }
    }

    pub fn message(&self) -> String {
        match self {
            AdmissionError::Rejected(record) => format!(
                "admission rejected for target {}: {}",
                record.target, record.reason
            ),
            AdmissionError::Io(e) => e.clone(),
        }
    }
}

/// Controller-side handle on the shared fleet directory.
#[derive(Clone, Debug)]
pub struct Fleet {
    dir: PathBuf,
    owner: String,
    capacity: u32,
    target_capacities: BTreeMap<String, u32>,
    max_wait: Duration,
    hold_ms: u64,
}

/// The description of a lease to register.
#[derive(Clone, Debug)]
pub struct LeaseSpec {
    pub reservation: Reservation,
    pub job_class: JobClass,
    pub target: String,
    pub gpu_contexts: u32,
    pub cpu_slots: u32,
    pub deadline_ms: Option<u64>,
    pub affinity: Affinity,
    pub lifetime_ms: u64,
    pub note: Option<String>,
}

impl LeaseSpec {
    pub fn new(
        reservation: Reservation,
        job_class: JobClass,
        target: impl Into<String>,
        gpu_contexts: u32,
        lifetime_ms: u64,
    ) -> Self {
        Self {
            reservation,
            job_class,
            target: target.into(),
            gpu_contexts: gpu_contexts.max(1),
            cpu_slots: 0,
            deadline_ms: None,
            affinity: Affinity::default(),
            lifetime_ms: lifetime_ms.max(1),
            note: None,
        }
    }

    pub fn shared(
        job_class: JobClass,
        target: impl Into<String>,
        gpu_contexts: u32,
        lifetime_ms: u64,
    ) -> Self {
        Self::new(
            Reservation::Shared,
            job_class,
            target,
            gpu_contexts,
            lifetime_ms,
        )
    }

    pub fn exclusive(
        job_class: JobClass,
        target: impl Into<String>,
        gpu_contexts: u32,
        lifetime_ms: u64,
    ) -> Self {
        Self::new(
            Reservation::Exclusive,
            job_class,
            target,
            gpu_contexts,
            lifetime_ms,
        )
    }

    /// A controller-host lease. The target is `host:<hostname>`, the unit is
    /// `cpu_slots` (not GPU contexts), and the reservation is shared by
    /// default so several controllers can coexist in the host pool.
    pub fn host(
        job_class: JobClass,
        hostname: impl AsRef<str>,
        cpu_slots: u32,
        lifetime_ms: u64,
    ) -> Self {
        let mut spec = Self::new(
            Reservation::Shared,
            job_class,
            format!("host:{}", hostname.as_ref()),
            1,
            lifetime_ms,
        );
        spec.gpu_contexts = 0;
        spec.cpu_slots = cpu_slots.max(1);
        spec
    }

    pub fn with_note(mut self, note: impl Into<String>) -> Self {
        self.note = Some(note.into());
        self
    }

    pub fn with_cpu_slots(mut self, cpu_slots: u32) -> Self {
        self.cpu_slots = cpu_slots;
        self
    }

    pub fn with_deadline(mut self, deadline_ms: Option<u64>) -> Self {
        self.deadline_ms = deadline_ms;
        self
    }

    pub fn with_affinity(mut self, affinity: Affinity) -> Self {
        self.affinity = affinity;
        self
    }
}

impl Fleet {
    /// `capacity` is the controller's declared batch+interactive slot count per
    /// target. `max_wait_ms` turns indefinite deferral into a recorded
    /// rejection. `hold_ms` bounds an admission if the process dies.
    pub fn new(
        dir: impl Into<PathBuf>,
        owner: impl Into<String>,
        capacity: u32,
        max_wait_ms: u64,
        hold_ms: u64,
    ) -> Self {
        Self {
            dir: dir.into(),
            owner: owner.into(),
            capacity: capacity.max(1),
            target_capacities: BTreeMap::new(),
            max_wait: Duration::from_millis(max_wait_ms.max(1)),
            hold_ms: hold_ms.max(1),
        }
    }

    /// Override the capacity for one target. Host (`host:<name>`) targets use
    /// their own CPU-slot pool; GPU targets keep the default capacity.
    pub fn with_target_capacity(mut self, target: impl Into<String>, capacity: u32) -> Self {
        self.target_capacities
            .insert(target.into(), capacity.max(1));
        self
    }

    pub fn capacity_for(&self, target: &str) -> u32 {
        self.target_capacities
            .get(target)
            .copied()
            .unwrap_or(self.capacity)
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    pub fn owner(&self) -> &str {
        &self.owner
    }

    pub fn capacity(&self) -> u32 {
        self.capacity
    }

    pub fn max_wait_ms(&self) -> u64 {
        self.max_wait.as_millis() as u64
    }

    pub fn ensure_dirs(&self) -> Result<(), String> {
        for sub in ["leases", "waiters", "admissions"] {
            fs::create_dir_all(self.dir.join(sub))
                .map_err(|e| format!("create fleet dir {}: {e}", self.dir.display()))?;
        }
        Ok(())
    }

    /// Register a reservation and keep it until revoked or dropped. Exclusive
    /// reservations are target-wide: a second exclusive (or a shared lease
    /// behind one) is refused with the holder in the error. Shared leases may
    /// coexist within the controller's declared capacity.
    pub fn register_lease(&self, spec: LeaseSpec) -> Result<LeaseGuard, String> {
        self.ensure_dirs()?;
        let _lock = FileLock::acquire(&self.dir.join("fleet.lock"), Duration::from_secs(10))?;
        let now = now_ms();
        let live = self.live_leases()?;
        if let Some(conflict) = self.lease_conflict(&spec, &live) {
            return Err(conflict);
        }
        let lease = Lease {
            schema: LEASE_SCHEMA.to_string(),
            id: format!(
                "{}-{}-{}-{}-{}",
                safe_component(&self.owner),
                spec.target,
                spec.reservation.as_str(),
                std::process::id(),
                now
            ),
            owner: self.owner.clone(),
            reservation: spec.reservation,
            job_class: spec.job_class,
            target: spec.target.clone(),
            gpu_contexts: spec.gpu_contexts,
            cpu_slots: spec.cpu_slots,
            deadline_ms: spec.deadline_ms,
            affinity: spec.affinity,
            created_ms: now,
            renewed_ms: now,
            expires_ms: now.saturating_add(spec.lifetime_ms.max(1)),
            pid: Some(std::process::id()),
            note: spec.note,
        };
        write_json_atomic(&lease_path(&self.dir, &lease.id), &lease)?;
        Ok(LeaseGuard {
            dir: self.dir.clone(),
            lease,
            revoked: false,
        })
    }

    fn live_leases(&self) -> Result<Vec<Lease>, String> {
        let now = now_ms();
        let mut out = Vec::new();
        for path in json_files(&self.dir.join("leases"))? {
            match read_json::<Lease>(&path) {
                Ok(lease) => {
                    if lease.expires_ms <= now {
                        let _ = fs::remove_file(&path);
                    } else {
                        out.push(lease);
                    }
                }
                Err(_) => {
                    let _ = fs::remove_file(&path);
                }
            }
        }
        Ok(out)
    }

    fn lease_conflict(&self, spec: &LeaseSpec, live: &[Lease]) -> Option<String> {
        let same: Vec<&Lease> = live
            .iter()
            .filter(|lease| lease.target == spec.target)
            .collect();
        if spec.reservation == Reservation::Exclusive {
            if let Some(other) = same.iter().find(|lease| lease.owner != self.owner) {
                return Some(format!(
                    "target {} is already reserved by {} ({}, lease {}, expires {})",
                    spec.target,
                    other.owner,
                    other.reservation.as_str(),
                    other.id,
                    other.expires_ms
                ));
            }
            return None;
        }
        if let Some(other) = same
            .iter()
            .find(|lease| lease.reservation == Reservation::Exclusive)
        {
            return Some(format!(
                "target {} is exclusively reserved by {} (lease {}, expires {})",
                spec.target, other.owner, other.id, other.expires_ms
            ));
        }
        let host = is_host_target(&spec.target);
        let used = same.iter().fold(0u32, |sum, lease| {
            sum.saturating_add(if host {
                lease.cpu_slots
            } else {
                lease.gpu_contexts
            })
        });
        let requested = if host {
            spec.cpu_slots
        } else {
            spec.gpu_contexts
        };
        let capacity = self.capacity_for(&spec.target);
        if used.saturating_add(requested) > capacity {
            return Some(format!(
                "target {} has {} of {} shared {} reserved; {} requested",
                spec.target,
                used,
                capacity,
                if host { "cpu slot(s)" } else { "context(s)" },
                requested
            ));
        }
        None
    }

    #[allow(clippy::too_many_arguments)]
    fn make_record(
        &self,
        target: &str,
        decision: &str,
        admission_id: Option<String>,
        waited_ms: u64,
        attempts: u32,
        deferrals: u32,
        reason: String,
        view: &Inspect,
        max_reserved_contexts: u32,
        seen_leases: &BTreeMap<String, Lease>,
        seen_exclusive: &BTreeMap<String, Lease>,
    ) -> AdmissionRecord {
        let reserved = max_reserved_contexts.max(view.reserved_contexts);
        AdmissionRecord {
            schema: ADMISSION_RECORD_SCHEMA.to_string(),
            target: target.to_string(),
            owner: self.owner.clone(),
            class: JobClass::Batch.as_str().to_string(),
            reservation: Reservation::Shared.as_str().to_string(),
            job_class: JobClass::Batch.as_str().to_string(),
            decision: decision.to_string(),
            admission_id,
            waited_ms,
            attempts,
            deferrals,
            reason,
            capacity: self.capacity,
            interactive_slots: reserved,
            reserved_contexts: reserved,
            exclusive: !seen_exclusive.is_empty(),
            in_flight_batch: view.in_flight_batch,
            gpu_contexts: 1,
            cpu_slots: 0,
            deadline_ms: None,
            lease_ids: seen_leases.keys().cloned().collect(),
            interactive_leases: seen_leases.values().cloned().collect(),
            exclusive_leases: seen_exclusive.values().cloned().collect(),
        }
    }

    /// Wait for a batch admission on `target`, or reject after the configured
    /// wait. `stage` is evidence only; it does not affect ordering.
    pub fn acquire_batch(
        &self,
        target: &str,
        stage: &str,
    ) -> Result<AdmissionGuard, AdmissionError> {
        self.ensure_dirs().map_err(AdmissionError::Io)?;
        let started = Instant::now();
        let waiter = Waiter::new(&self.owner, target, stage);
        let waiter_path = waiter_path(&self.dir, &waiter.id);
        write_json_atomic(&waiter_path, &waiter).map_err(AdmissionError::Io)?;

        let mut attempts = 0u32;
        let mut deferrals = 0u32;
        let mut last_reason = "no batch slot available".to_string();
        let mut seen_leases: BTreeMap<String, Lease> = BTreeMap::new();
        let mut seen_exclusive: BTreeMap<String, Lease> = BTreeMap::new();
        let mut max_reserved_contexts = 0u32;

        loop {
            attempts += 1;
            let locked = FileLock::acquire(&self.dir.join("fleet.lock"), Duration::from_secs(10));
            let held = match locked {
                Ok(lock) => lock,
                Err(e) => {
                    let _ = fs::remove_file(&waiter_path);
                    return Err(AdmissionError::Io(e));
                }
            };
            let view = match self.inspect(target) {
                Ok(view) => view,
                Err(e) => {
                    drop(held);
                    let _ = fs::remove_file(&waiter_path);
                    return Err(AdmissionError::Io(e));
                }
            };
            for lease in &view.interactive_leases {
                seen_leases.insert(lease.id.clone(), lease.clone());
            }
            for lease in &view.exclusive_leases {
                seen_exclusive.insert(lease.id.clone(), lease.clone());
            }
            max_reserved_contexts = max_reserved_contexts.max(view.reserved_contexts);
            if view.in_flight_batch < view.available_batch() && view.oldest_waiter(&waiter.id) {
                let admission = Admission {
                    schema: ADMISSION_SCHEMA.to_string(),
                    id: waiter.id.clone(),
                    owner: self.owner.clone(),
                    class: "batch".to_string(),
                    target: target.to_string(),
                    stage: stage.to_string(),
                    granted_ms: now_ms(),
                    expires_ms: now_ms().saturating_add(self.hold_ms),
                };
                let path = admission_path(&self.dir, &admission.id);
                if let Err(e) = write_json_atomic(&path, &admission) {
                    drop(held);
                    let _ = fs::remove_file(&waiter_path);
                    return Err(AdmissionError::Io(e));
                }
                let _ = fs::remove_file(&waiter_path);
                drop(held);
                let reason = if deferrals == 0 {
                    "batch slot available".to_string()
                } else {
                    format!("batch slot available after {deferrals} deferral(s): {last_reason}")
                };
                let record = self.make_record(
                    target,
                    "admitted",
                    Some(admission.id.clone()),
                    started.elapsed().as_millis() as u64,
                    attempts,
                    deferrals,
                    reason,
                    &view,
                    max_reserved_contexts,
                    &seen_leases,
                    &seen_exclusive,
                );
                self.sweep();
                return Ok(AdmissionGuard { record, path });
            }

            last_reason = view.reason(target, &waiter.id);
            // Keep the waiter alive with a fresh seen_ms so a dead peer is
            // reaped quickly without expiring a live one.
            let mut alive = waiter.clone();
            alive.seen_ms = now_ms();
            alive.expires_ms = alive.seen_ms.saturating_add(WAITER_TTL_MS);
            let _ = write_json_atomic(&waiter_path, &alive);
            deferrals += 1;
            drop(held);

            if started.elapsed() >= self.max_wait {
                let _ = fs::remove_file(&waiter_path);
                let record = self.make_record(
                    target,
                    "rejected",
                    None,
                    started.elapsed().as_millis() as u64,
                    attempts,
                    deferrals,
                    format!(
                        "admission wait exceeded {} ms: {last_reason}",
                        self.max_wait.as_millis()
                    ),
                    &view,
                    max_reserved_contexts,
                    &seen_leases,
                    &seen_exclusive,
                );
                self.sweep();
                return Err(AdmissionError::Rejected(record));
            }

            // A short, slightly increasing backoff: enough to let one stage
            // finish without spinning a core in the controller.
            let delay = 20u64.saturating_add(u64::from(attempts.min(8)) * 5);
            thread::sleep(Duration::from_millis(delay));
        }
    }

    fn inspect(&self, target: &str) -> Result<Inspect, String> {
        let now = now_ms();
        let mut reserved_contexts = 0u32;
        let mut interactive_leases = Vec::new();
        let mut exclusive_leases = Vec::new();
        for path in json_files(&self.dir.join("leases"))? {
            match read_json::<Lease>(&path) {
                Ok(lease) => {
                    if lease.expires_ms <= now {
                        let _ = fs::remove_file(&path);
                        continue;
                    }
                    if lease.target != target {
                        continue;
                    }
                    if lease.reservation == Reservation::Exclusive {
                        exclusive_leases.push(lease.clone());
                    } else {
                        reserved_contexts = reserved_contexts.saturating_add(lease.gpu_contexts);
                    }
                    interactive_leases.push(lease);
                }
                Err(_) => {
                    // A half-written or foreign file must not wedge admission.
                    let _ = fs::remove_file(&path);
                }
            }
        }

        let mut in_flight_batch = 0u32;
        for path in json_files(&self.dir.join("admissions"))? {
            match read_json::<Admission>(&path) {
                Ok(admission) => {
                    if admission.expires_ms <= now {
                        let _ = fs::remove_file(&path);
                        continue;
                    }
                    if admission.class == "batch" && admission.target == target {
                        in_flight_batch = in_flight_batch.saturating_add(1);
                    }
                }
                Err(_) => {
                    let _ = fs::remove_file(&path);
                }
            }
        }

        let mut waiters = Vec::new();
        for path in json_files(&self.dir.join("waiters"))? {
            match read_json::<Waiter>(&path) {
                Ok(waiter) => {
                    if waiter.expires_ms <= now {
                        let _ = fs::remove_file(&path);
                        continue;
                    }
                    if waiter.target == target {
                        waiters.push(waiter);
                    }
                }
                Err(_) => {
                    let _ = fs::remove_file(&path);
                }
            }
        }
        waiters
            .sort_by(|a, b| (a.requested_ms, a.id.as_str()).cmp(&(b.requested_ms, b.id.as_str())));
        Ok(Inspect {
            capacity: self.capacity,
            reserved_contexts,
            in_flight_batch,
            exclusive_leases,
            interactive_leases,
            waiters,
        })
    }

    /// Best-effort cleanup of expired artifacts outside the lock.
    pub fn sweep(&self) {
        let now = now_ms();
        for sub in ["leases", "admissions", "waiters"] {
            let Ok(paths) = json_files(&self.dir.join(sub)) else {
                continue;
            };
            for path in paths {
                let expired = match sub {
                    "leases" => read_json::<Lease>(&path)
                        .map(|v| v.expires_ms <= now)
                        .unwrap_or(true),
                    "admissions" => read_json::<Admission>(&path)
                        .map(|v| v.expires_ms <= now)
                        .unwrap_or(true),
                    _ => read_json::<Waiter>(&path)
                        .map(|v| v.expires_ms <= now)
                        .unwrap_or(true),
                };
                if expired {
                    let _ = fs::remove_file(&path);
                }
            }
        }
    }
}

struct Inspect {
    capacity: u32,
    reserved_contexts: u32,
    in_flight_batch: u32,
    exclusive_leases: Vec<Lease>,
    interactive_leases: Vec<Lease>,
    waiters: Vec<Waiter>,
}

impl Inspect {
    fn available_batch(&self) -> u32 {
        if !self.exclusive_leases.is_empty() {
            0
        } else {
            self.capacity.saturating_sub(self.reserved_contexts)
        }
    }

    fn oldest_waiter(&self, id: &str) -> bool {
        self.waiters.first().map(|w| w.id == id).unwrap_or(false)
    }

    fn reason(&self, target: &str, id: &str) -> String {
        if let Some(lease) = self.exclusive_leases.first() {
            return format!(
                "target {target} is exclusively reserved by {} (lease {}, {} context(s), expires {})",
                lease.owner, lease.id, lease.gpu_contexts, lease.expires_ms
            );
        }
        if self.reserved_contexts >= self.capacity {
            let owners = self
                .interactive_leases
                .iter()
                .map(|l| format!("{}:{}", l.owner, l.gpu_contexts))
                .collect::<Vec<_>>()
                .join(",");
            return format!(
                "target {target} has {} of {} context(s) reserved by {owners}",
                self.reserved_contexts, self.capacity
            );
        }
        if self.in_flight_batch >= self.available_batch() {
            return format!(
                "target {target} batch slots full ({}/{} in flight, {} reserved)",
                self.in_flight_batch,
                self.available_batch(),
                self.reserved_contexts
            );
        }
        if !self.oldest_waiter(id) {
            return format!("target {target} is waiting for an older queued stage");
        }
        "batch slot not granted".to_string()
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Waiter {
    schema: String,
    id: String,
    owner: String,
    target: String,
    stage: String,
    requested_ms: u64,
    seen_ms: u64,
    expires_ms: u64,
}

impl Waiter {
    fn new(owner: &str, target: &str, stage: &str) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(1);
        let seq = SEQ.fetch_add(1, Ordering::Relaxed);
        let now = now_ms();
        Self {
            schema: WAITER_SCHEMA.to_string(),
            id: format!(
                "{}-{}-{}-{}-{}",
                safe_component(owner),
                target,
                std::process::id(),
                seq,
                now
            ),
            owner: owner.to_string(),
            target: target.to_string(),
            stage: stage.to_string(),
            requested_ms: now,
            seen_ms: now,
            expires_ms: now.saturating_add(WAITER_TTL_MS),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Admission {
    schema: String,
    id: String,
    owner: String,
    class: String,
    target: String,
    stage: String,
    granted_ms: u64,
    expires_ms: u64,
}

const WAITER_TTL_MS: u64 = 2_000;

struct FileLock {
    path: PathBuf,
}

impl FileLock {
    fn acquire(path: &Path, timeout: Duration) -> Result<Self, String> {
        let start = Instant::now();
        loop {
            match OpenOptions::new().write(true).create_new(true).open(path) {
                Ok(mut file) => {
                    let _ = writeln!(file, "{}", now_ms());
                    return Ok(Self {
                        path: path.to_path_buf(),
                    });
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                    if let Ok(meta) = fs::metadata(path) {
                        if let Ok(modified) = meta.modified() {
                            if modified.elapsed().unwrap_or_default() > Duration::from_secs(10) {
                                let _ = fs::remove_file(path);
                                continue;
                            }
                        }
                    }
                    if start.elapsed() > timeout {
                        return Err(format!("fleet lock {} is busy", path.display()));
                    }
                    thread::sleep(Duration::from_millis(2));
                }
                Err(e) => return Err(format!("fleet lock {}: {e}", path.display())),
            }
        }
    }
}

impl Drop for FileLock {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

pub fn is_host_target(target: &str) -> bool {
    target.starts_with("host:")
}

/// Stable controller host identity for the host lease. `JOTNAR_HOSTNAME`
/// overrides `/etc/hostname` for tests or renamed hosts.
pub fn controller_hostname() -> String {
    std::env::var("JOTNAR_HOSTNAME")
        .ok()
        .or_else(|| {
            fs::read_to_string("/etc/hostname")
                .ok()
                .map(|text| text.trim().to_string())
        })
        .filter(|text| !text.is_empty())
        .unwrap_or_else(|| "controller".to_string())
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn safe_component(value: &str) -> String {
    value
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == '.' {
                c
            } else {
                '_'
            }
        })
        .collect()
}

fn lease_path(dir: &Path, id: &str) -> PathBuf {
    dir.join("leases").join(format!("{id}.json"))
}

fn admission_path(dir: &Path, id: &str) -> PathBuf {
    dir.join("admissions").join(format!("{id}.json"))
}

fn waiter_path(dir: &Path, id: &str) -> PathBuf {
    dir.join("waiters").join(format!("{id}.json"))
}

fn json_files(dir: &Path) -> Result<Vec<PathBuf>, String> {
    let mut out = Vec::new();
    let entries = match fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(out),
        Err(e) => return Err(format!("read {}: {e}", dir.display())),
    };
    for entry in entries {
        let entry = entry.map_err(|e| format!("read {}: {e}", dir.display()))?;
        let path = entry.path();
        if path.extension().and_then(|x| x.to_str()) == Some("json") {
            out.push(path);
        }
    }
    out.sort();
    Ok(out)
}

fn read_json<T: for<'de> Deserialize<'de>>(path: &Path) -> Result<T, String> {
    let bytes = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    serde_json::from_slice(&bytes).map_err(|e| format!("parse {}: {e}", path.display()))
}

fn write_json_atomic<T: Serialize>(path: &Path, value: &T) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("create {}: {e}", parent.display()))?;
    }
    let bytes = serde_json::to_vec_pretty(value).map_err(|e| e.to_string())?;
    let tmp = path.with_extension(format!("tmp-{}-{}", std::process::id(), now_ms()));
    {
        let mut file = File::create(&tmp).map_err(|e| format!("write {}: {e}", tmp.display()))?;
        file.write_all(&bytes)
            .map_err(|e| format!("write {}: {e}", tmp.display()))?;
    }
    fs::rename(&tmp, path).map_err(|e| format!("rename {}: {e}", path.display()))?;
    Ok(())
}

/// One finding from `audit`. The path is the file that carried it.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AuditAnomaly {
    pub kind: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    pub detail: String,
}

/// Result of auditing a fleet directory. `json` is the machine report.
#[derive(Clone, Debug)]
pub struct AuditReport {
    pub ok: bool,
    pub capacity: u32,
    pub now_ms: u64,
    pub anomalies: Vec<AuditAnomaly>,
    pub reaped: Vec<String>,
    pub json: Json,
}

struct Scan {
    leases: Vec<(PathBuf, Result<Lease, String>)>,
    admissions: Vec<(PathBuf, Result<Admission, String>)>,
    waiters: Vec<(PathBuf, Result<Waiter, String>)>,
}

fn scan_dir(dir: &Path) -> Result<Scan, String> {
    Ok(Scan {
        leases: read_typed::<Lease>(&dir.join("leases"))?,
        admissions: read_typed::<Admission>(&dir.join("admissions"))?,
        waiters: read_typed::<Waiter>(&dir.join("waiters"))?,
    })
}

fn read_typed<T: DeserializeOwned>(
    dir: &Path,
) -> Result<Vec<(PathBuf, Result<T, String>)>, String> {
    let mut out = Vec::new();
    for path in json_files(dir)? {
        let parsed = read_json::<T>(&path);
        out.push((path, parsed));
    }
    Ok(out)
}

#[derive(Default)]
struct TargetView {
    leases: Vec<Lease>,
    admissions: Vec<Admission>,
    waiters: Vec<Waiter>,
}

#[derive(Default)]
struct TargetCheck {
    shared_contexts: u32,
    cpu_slots: u32,
    exclusive: Vec<String>,
    admissions: u32,
}

/// Per-target capacity declarations. Host (`host:<name>`) and GPU targets can
/// have different pools; the default applies where no override is given.
#[derive(Clone, Debug, Serialize)]
pub struct Capacities {
    pub default: u32,
    pub per_target: BTreeMap<String, u32>,
}

impl Capacities {
    pub fn uniform(capacity: u32) -> Self {
        Self {
            default: capacity.max(1),
            per_target: BTreeMap::new(),
        }
    }

    pub fn with_target(mut self, target: impl Into<String>, capacity: u32) -> Self {
        self.per_target.insert(target.into(), capacity.max(1));
        self
    }

    pub fn for_target(&self, target: &str) -> u32 {
        self.per_target
            .get(target)
            .copied()
            .unwrap_or(self.default)
            .max(1)
    }
}

/// Read-only snapshot of a fleet directory. Expired artifacts are counted but
/// not shown as live; malformed files are reported, never removed.
pub fn status_json(dir: &Path, capacity: u32) -> Result<Json, String> {
    status_json_with(dir, &Capacities::uniform(capacity))
}

pub fn status_json_with(dir: &Path, capacities: &Capacities) -> Result<Json, String> {
    let capacity = capacities.default.max(1);
    let now = now_ms();
    let scan = scan_dir(dir)?;
    let mut errors = Vec::new();
    let mut leases_n = 0u64;
    let mut admissions_n = 0u64;
    let mut waiters_n = 0u64;
    let mut expired_n = 0u64;
    let mut invalid_n = 0u64;
    let mut by_target: BTreeMap<String, TargetView> = BTreeMap::new();

    for (path, parsed) in &scan.leases {
        match parsed {
            Ok(lease) => {
                if lease.expires_ms <= now {
                    expired_n += 1;
                    continue;
                }
                leases_n += 1;
                by_target
                    .entry(lease.target.clone())
                    .or_default()
                    .leases
                    .push(lease.clone());
            }
            Err(e) => {
                invalid_n += 1;
                errors.push(json!({
                    "kind": "invalid-json",
                    "path": path.display().to_string(),
                    "detail": e,
                }));
            }
        }
    }
    for (path, parsed) in &scan.admissions {
        match parsed {
            Ok(admission) => {
                if admission.expires_ms <= now {
                    expired_n += 1;
                    continue;
                }
                admissions_n += 1;
                by_target
                    .entry(admission.target.clone())
                    .or_default()
                    .admissions
                    .push(admission.clone());
            }
            Err(e) => {
                invalid_n += 1;
                errors.push(json!({
                    "kind": "invalid-json",
                    "path": path.display().to_string(),
                    "detail": e,
                }));
            }
        }
    }
    for (path, parsed) in &scan.waiters {
        match parsed {
            Ok(waiter) => {
                if waiter.expires_ms <= now {
                    expired_n += 1;
                    continue;
                }
                waiters_n += 1;
                by_target
                    .entry(waiter.target.clone())
                    .or_default()
                    .waiters
                    .push(waiter.clone());
            }
            Err(e) => {
                invalid_n += 1;
                errors.push(json!({
                    "kind": "invalid-json",
                    "path": path.display().to_string(),
                    "detail": e,
                }));
            }
        }
    }

    let mut targets = Vec::new();
    for (target, view) in by_target {
        let target_capacity = capacities.for_target(&target);
        let host = is_host_target(&target);
        let exclusive = view
            .leases
            .iter()
            .filter(|lease| lease.reservation == Reservation::Exclusive)
            .count();
        let shared_contexts = view
            .leases
            .iter()
            .filter(|lease| lease.reservation == Reservation::Shared && !host)
            .fold(0u32, |sum, lease| sum.saturating_add(lease.gpu_contexts));
        let shared_cpu_slots = view
            .leases
            .iter()
            .filter(|lease| lease.reservation == Reservation::Shared && host)
            .fold(0u32, |sum, lease| sum.saturating_add(lease.cpu_slots));
        let admissions = view.admissions.len() as u32;
        let waiters = view.waiters.len();
        let reserved_contexts = if exclusive > 0 {
            target_capacity
        } else if host {
            shared_cpu_slots
        } else {
            shared_contexts
        };
        let available = if exclusive > 0 {
            0
        } else {
            target_capacity.saturating_sub(reserved_contexts.saturating_add(admissions))
        };
        let verdict = if exclusive > 0 {
            "reserved"
        } else if available == 0 {
            "saturated"
        } else if reserved_contexts == 0 && admissions == 0 {
            if waiters > 0 {
                "waiting"
            } else {
                "free"
            }
        } else {
            "partial"
        };
        targets.push(json!({
            "target": target,
            "kind": if host { "host" } else { "gpu" },
            "capacity": target_capacity,
            "reserved_slots": reserved_contexts,
            "reserved_contexts": reserved_contexts,
            "shared_contexts": shared_contexts,
            "cpu_slots": shared_cpu_slots,
            "exclusive": exclusive,
            "available": available,
            "verdict": verdict,
            "leases": view.leases,
            "admissions": view.admissions,
            "waiters": view.waiters,
        }));
    }

    let verdict = if errors.is_empty() {
        "clean"
    } else {
        "warning"
    };
    Ok(json!({
        "schema": "jotnar.fleet.status/1",
        "dir": dir.display().to_string(),
        "now_ms": now,
        "capacity": capacity,
        "verdict": verdict,
        "totals": {
            "leases": leases_n,
            "admissions": admissions_n,
            "waiters": waiters_n,
            "expired": expired_n,
            "invalid": invalid_n,
        },
        "targets": targets,
        "errors": errors,
    }))
}

/// Check a fleet directory for schema, time, id, and capacity anomalies.
/// With `reap`, expired artifacts are removed first; malformed or duplicate
/// artifacts are always reported and never deleted.
pub fn audit(dir: &Path, capacity: u32, reap: bool) -> Result<AuditReport, String> {
    audit_with(dir, &Capacities::uniform(capacity), reap)
}

pub fn audit_with(dir: &Path, capacities: &Capacities, reap: bool) -> Result<AuditReport, String> {
    let capacity = capacities.default.max(1);
    let mut reaped = Vec::new();
    if reap {
        let now = now_ms();
        for (path, parsed) in read_typed::<Lease>(&dir.join("leases"))? {
            if parsed.map(|lease| lease.expires_ms <= now).unwrap_or(false) {
                if fs::remove_file(&path).is_ok() {
                    reaped.push(path.display().to_string());
                }
            }
        }
        for (path, parsed) in read_typed::<Admission>(&dir.join("admissions"))? {
            if parsed
                .map(|admission| admission.expires_ms <= now)
                .unwrap_or(false)
            {
                if fs::remove_file(&path).is_ok() {
                    reaped.push(path.display().to_string());
                }
            }
        }
        for (path, parsed) in read_typed::<Waiter>(&dir.join("waiters"))? {
            if parsed
                .map(|waiter| waiter.expires_ms <= now)
                .unwrap_or(false)
            {
                if fs::remove_file(&path).is_ok() {
                    reaped.push(path.display().to_string());
                }
            }
        }
    }

    let now = now_ms();
    let scan = scan_dir(dir)?;
    let mut anomalies = Vec::new();
    let mut ids: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut by_target: BTreeMap<String, TargetCheck> = BTreeMap::new();
    let mut leases_n = 0u64;
    let mut admissions_n = 0u64;
    let mut waiters_n = 0u64;

    for (path, parsed) in &scan.leases {
        match parsed {
            Ok(lease) => {
                leases_n += 1;
                record_id(&mut ids, &lease.id, path);
                audit_schema(
                    &mut anomalies,
                    path,
                    Some(&lease.id),
                    &lease.schema,
                    &[LEASE_SCHEMA, LEASE_SCHEMA_V1],
                );
                audit_stem(&mut anomalies, path, &lease.id);
                if lease.owner.trim().is_empty() {
                    audit_note(
                        &mut anomalies,
                        "owner-empty",
                        path,
                        Some(&lease.id),
                        "lease owner is empty",
                    );
                }
                if lease.created_ms > lease.renewed_ms {
                    audit_note(
                        &mut anomalies,
                        "bad-time",
                        path,
                        Some(&lease.id),
                        "lease created_ms is newer than renewed_ms",
                    );
                }
                if lease.expires_ms <= lease.renewed_ms {
                    audit_note(
                        &mut anomalies,
                        "bad-time",
                        path,
                        Some(&lease.id),
                        "lease expires_ms is not newer than renewed_ms",
                    );
                }
                if lease.expires_ms <= now {
                    audit_note(
                        &mut anomalies,
                        "expired-lease",
                        path,
                        Some(&lease.id),
                        "lease is expired and was not reaped",
                    );
                } else {
                    let entry = by_target.entry(lease.target.clone()).or_default();
                    if lease.reservation == Reservation::Exclusive {
                        entry.exclusive.push(lease.id.clone());
                    } else if is_host_target(&lease.target) {
                        entry.cpu_slots = entry.cpu_slots.saturating_add(lease.cpu_slots);
                    } else {
                        entry.shared_contexts =
                            entry.shared_contexts.saturating_add(lease.gpu_contexts);
                    }
                }
            }
            Err(e) => {
                audit_note(&mut anomalies, "invalid-json", path, None, e);
            }
        }
    }
    for (path, parsed) in &scan.admissions {
        match parsed {
            Ok(admission) => {
                admissions_n += 1;
                record_id(&mut ids, &admission.id, path);
                audit_schema(
                    &mut anomalies,
                    path,
                    Some(&admission.id),
                    &admission.schema,
                    &[ADMISSION_SCHEMA],
                );
                audit_stem(&mut anomalies, path, &admission.id);
                if admission.owner.trim().is_empty() {
                    audit_note(
                        &mut anomalies,
                        "owner-empty",
                        path,
                        Some(&admission.id),
                        "admission owner is empty",
                    );
                }
                if admission.granted_ms >= admission.expires_ms {
                    audit_note(
                        &mut anomalies,
                        "bad-time",
                        path,
                        Some(&admission.id),
                        "admission expires_ms is not newer than granted_ms",
                    );
                }
                if admission.expires_ms <= now {
                    audit_note(
                        &mut anomalies,
                        "expired-admission",
                        path,
                        Some(&admission.id),
                        "admission is expired and was not reaped",
                    );
                } else {
                    let entry = by_target.entry(admission.target.clone()).or_default();
                    entry.admissions = entry.admissions.saturating_add(1);
                }
            }
            Err(e) => {
                audit_note(&mut anomalies, "invalid-json", path, None, e);
            }
        }
    }
    for (path, parsed) in &scan.waiters {
        match parsed {
            Ok(waiter) => {
                waiters_n += 1;
                record_id(&mut ids, &waiter.id, path);
                audit_schema(
                    &mut anomalies,
                    path,
                    Some(&waiter.id),
                    &waiter.schema,
                    &[WAITER_SCHEMA],
                );
                audit_stem(&mut anomalies, path, &waiter.id);
                if waiter.owner.trim().is_empty() {
                    audit_note(
                        &mut anomalies,
                        "owner-empty",
                        path,
                        Some(&waiter.id),
                        "waiter owner is empty",
                    );
                }
                if waiter.requested_ms > waiter.seen_ms || waiter.seen_ms >= waiter.expires_ms {
                    audit_note(
                        &mut anomalies,
                        "bad-time",
                        path,
                        Some(&waiter.id),
                        "waiter timestamps are not ordered",
                    );
                }
                if waiter.expires_ms <= now {
                    audit_note(
                        &mut anomalies,
                        "expired-waiter",
                        path,
                        Some(&waiter.id),
                        "waiter is expired and was not reaped",
                    );
                }
            }
            Err(e) => {
                audit_note(&mut anomalies, "invalid-json", path, None, e);
            }
        }
    }

    for (id, paths) in &ids {
        if paths.len() > 1 {
            anomalies.push(AuditAnomaly {
                kind: "duplicate-id".to_string(),
                path: Some(paths.join(",")),
                id: Some(id.clone()),
                detail: format!("id {id:?} appears in {} files", paths.len()),
            });
        }
    }
    for (target, check) in &by_target {
        if check.exclusive.len() > 1 {
            anomalies.push(AuditAnomaly {
                kind: "exclusive-conflict".to_string(),
                path: None,
                id: None,
                detail: format!(
                    "target {target} has {} exclusive leases: {:?}",
                    check.exclusive.len(),
                    check.exclusive
                ),
            });
        }
        if !check.exclusive.is_empty() && check.shared_contexts > 0 {
            anomalies.push(AuditAnomaly {
                kind: "exclusive-conflict".to_string(),
                path: None,
                id: None,
                detail: format!(
                    "target {target} has an exclusive lease and {} shared context(s)",
                    check.shared_contexts
                ),
            });
        }
        if !check.exclusive.is_empty() && check.admissions > 0 {
            anomalies.push(AuditAnomaly {
                kind: "exclusive-conflict".to_string(),
                path: None,
                id: None,
                detail: format!(
                    "target {target} has an exclusive lease and {} in-flight admission(s)",
                    check.admissions
                ),
            });
        }
        let target_capacity = capacities.for_target(target);
        let reserved = check.shared_contexts.saturating_add(check.cpu_slots);
        if reserved.saturating_add(check.admissions) > target_capacity {
            anomalies.push(AuditAnomaly {
                kind: "capacity-overflow".to_string(),
                path: None,
                id: None,
                detail: format!(
                    "target {target} has {} shared context(s), {} cpu slot(s), and {} admission(s), capacity {target_capacity}",
                    check.shared_contexts, check.cpu_slots, check.admissions
                ),
            });
        }
    }

    anomalies.sort_by(|a, b| {
        (
            a.kind.as_str(),
            a.path.as_deref().unwrap_or(""),
            a.detail.as_str(),
        )
            .cmp(&(
                b.kind.as_str(),
                b.path.as_deref().unwrap_or(""),
                b.detail.as_str(),
            ))
    });
    let ok = anomalies.is_empty();
    let json = json!({
        "schema": "jotnar.fleet.audit/1",
        "ok": ok,
        "dir": dir.display().to_string(),
        "capacity": capacity,
        "capacities": capacities,
        "now_ms": now,
        "reaped": reaped,
        "totals": {
            "leases": leases_n,
            "admissions": admissions_n,
            "waiters": waiters_n,
        },
        "anomalies": anomalies,
    });
    Ok(AuditReport {
        ok,
        capacity,
        now_ms: now,
        anomalies,
        reaped,
        json,
    })
}

fn record_id(ids: &mut BTreeMap<String, Vec<String>>, id: &str, path: &Path) {
    ids.entry(id.to_string())
        .or_default()
        .push(path.display().to_string());
}

fn audit_schema(
    anomalies: &mut Vec<AuditAnomaly>,
    path: &Path,
    id: Option<&str>,
    got: &str,
    want: &[&str],
) {
    if !want.contains(&got) {
        audit_note(
            anomalies,
            "schema",
            path,
            id,
            format!("schema is {got:?}, expected one of {want:?}"),
        );
    }
}

fn audit_stem(anomalies: &mut Vec<AuditAnomaly>, path: &Path, id: &str) {
    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("");
    if stem != id {
        audit_note(
            anomalies,
            "id-mismatch",
            path,
            Some(id),
            format!("file stem {stem:?} does not match id {id:?}"),
        );
    }
}

fn audit_note(
    anomalies: &mut Vec<AuditAnomaly>,
    kind: &str,
    path: &Path,
    id: Option<&str>,
    detail: impl Into<String>,
) {
    anomalies.push(AuditAnomaly {
        kind: kind.to_string(),
        path: Some(path.display().to_string()),
        id: id.map(str::to_string),
        detail: detail.into(),
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_fleet(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "jotnar-fleet-test-{name}-{}-{}",
            std::process::id(),
            now_ms()
        ));
        let _ = fs::remove_dir_all(&dir);
        dir
    }

    #[test]
    fn lease_registration_and_expiry() {
        let dir = temp_fleet("lease");
        let fleet = Fleet::new(&dir, "test:1", 2, 500, 5_000);
        let mut guard = fleet
            .register_lease(
                LeaseSpec::shared(JobClass::Interactive, "cuda", 1, 5_000).with_note("unit"),
            )
            .unwrap();
        let path = lease_path(&dir, &guard.lease().id);
        assert!(path.is_file());
        guard.renew(5_000).unwrap();
        assert!(read_json::<Lease>(&path).unwrap().renewed_ms >= guard.lease().created_ms);
        guard.revoke();
        assert!(!path.is_file());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn interactive_lease_reserves_batch_capacity() {
        let dir = temp_fleet("reserve");
        let fleet = Fleet::new(&dir, "batch:1", 2, 100, 5_000);
        let _lease = fleet
            .register_lease(LeaseSpec::shared(JobClass::Interactive, "cuda", 1, 30_000))
            .unwrap();
        // One batch slot remains. The first admission is immediate.
        let first = fleet.acquire_batch("cuda", "gpu-a-00").unwrap();
        let record = first.record().clone();
        assert_eq!(record.decision, "admitted");
        assert_eq!(record.interactive_slots, 1);
        assert_eq!(record.capacity, 2);
        assert_eq!(record.interactive_leases.len(), 1);
        drop(first);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_reserved_target_rejects_after_the_wait_budget() {
        let dir = temp_fleet("reject");
        let fleet = Fleet::new(&dir, "batch:2", 1, 120, 5_000);
        let _lease = fleet
            .register_lease(LeaseSpec::shared(JobClass::Interactive, "cuda", 1, 30_000))
            .unwrap();
        match fleet.acquire_batch("cuda", "gpu-a-00") {
            Err(AdmissionError::Rejected(record)) => {
                assert_eq!(record.decision, "rejected");
                assert_eq!(record.interactive_slots, 1);
                assert!(record.reason.contains("reserved"));
            }
            other => panic!("expected rejection, got {other:?}"),
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn waiters_are_granted_in_request_order() {
        let dir = temp_fleet("fifo");
        let a = Fleet::new(&dir, "batch:first", 1, 2_000, 5_000);
        let b = Fleet::new(&dir, "batch:second", 1, 2_000, 5_000);
        let held = a.acquire_batch("hip", "first-stage").unwrap();
        let waiter = std::thread::spawn(move || {
            let guard = b.acquire_batch("hip", "second-stage").unwrap();
            guard.record().waited_ms
        });
        // Let the second controller queue behind the held admission.
        thread::sleep(Duration::from_millis(80));
        drop(held);
        let waited = waiter.join().unwrap();
        assert!(
            waited >= 50,
            "second waiter should have waited, got {waited}"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn expired_admissions_do_not_block_forever() {
        let dir = temp_fleet("expire");
        let fleet = Fleet::new(&dir, "batch:3", 1, 2_000, 5_000);
        fleet.ensure_dirs().unwrap();
        let stale = Admission {
            schema: ADMISSION_SCHEMA.to_string(),
            id: "stale".to_string(),
            owner: "dead".to_string(),
            class: "batch".to_string(),
            target: "cuda".to_string(),
            stage: "old".to_string(),
            granted_ms: now_ms().saturating_sub(10_000),
            expires_ms: now_ms().saturating_sub(5_000),
        };
        write_json_atomic(&admission_path(&dir, "stale"), &stale).unwrap();
        let guard = fleet.acquire_batch("cuda", "new").unwrap();
        assert_eq!(guard.record().decision, "admitted");
        assert!(!admission_path(&dir, "stale").is_file());
        let _ = fs::remove_dir_all(&dir);
    }

    fn test_lease(id: &str, owner: &str, target: &str, contexts: u32, expires_ms: u64) -> Lease {
        let now = now_ms();
        Lease {
            schema: LEASE_SCHEMA.to_string(),
            id: id.to_string(),
            owner: owner.to_string(),
            reservation: Reservation::Shared,
            job_class: JobClass::Interactive,
            target: target.to_string(),
            gpu_contexts: contexts,
            cpu_slots: 0,
            deadline_ms: None,
            affinity: Affinity::default(),
            created_ms: now.saturating_sub(1_000),
            renewed_ms: now,
            expires_ms,
            pid: None,
            note: None,
        }
    }

    #[test]
    fn status_reports_live_lease_and_batch_admission() {
        let dir = temp_fleet("status");
        let fleet = Fleet::new(&dir, "status:1", 2, 500, 5_000);
        let _lease = fleet
            .register_lease(LeaseSpec::shared(JobClass::Interactive, "cuda", 1, 30_000))
            .unwrap();
        let admission = fleet.acquire_batch("cuda", "stage-0").unwrap();
        let value = status_json(&dir, 2).unwrap();
        let cuda = value["targets"]
            .as_array()
            .unwrap()
            .iter()
            .find(|t| t["target"] == "cuda")
            .unwrap();
        assert_eq!(cuda["reserved_slots"], 1);
        assert_eq!(cuda["admissions"].as_array().unwrap().len(), 1);
        assert_eq!(cuda["available"], 0);
        assert_eq!(cuda["verdict"], "saturated");
        assert_eq!(value["verdict"], "clean");
        drop(admission);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn audit_clean_directory_is_ok() {
        let dir = temp_fleet("audit-clean");
        let fleet = Fleet::new(&dir, "audit:1", 2, 500, 5_000);
        let _lease = fleet
            .register_lease(LeaseSpec::shared(JobClass::Interactive, "cuda", 1, 30_000))
            .unwrap();
        let _admission = fleet.acquire_batch("cuda", "stage-0").unwrap();
        let report = audit(&dir, 2, false).unwrap();
        assert!(report.ok, "unexpected anomalies: {:?}", report.anomalies);
        assert_eq!(report.capacity, 2);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn audit_flags_expired_and_malformed() {
        let dir = temp_fleet("audit-bad");
        Fleet::new(&dir, "audit:2", 1, 10, 100)
            .ensure_dirs()
            .unwrap();
        let expired = test_lease("expired", "dead", "cuda", 1, now_ms().saturating_sub(10));
        write_json_atomic(&lease_path(&dir, "expired"), &expired).unwrap();
        fs::write(dir.join("leases").join("bad.json"), b"{not json").unwrap();
        let report = audit(&dir, 1, false).unwrap();
        assert!(!report.ok);
        assert!(report.anomalies.iter().any(|a| a.kind == "expired-lease"));
        assert!(report.anomalies.iter().any(|a| a.kind == "invalid-json"));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn audit_flags_duplicate_id_and_capacity_overflow() {
        let dir = temp_fleet("audit-dup");
        Fleet::new(&dir, "audit:3", 1, 10, 100)
            .ensure_dirs()
            .unwrap();
        let now = now_ms();
        let live = test_lease("dup", "a", "cuda", 1, now.saturating_add(30_000));
        // Two files, same id field, different stems.
        write_json_atomic(&dir.join("leases").join("first.json"), &live).unwrap();
        write_json_atomic(&dir.join("leases").join("second.json"), &live).unwrap();
        let other = test_lease("other", "b", "cuda", 1, now.saturating_add(30_000));
        write_json_atomic(&lease_path(&dir, "other"), &other).unwrap();
        let report = audit(&dir, 1, false).unwrap();
        assert!(!report.ok);
        assert!(report.anomalies.iter().any(|a| a.kind == "duplicate-id"));
        assert!(report
            .anomalies
            .iter()
            .any(|a| a.kind == "capacity-overflow"));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn reap_removes_only_expired_files() {
        let dir = temp_fleet("audit-reap");
        Fleet::new(&dir, "audit:4", 1, 10, 100)
            .ensure_dirs()
            .unwrap();
        let now = now_ms();
        let expired = test_lease("expired", "dead", "cuda", 1, now.saturating_sub(10));
        let live = test_lease("live", "alive", "cuda", 1, now.saturating_add(30_000));
        write_json_atomic(&lease_path(&dir, "expired"), &expired).unwrap();
        write_json_atomic(&lease_path(&dir, "live"), &live).unwrap();
        fs::write(dir.join("leases").join("bad.json"), b"{not json").unwrap();
        let report = audit(&dir, 1, true).unwrap();
        assert!(!report.ok, "malformed file must still be reported");
        assert_eq!(report.reaped.len(), 1);
        assert!(!lease_path(&dir, "expired").is_file());
        assert!(lease_path(&dir, "live").is_file());
        assert!(dir.join("leases").join("bad.json").is_file());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn lease_v1_reads_with_shared_defaults() {
        let dir = temp_fleet("lease-v1");
        fs::create_dir_all(dir.join("leases")).unwrap();
        let value = json!({
            "schema": "jotnar.lease/1",
            "id": "legacy",
            "owner": "legacy:1",
            "class": "interactive",
            "target": "cuda",
            "slots": 1,
            "created_ms": 1,
            "renewed_ms": 2,
            "expires_ms": now_ms() + 30_000,
            "pid": 1,
        });
        let path = lease_path(&dir, "legacy");
        fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
        let lease = read_json::<Lease>(&path).unwrap();
        assert_eq!(lease.reservation, Reservation::Shared);
        assert_eq!(lease.job_class, JobClass::Interactive);
        assert_eq!(lease.gpu_contexts, 1);
        assert_eq!(lease.cpu_slots, 0);
        assert!(lease.deadline_ms.is_none());
        let report = audit(&dir, 1, false).unwrap();
        assert!(
            report.ok,
            "v1 lease must remain readable: {:?}",
            report.anomalies
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn second_exclusive_lease_is_rejected() {
        let dir = temp_fleet("exclusive");
        let first = Fleet::new(&dir, "model:1", 2, 100, 5_000);
        let second = Fleet::new(&dir, "other:2", 2, 100, 5_000);
        let _held = first
            .register_lease(LeaseSpec::exclusive(JobClass::Serving, "hip", 1, 30_000))
            .unwrap();
        let error = second
            .register_lease(LeaseSpec::exclusive(JobClass::Batch, "hip", 1, 30_000))
            .unwrap_err();
        assert!(error.contains("already reserved"), "{error}");
        let shared_error = second
            .register_lease(LeaseSpec::shared(JobClass::Batch, "hip", 1, 30_000))
            .unwrap_err();
        assert!(
            shared_error.contains("exclusively reserved"),
            "{shared_error}"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn exclusive_lease_defers_batch_admission() {
        let dir = temp_fleet("exclusive-admit");
        let exclusive = Fleet::new(&dir, "model:1", 2, 100, 5_000);
        let batch = Fleet::new(&dir, "batch:2", 2, 120, 5_000);
        let _held = exclusive
            .register_lease(LeaseSpec::exclusive(JobClass::Serving, "hip", 1, 30_000))
            .unwrap();
        match batch.acquire_batch("hip", "stage") {
            Err(AdmissionError::Rejected(record)) => {
                assert_eq!(record.decision, "rejected");
                assert!(record.exclusive);
                assert!(
                    record.reason.contains("exclusively reserved"),
                    "{}",
                    record.reason
                );
                assert_eq!(record.exclusive_leases.len(), 1);
            }
            other => panic!("expected rejection behind exclusive, got {other:?}"),
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn host_lease_uses_cpu_slot_capacity() {
        let dir = temp_fleet("host");
        let host = controller_hostname();
        let target = format!("host:{host}");
        let a = Fleet::new(&dir, "a", 1, 100, 5_000).with_target_capacity(&target, 2);
        let b = Fleet::new(&dir, "b", 1, 100, 5_000).with_target_capacity(&target, 2);
        let c = Fleet::new(&dir, "c", 1, 100, 5_000).with_target_capacity(&target, 2);
        let held_a = a
            .register_lease(LeaseSpec::host(JobClass::Interactive, &host, 1, 30_000))
            .unwrap();
        let _held_b = b
            .register_lease(LeaseSpec::host(JobClass::Serving, &host, 1, 30_000))
            .unwrap();
        let error = c
            .register_lease(LeaseSpec::host(JobClass::Batch, &host, 1, 30_000))
            .unwrap_err();
        assert!(error.contains("cpu slot"), "{error}");
        assert_eq!(held_a.lease().target, target);
        assert_eq!(held_a.lease().gpu_contexts, 0);
        assert_eq!(held_a.lease().cpu_slots, 1);

        let capacities = Capacities::uniform(1).with_target(&target, 2);
        let status = status_json_with(&dir, &capacities).unwrap();
        let view = status["targets"]
            .as_array()
            .unwrap()
            .iter()
            .find(|entry| entry["target"].as_str() == Some(target.as_str()))
            .unwrap();
        assert_eq!(view["kind"], "host");
        assert_eq!(view["cpu_slots"], 2);
        assert_eq!(view["capacity"], 2);
        assert_eq!(view["verdict"], "saturated");
        let report = audit_with(&dir, &capacities, false).unwrap();
        assert!(report.ok, "{:?}", report.anomalies);

        // The default capacity is the controller's declaration; with no host
        // override the two 1-slot leases overflow a capacity-1 pool.
        let report = audit(&dir, 1, false).unwrap();
        assert!(!report.ok);
        assert!(report
            .anomalies
            .iter()
            .any(|anomaly| anomaly.kind == "capacity-overflow"));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn audit_flags_two_exclusive_leases() {
        let dir = temp_fleet("audit-exclusive");
        Fleet::new(&dir, "audit:5", 1, 10, 100)
            .ensure_dirs()
            .unwrap();
        let now = now_ms();
        let mut one = test_lease("one", "a", "cuda", 1, now + 30_000);
        one.reservation = Reservation::Exclusive;
        let mut two = test_lease("two", "b", "cuda", 1, now + 30_000);
        two.reservation = Reservation::Exclusive;
        write_json_atomic(&lease_path(&dir, "one"), &one).unwrap();
        write_json_atomic(&lease_path(&dir, "two"), &two).unwrap();
        let report = audit(&dir, 1, false).unwrap();
        assert!(!report.ok);
        assert!(report
            .anomalies
            .iter()
            .any(|a| a.kind == "exclusive-conflict"));
        let _ = fs::remove_dir_all(&dir);
    }
}
