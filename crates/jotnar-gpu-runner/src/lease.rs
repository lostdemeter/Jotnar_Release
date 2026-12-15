//! Node-owned lease table.
//!
//! The GPU runner is the capacity authority for its own node: a controller asks
//! the node for a specific amount of capacity, the node grants or refuses, and
//! the reservation is released explicitly or by expiry. This module owns the
//! table, the accounting, and the small atomic state file. It is deliberately
//! not a scheduler: placement, owners, and any fleet policy live above the
//! node.

use std::collections::BTreeMap;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{json, Value as Json};

pub const CAPACITY_SCHEMA: &str = "jotnar.capacity/1";
pub const LEASE_SCHEMA: &str = "jotnar.node.lease/1";
pub const LEASE_STATE_SCHEMA: &str = "jotnar.node.leases/1";

/// Lifetime used when a request does not name one.
pub const DEFAULT_LIFETIME_MS: u64 = 120_000;
/// Node-side ceiling; longer requests are clamped, not refused.
pub const DEFAULT_MAX_LIFETIME_MS: u64 = 600_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Capacity {
    pub gpu_contexts: u64,
    pub cpu_slots: u64,
    pub max_lifetime_ms: u64,
    /// Weight-arena budget in bytes that a lease may declare (0 = undeclared).
    pub arena_bytes: u64,
}

impl Capacity {
    pub fn new(gpu_contexts: u64, cpu_slots: u64, max_lifetime_ms: u64) -> Self {
        Self {
            gpu_contexts: gpu_contexts.max(1),
            cpu_slots,
            max_lifetime_ms: max_lifetime_ms.max(1),
            arena_bytes: 0,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Lease {
    pub id: String,
    pub owner: String,
    pub target: String,
    pub reservation: Reservation,
    pub gpu_contexts: u64,
    pub cpu_slots: u64,
    pub arena_bytes: u64,
    pub deadline_ms: Option<u64>,
    pub granted_ms: u64,
    pub renewed_ms: u64,
    pub expires_ms: u64,
}

impl Lease {
    pub fn to_json(&self) -> Json {
        json!({
            "schema": LEASE_SCHEMA,
            "lease_id": self.id,
            "owner": self.owner,
            "target": self.target,
            "reservation": self.reservation.as_str(),
            "gpu_contexts": self.gpu_contexts,
            "cpu_slots": self.cpu_slots,
            "arena_bytes": self.arena_bytes,
            "deadline_ms": self.deadline_ms,
            "granted_ms": self.granted_ms,
            "renewed_ms": self.renewed_ms,
            "expires_ms": self.expires_ms,
        })
    }

    fn from_json(value: &Json) -> Option<Self> {
        Some(Self {
            id: value.get("lease_id")?.as_str()?.to_string(),
            owner: value.get("owner")?.as_str()?.to_string(),
            target: value.get("target")?.as_str()?.to_string(),
            reservation: Reservation::parse(value.get("reservation")?.as_str()?)?,
            gpu_contexts: value
                .get("gpu_contexts")
                .and_then(Json::as_u64)
                .unwrap_or(0),
            cpu_slots: value.get("cpu_slots").and_then(Json::as_u64).unwrap_or(0),
            arena_bytes: value.get("arena_bytes").and_then(Json::as_u64).unwrap_or(0),
            deadline_ms: value.get("deadline_ms").and_then(Json::as_u64),
            granted_ms: value.get("granted_ms").and_then(Json::as_u64).unwrap_or(0),
            renewed_ms: value.get("renewed_ms").and_then(Json::as_u64).unwrap_or(0),
            expires_ms: value.get("expires_ms").and_then(Json::as_u64).unwrap_or(0),
        })
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct LeaseRequest {
    pub owner: String,
    pub target: Option<String>,
    pub reservation: Reservation,
    pub gpu_contexts: Option<u64>,
    pub cpu_slots: Option<u64>,
    pub arena_bytes: Option<u64>,
    pub deadline_ms: Option<u64>,
    pub lifetime_ms: Option<u64>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum LeaseError {
    BadRequest(String),
    TargetMismatch {
        requested: String,
        node: String,
    },
    Capacity {
        requested_gpu: u64,
        requested_cpu: u64,
        available_gpu: u64,
        available_cpu: u64,
        holder: Option<Lease>,
    },
    ExclusiveConflict {
        holder: Lease,
    },
    UnknownLease(String),
    ExpiredLease(String),
    OwnerMismatch {
        lease_id: String,
        expected: String,
        got: String,
    },
    State(String),
}

impl LeaseError {
    pub fn code(&self) -> &'static str {
        match self {
            Self::BadRequest(_) => "bad-request",
            Self::TargetMismatch { .. } => "target-mismatch",
            Self::Capacity { .. } => "capacity",
            Self::ExclusiveConflict { .. } => "exclusive-conflict",
            Self::UnknownLease(_) => "unknown-lease",
            Self::ExpiredLease(_) => "expired-lease",
            Self::OwnerMismatch { .. } => "owner-mismatch",
            Self::State(_) => "lease-state",
        }
    }

    pub fn message(&self) -> String {
        match self {
            Self::BadRequest(m) => m.clone(),
            Self::TargetMismatch { requested, node } => {
                format!("lease target {requested:?} does not match node target {node:?}")
            }
            Self::Capacity {
                requested_gpu,
                requested_cpu,
                available_gpu,
                available_cpu,
                holder,
            } => {
                let held = match holder {
                    Some(h) => format!(
                        "; holder {} (lease {}, {} reservation)",
                        h.owner,
                        h.id,
                        h.reservation.as_str()
                    ),
                    None => String::new(),
                };
                format!(
                    "capacity: requested gpu_contexts {requested_gpu}, cpu_slots {requested_cpu}; \
                     available gpu_contexts {available_gpu}, cpu_slots {available_cpu}{held}"
                )
            }
            Self::ExclusiveConflict { holder } => format!(
                "target is already reserved by {} (lease {}, expires {} ms)",
                holder.owner, holder.id, holder.expires_ms
            ),
            Self::UnknownLease(id) => format!("unknown lease {id:?}"),
            Self::ExpiredLease(id) => format!("lease {id:?} has expired"),
            Self::OwnerMismatch {
                lease_id,
                expected,
                got,
            } => format!("lease {lease_id:?} belongs to {expected:?}, not {got:?}"),
            Self::State(m) => format!("lease state: {m}"),
        }
    }

    pub fn holder(&self) -> Option<Json> {
        match self {
            Self::Capacity {
                holder: Some(holder),
                ..
            }
            | Self::ExclusiveConflict { holder } => Some(holder.to_json()),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Accounting {
    pub count: usize,
    pub exclusive: usize,
    pub shared: usize,
    pub shared_contexts: u64,
    pub reserved_contexts: u64,
    pub available_contexts: u64,
    pub reserved_cpu_slots: u64,
    pub available_cpu_slots: u64,
}

pub struct LeaseTable {
    target: String,
    capacity: Capacity,
    path: Option<PathBuf>,
    leases: BTreeMap<String, Lease>,
}

impl LeaseTable {
    pub fn new(target: String, capacity: Capacity, path: Option<PathBuf>) -> Self {
        let mut table = Self {
            target,
            capacity,
            path,
            leases: BTreeMap::new(),
        };
        table.load();
        table
    }

    pub fn target(&self) -> &str {
        &self.target
    }

    pub fn capacity(&self) -> Capacity {
        self.capacity
    }

    pub fn path(&self) -> Option<&Path> {
        self.path.as_deref()
    }

    /// Reserve capacity. Exclusive is target-wide; shared consumes exactly the
    /// requested contexts/slots. No partial grant is ever returned.
    pub fn request(&mut self, req: LeaseRequest, now: u64) -> Result<Lease, LeaseError> {
        let owner = req.owner.trim();
        if owner.is_empty() {
            return Err(LeaseError::BadRequest(
                "lease-request needs a non-empty owner".to_string(),
            ));
        }
        if let Some(target) = &req.target {
            if target != &self.target {
                return Err(LeaseError::TargetMismatch {
                    requested: target.clone(),
                    node: self.target.clone(),
                });
            }
        }
        if let Some(a) = req.arena_bytes {
            if self.capacity.arena_bytes > 0 && a > self.capacity.arena_bytes {
                return Err(LeaseError::BadRequest(format!(
                    "arena_bytes {a} exceeds node capacity {}",
                    self.capacity.arena_bytes
                )));
            }
        }
        let lifetime = self.lifetime_ms(req.lifetime_ms)?;
        self.sweep(now);
        let live: Vec<Lease> = self.list(now);

        let (gpu, cpu) = match req.reservation {
            Reservation::Exclusive => {
                // Exclusive reserves the whole target so the accounting stays
                // honest; a request naming less is accepted but not partial.
                if let Some(gpu) = req.gpu_contexts {
                    if gpu == 0 || gpu > self.capacity.gpu_contexts {
                        return Err(LeaseError::BadRequest(format!(
                            "exclusive gpu_contexts must be 1..={}",
                            self.capacity.gpu_contexts
                        )));
                    }
                }
                if let Some(cpu) = req.cpu_slots {
                    if cpu > self.capacity.cpu_slots {
                        return Err(LeaseError::BadRequest(format!(
                            "exclusive cpu_slots must be 0..={}",
                            self.capacity.cpu_slots
                        )));
                    }
                }
                if let Some(holder) = live.first() {
                    return Err(LeaseError::ExclusiveConflict {
                        holder: holder.clone(),
                    });
                }
                (self.capacity.gpu_contexts, self.capacity.cpu_slots)
            }
            Reservation::Shared => {
                let gpu = req.gpu_contexts.unwrap_or(0);
                let cpu = req.cpu_slots.unwrap_or(0);
                if gpu == 0 && cpu == 0 {
                    return Err(LeaseError::BadRequest(
                        "shared lease-request needs gpu_contexts or cpu_slots > 0".to_string(),
                    ));
                }
                if let Some(holder) = live
                    .iter()
                    .find(|lease| lease.reservation == Reservation::Exclusive)
                {
                    return Err(LeaseError::ExclusiveConflict {
                        holder: holder.clone(),
                    });
                }
                let reserved = self.account(&live);
                if reserved.reserved_contexts + gpu > self.capacity.gpu_contexts
                    || reserved.reserved_cpu_slots + cpu > self.capacity.cpu_slots
                {
                    return Err(LeaseError::Capacity {
                        requested_gpu: gpu,
                        requested_cpu: cpu,
                        available_gpu: reserved.available_contexts,
                        available_cpu: reserved.available_cpu_slots,
                        holder: live.first().cloned(),
                    });
                }
                (gpu, cpu)
            }
        };

        let lease = Lease {
            id: random_lease_id(&self.target),
            owner: owner.to_string(),
            target: self.target.clone(),
            reservation: req.reservation,
            gpu_contexts: gpu,
            cpu_slots: cpu,
            arena_bytes: req.arena_bytes.unwrap_or(0),
            deadline_ms: req.deadline_ms,
            granted_ms: now,
            renewed_ms: now,
            expires_ms: now.saturating_add(lifetime),
        };
        self.leases.insert(lease.id.clone(), lease.clone());
        if let Err(e) = self.persist() {
            self.leases.remove(&lease.id);
            return Err(e);
        }
        Ok(lease)
    }

    /// Extend a live lease. Only the owner may renew.
    pub fn renew(
        &mut self,
        lease_id: &str,
        owner: &str,
        lifetime_ms: Option<u64>,
        now: u64,
    ) -> Result<Lease, LeaseError> {
        let lifetime = self.lifetime_ms(lifetime_ms)?;
        match self.leases.get(lease_id) {
            Some(lease) if lease.expires_ms <= now => {
                self.leases.remove(lease_id);
                let _ = self.persist();
                return Err(LeaseError::ExpiredLease(lease_id.to_string()));
            }
            Some(_) => {}
            None => return Err(LeaseError::UnknownLease(lease_id.to_string())),
        }
        let lease = self
            .leases
            .get_mut(lease_id)
            .ok_or_else(|| LeaseError::UnknownLease(lease_id.to_string()))?;
        if lease.owner != owner {
            return Err(LeaseError::OwnerMismatch {
                lease_id: lease_id.to_string(),
                expected: lease.owner.clone(),
                got: owner.to_string(),
            });
        }
        lease.renewed_ms = now;
        lease.expires_ms = now.saturating_add(lifetime);
        let lease = lease.clone();
        self.sweep(now);
        self.persist()?;
        Ok(lease)
    }

    /// Return capacity immediately. Only the owner may release; an expired
    /// lease is already gone and is reported as expired.
    pub fn release(&mut self, lease_id: &str, owner: &str, now: u64) -> Result<Lease, LeaseError> {
        let existing = self
            .leases
            .get(lease_id)
            .cloned()
            .ok_or_else(|| LeaseError::UnknownLease(lease_id.to_string()))?;
        if existing.owner != owner {
            return Err(LeaseError::OwnerMismatch {
                lease_id: lease_id.to_string(),
                expected: existing.owner.clone(),
                got: owner.to_string(),
            });
        }
        if existing.expires_ms <= now {
            self.leases.remove(lease_id);
            let _ = self.persist();
            return Err(LeaseError::ExpiredLease(lease_id.to_string()));
        }
        let lease = self
            .leases
            .remove(lease_id)
            .ok_or_else(|| LeaseError::UnknownLease(lease_id.to_string()))?;
        if let Err(e) = self.persist() {
            self.leases.insert(lease_id.to_string(), lease.clone());
            return Err(e);
        }
        let _ = self.sweep(now);
        Ok(lease)
    }

    /// Drop expired leases. Returns the number removed. Persists when anything
    /// changed so a restart sees the same table.
    pub fn sweep(&mut self, now: u64) -> usize {
        let before = self.leases.len();
        self.leases.retain(|_, lease| lease.expires_ms > now);
        let removed = before - self.leases.len();
        if removed > 0 {
            if let Err(e) = self.persist() {
                eprintln!("lease sweep: {e:?}");
            }
        }
        removed
    }

    pub fn live(&self, now: u64) -> impl Iterator<Item = &Lease> {
        self.leases
            .values()
            .filter(move |lease| lease.expires_ms > now)
    }

    /// Live leases ordered by grant time (then id) for stable reporting.
    pub fn list(&self, now: u64) -> Vec<Lease> {
        let mut leases: Vec<Lease> = self.live(now).cloned().collect();
        leases.sort_by(|a, b| (a.granted_ms, &a.id).cmp(&(b.granted_ms, &b.id)));
        leases
    }

    pub fn account(&self, live: &[Lease]) -> Accounting {
        let mut acc = Accounting {
            available_contexts: self.capacity.gpu_contexts,
            available_cpu_slots: self.capacity.cpu_slots,
            ..Accounting::default()
        };
        for lease in live {
            acc.count += 1;
            match lease.reservation {
                Reservation::Exclusive => acc.exclusive += 1,
                Reservation::Shared => {
                    acc.shared += 1;
                    acc.shared_contexts = acc.shared_contexts.saturating_add(lease.gpu_contexts);
                }
            }
            acc.reserved_contexts = acc.reserved_contexts.saturating_add(lease.gpu_contexts);
            acc.reserved_cpu_slots = acc.reserved_cpu_slots.saturating_add(lease.cpu_slots);
        }
        acc.available_contexts = acc.available_contexts.saturating_sub(acc.reserved_contexts);
        acc.available_cpu_slots = acc
            .available_cpu_slots
            .saturating_sub(acc.reserved_cpu_slots);
        acc
    }

    pub fn accounting(&self, now: u64) -> Accounting {
        self.account(&self.list(now))
    }

    pub fn summary_json(&self, now: u64) -> Json {
        let acc = self.accounting(now);
        json!({
            "schema": LEASE_STATE_SCHEMA,
            "count": acc.count,
            "exclusive": acc.exclusive,
            "shared": acc.shared,
            "shared_contexts": acc.shared_contexts,
            "reserved_contexts": acc.reserved_contexts,
            "available_contexts": acc.available_contexts,
            "reserved_cpu_slots": acc.reserved_cpu_slots,
            "available_cpu_slots": acc.available_cpu_slots,
        })
    }

    fn lifetime_ms(&self, requested: Option<u64>) -> Result<u64, LeaseError> {
        let lifetime = requested.unwrap_or(DEFAULT_LIFETIME_MS);
        if lifetime == 0 {
            return Err(LeaseError::BadRequest(
                "lifetime_ms must be greater than zero".to_string(),
            ));
        }
        Ok(lifetime.min(self.capacity.max_lifetime_ms))
    }

    fn state_json(&self) -> Json {
        json!({
            "schema": LEASE_STATE_SCHEMA,
            "target": self.target,
            "saved_ms": now_ms(),
            "leases": self.leases.values().map(Lease::to_json).collect::<Vec<_>>(),
        })
    }

    fn persist(&self) -> Result<(), LeaseError> {
        let Some(path) = &self.path else {
            return Ok(());
        };
        let parent = path.parent().filter(|p| !p.as_os_str().is_empty());
        if let Some(dir) = parent {
            fs::create_dir_all(dir)
                .map_err(|e| LeaseError::State(format!("create {}: {e}", dir.display())))?;
        }
        let data = serde_json::to_vec_pretty(&self.state_json())
            .map_err(|e| LeaseError::State(format!("encode: {e}")))?;
        let tmp = path.with_extension("json.tmp");
        fs::write(&tmp, &data)
            .map_err(|e| LeaseError::State(format!("write {}: {e}", tmp.display())))?;
        if let Ok(file) = fs::File::open(&tmp) {
            let _ = file.sync_all();
        }
        fs::rename(&tmp, path)
            .map_err(|e| LeaseError::State(format!("rename {}: {e}", path.display())))?;
        Ok(())
    }

    fn load(&mut self) {
        let Some(path) = &self.path else {
            return;
        };
        let Ok(bytes) = fs::read(path) else {
            return;
        };
        let parsed: Json = match serde_json::from_slice(&bytes) {
            Ok(value) => value,
            Err(e) => {
                eprintln!("lease state {}: {e}", path.display());
                return;
            }
        };
        let now = now_ms();
        let mut dropped = 0usize;
        if let Some(leases) = parsed.get("leases").and_then(Json::as_array) {
            for value in leases {
                let Some(lease) = Lease::from_json(value) else {
                    dropped += 1;
                    continue;
                };
                if lease.target != self.target || lease.expires_ms <= now {
                    dropped += 1;
                    continue;
                }
                self.leases.insert(lease.id.clone(), lease);
            }
        }
        if dropped > 0 {
            if let Err(e) = self.persist() {
                eprintln!("lease state cleanup: {e:?}");
            }
        }
    }
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

static FALLBACK_COUNTER: AtomicU64 = AtomicU64::new(0);

/// 128 random bits as 32 lowercase hex characters, prefixed by the node target
/// for readability. Unguessable on this trusted-LAN protocol; not TLS and not
/// an identity token.
pub fn random_lease_id(target: &str) -> String {
    let mut bytes = [0u8; 16];
    let filled = match fs::File::open("/dev/urandom") {
        Ok(mut file) => file.read_exact(&mut bytes).is_ok(),
        Err(_) => false,
    };
    if !filled {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let counter = FALLBACK_COUNTER.fetch_add(1, Ordering::Relaxed);
        let seed = format!("{nanos}:{}:{counter}", std::process::id());
        let a = fnv1a(seed.as_bytes(), 0xcbf2_9ce4_8422_2325);
        let b = fnv1a(seed.as_bytes(), 0x9e37_79b9_7f4a_7c15);
        bytes[..8].copy_from_slice(&a.to_le_bytes());
        bytes[8..].copy_from_slice(&b.to_le_bytes());
    }
    let mut hex = String::with_capacity(32);
    for byte in bytes {
        hex.push_str(&format!("{byte:02x}"));
    }
    format!("n-{target}-{hex}")
}

fn fnv1a(bytes: &[u8], seed: u64) -> u64 {
    let mut hash = seed;
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    const NOW: u64 = 1_000_000;

    fn new_table(dir: Option<&Path>, gpu: u64, cpu: u64) -> LeaseTable {
        LeaseTable::new(
            "hip".to_string(),
            Capacity::new(gpu, cpu, DEFAULT_MAX_LIFETIME_MS),
            dir.map(|d| d.join("leases.json")),
        )
    }

    fn shared(owner: &str, gpu: u64, cpu: u64) -> LeaseRequest {
        LeaseRequest {
            owner: owner.to_string(),
            target: Some("hip".to_string()),
            reservation: Reservation::Shared,
            gpu_contexts: Some(gpu),
            cpu_slots: Some(cpu),
            arena_bytes: None,
            deadline_ms: None,
            lifetime_ms: Some(60_000),
        }
    }

    fn exclusive(owner: &str) -> LeaseRequest {
        LeaseRequest {
            owner: owner.to_string(),
            target: Some("hip".to_string()),
            reservation: Reservation::Exclusive,
            gpu_contexts: Some(1),
            cpu_slots: Some(0),
            arena_bytes: None,
            deadline_ms: None,
            lifetime_ms: Some(60_000),
        }
    }

    #[test]
    fn grant_is_exact_and_ids_are_random_hex() {
        let mut table = new_table(None, 1, 0);
        let lease = table.request(shared("ctl", 1, 0), NOW).unwrap();
        assert_eq!(lease.owner, "ctl");
        assert_eq!(lease.target, "hip");
        assert_eq!(lease.reservation, Reservation::Shared);
        assert_eq!((lease.gpu_contexts, lease.cpu_slots), (1, 0));
        assert_eq!(lease.granted_ms, NOW);
        assert_eq!(lease.expires_ms, NOW + 60_000);
        let hex = lease.id.strip_prefix("n-hip-").unwrap();
        assert_eq!(hex.len(), 32);
        assert!(hex
            .chars()
            .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()));
        let second = table.request(shared("ctl2", 0, 0), NOW);
        assert!(matches!(second, Err(LeaseError::BadRequest(_))));
    }

    #[test]
    fn exclusive_is_target_wide_and_blocks_everyone() {
        let mut table = new_table(None, 1, 0);
        let lease = table.request(exclusive("stream"), NOW).unwrap();
        assert_eq!((lease.gpu_contexts, lease.cpu_slots), (1, 0));
        assert_eq!(table.accounting(NOW).available_contexts, 0);

        let second = table.request(exclusive("other"), NOW).unwrap_err();
        match second {
            LeaseError::ExclusiveConflict { holder } => {
                assert_eq!(holder.id, lease.id);
                assert_eq!(holder.owner, "stream");
            }
            other => panic!("expected exclusive conflict, got {other:?}"),
        }
        let behind = table.request(shared("other", 1, 0), NOW).unwrap_err();
        assert!(matches!(behind, LeaseError::ExclusiveConflict { .. }));
        assert_eq!(table.accounting(NOW).count, 1);
    }

    #[test]
    fn shared_refuses_over_capacity_without_partial_grant() {
        let mut table = new_table(None, 2, 0);
        let first = table.request(shared("a", 1, 0), NOW).unwrap();
        table.request(shared("b", 1, 0), NOW + 1).unwrap();
        let denied = table.request(shared("c", 1, 0), NOW).unwrap_err();
        match denied {
            LeaseError::Capacity {
                requested_gpu,
                available_gpu,
                holder,
                ..
            } => {
                assert_eq!((requested_gpu, available_gpu), (1, 0));
                assert_eq!(holder.unwrap().id, first.id);
            }
            other => panic!("expected capacity refusal, got {other:?}"),
        }
        assert_eq!(table.accounting(NOW).count, 2);
        assert_eq!(table.accounting(NOW).available_contexts, 0);
    }

    #[test]
    fn release_returns_capacity_and_is_owner_checked() {
        let mut table = new_table(None, 1, 0);
        let lease = table.request(shared("a", 1, 0), NOW).unwrap();
        assert!(matches!(
            table.release(&lease.id, "b", NOW),
            Err(LeaseError::OwnerMismatch { .. })
        ));
        assert_eq!(table.accounting(NOW).available_contexts, 0);
        table.release(&lease.id, "a", NOW).unwrap();
        assert_eq!(table.accounting(NOW).available_contexts, 1);
        assert_eq!(table.accounting(NOW).count, 0);
        assert!(matches!(
            table.release(&lease.id, "a", NOW),
            Err(LeaseError::UnknownLease(_))
        ));
        table.request(shared("b", 1, 0), NOW).unwrap();
    }

    #[test]
    fn expiry_sweep_frees_capacity_and_renew_extends() {
        let mut table = new_table(None, 1, 0);
        let lease = table.request(shared("a", 1, 0), NOW).unwrap();
        let renewed = table
            .renew(&lease.id, "a", Some(120_000), NOW + 10_000)
            .unwrap();
        assert_eq!(renewed.granted_ms, NOW);
        assert_eq!(renewed.renewed_ms, NOW + 10_000);
        assert_eq!(renewed.expires_ms, NOW + 130_000);
        assert!(matches!(
            table.renew(&lease.id, "b", Some(10_000), NOW),
            Err(LeaseError::OwnerMismatch { .. })
        ));
        assert_eq!(table.sweep(NOW + 130_000), 1);
        assert_eq!(table.accounting(NOW + 130_000).available_contexts, 1);
        assert!(matches!(
            table.renew(&lease.id, "a", Some(10_000), NOW + 130_001),
            Err(LeaseError::UnknownLease(_))
        ));
        table.request(shared("b", 1, 0), NOW + 130_001).unwrap();

        // A lease that expired but was not swept yet is reported as expired.
        let mut short_lived = new_table(None, 1, 0);
        let mut req = shared("a", 1, 0);
        req.lifetime_ms = Some(100);
        let lease = short_lived.request(req, NOW).unwrap();
        assert!(matches!(
            short_lived.renew(&lease.id, "a", Some(10_000), NOW + 100),
            Err(LeaseError::ExpiredLease(_))
        ));
        assert_eq!(short_lived.accounting(NOW + 100).count, 0);
    }

    #[test]
    fn lifetime_is_clamped_to_the_node_maximum() {
        let mut table = LeaseTable::new("cuda".to_string(), Capacity::new(1, 0, 5_000), None);
        let mut req = shared("a", 1, 0);
        req.target = Some("cuda".to_string());
        req.lifetime_ms = Some(900_000);
        let lease = table.request(req, NOW).unwrap();
        assert_eq!(lease.expires_ms, NOW + 5_000);
        let mut zero = shared("a", 1, 0);
        zero.target = Some("cuda".to_string());
        zero.lifetime_ms = Some(0);
        assert!(matches!(
            table.request(zero, NOW),
            Err(LeaseError::BadRequest(_))
        ));
    }

    #[test]
    fn target_mismatch_and_bad_requests_are_refused() {
        let mut table = new_table(None, 1, 0);
        let mut wrong = shared("a", 1, 0);
        wrong.target = Some("cuda".to_string());
        assert!(matches!(
            table.request(wrong, NOW),
            Err(LeaseError::TargetMismatch { .. })
        ));
        let mut empty = shared("  ", 1, 0);
        empty.owner = "  ".to_string();
        assert!(matches!(
            table.request(empty, NOW),
            Err(LeaseError::BadRequest(_))
        ));
        let mut zero = shared("a", 0, 0);
        zero.lifetime_ms = Some(60_000);
        assert!(matches!(
            table.request(zero, NOW),
            Err(LeaseError::BadRequest(_))
        ));
    }

    #[test]
    fn arena_budget_is_admission_checked_and_persisted() {
        let dir = tempfile::tempdir().unwrap();
        let mut cap = Capacity::new(1, 0, DEFAULT_MAX_LIFETIME_MS);
        cap.arena_bytes = 1_500_000_000;
        let mut table = LeaseTable::new("hip".to_string(), cap, Some(dir.path().join("leases.json")));
        let now = now_ms();

        let mut over = shared("planner", 1, 0);
        over.arena_bytes = Some(2_000_000_000);
        match table.request(over, now) {
            Err(LeaseError::BadRequest(msg)) => {
                assert!(msg.contains("2000000000"), "{msg}");
                assert!(msg.contains("1500000000"), "{msg}");
            }
            other => panic!("expected bad-request, got {other:?}"),
        }

        let mut fits = shared("planner", 1, 0);
        fits.arena_bytes = Some(1_000_000_000);
        let lease = table.request(fits, now).unwrap();
        assert_eq!(lease.arena_bytes, 1_000_000_000);
        assert_eq!(lease.to_json()["arena_bytes"], 1_000_000_000);

        let loaded = new_table(Some(dir.path()), 1, 0);
        assert_eq!(loaded.list(now)[0].arena_bytes, 1_000_000_000);
    }

    #[test]
    fn persistence_reloads_live_leases_and_drops_expired() {
        let dir = tempfile::tempdir().unwrap();
        let start = now_ms();
        let mut first = new_table(Some(dir.path()), 2, 0);
        let live = first.request(shared("a", 1, 0), start).unwrap();
        let soon = {
            let mut req = shared("b", 1, 0);
            req.lifetime_ms = Some(50);
            first.request(req, start).unwrap()
        };
        assert_eq!(first.accounting(start + 1).count, 2);

        std::thread::sleep(Duration::from_millis(80));
        let loaded = new_table(Some(dir.path()), 2, 0);
        assert_eq!(loaded.accounting(now_ms()).count, 1);
        assert_eq!(loaded.list(now_ms())[0].id, live.id);
        assert!(loaded.list(now_ms()).iter().all(|l| l.id != soon.id));

        // After the live lease's own expiry the table is empty.
        let mut drained = loaded;
        assert_eq!(drained.sweep(now_ms() + 120_000), 1);
        assert_eq!(drained.accounting(now_ms() + 120_000).count, 0);
    }

    #[test]
    fn accounting_reports_exact_availability_after_each_step() {
        let mut table = new_table(None, 4, 0);
        assert_eq!(table.accounting(NOW).available_contexts, 4);
        let a = table.request(shared("a", 2, 0), NOW).unwrap();
        let acc = table.accounting(NOW);
        assert_eq!(
            (
                acc.count,
                acc.shared,
                acc.reserved_contexts,
                acc.available_contexts
            ),
            (1, 1, 2, 2)
        );
        table.release(&a.id, "a", NOW).unwrap();
        assert_eq!(table.accounting(NOW).available_contexts, 4);
        let x = table.request(exclusive("x"), NOW).unwrap();
        let acc = table.accounting(NOW);
        assert_eq!(
            (
                acc.count,
                acc.exclusive,
                acc.reserved_contexts,
                acc.available_contexts
            ),
            (1, 1, 4, 0)
        );
        let summary = table.summary_json(NOW);
        assert_eq!(summary["count"], 1);
        assert_eq!(summary["exclusive"], 1);
        assert_eq!(summary["available_contexts"], 0);
        table.release(&x.id, "x", NOW).unwrap();
        assert_eq!(table.summary_json(NOW)["count"], 0);
    }

    #[test]
    fn cpu_slots_are_accounted_separately() {
        let dir = tempfile::tempdir().unwrap();
        let mut table = LeaseTable::new(
            "host".to_string(),
            Capacity::new(1, 2, DEFAULT_MAX_LIFETIME_MS),
            Some(dir.path().join("leases.json")),
        );
        let mut host_shared = shared("a", 0, 2);
        host_shared.target = Some("host".to_string());
        table.request(host_shared, NOW).unwrap();
        let mut more = shared("b", 0, 1);
        more.target = Some("host".to_string());
        assert!(matches!(
            table.request(more, NOW),
            Err(LeaseError::Capacity { .. })
        ));
        let acc = table.accounting(NOW);
        assert_eq!((acc.reserved_cpu_slots, acc.available_cpu_slots), (2, 0));
    }
}
